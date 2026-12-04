"""Warehouse P21 spatial prior and Route B KIN tau_r with via-point conditions."""
import torch
from torch import nn

from mpd.models import TemporalUnet, UNET_DIM_MULTS
from mpd.models.diffusion_models.diffusion_model_base import GaussianDiffusionModel
from mpd.models.diffusion_models.jointdual_residual import FrozenResidualDenoiser, FrozenResidualDiffusion
from mpd.models.layers.layers import MLP


class SpatialEventContext(nn.Module):
    out_dim = 128

    def __init__(self, include_tangent=False):
        super().__init__()
        self.include_tangent = include_tangent
        self.start = MLP(7, 128, hidden_dim=128, n_layers=2)
        self.event = MLP(16 if include_tangent else 13, 128, hidden_dim=128, n_layers=2)
        self.fusion = MLP(256, 128, hidden_dim=128, n_layers=1)

    def forward(self, q_start, event_rotation, event_position, event_phase, **kwargs):
        fields = (event_rotation, event_position, event_phase)
        if self.include_tangent:
            fields += (kwargs["event_tangent"],)
        event = torch.cat(fields, dim=-1)
        return self.fusion(torch.cat((self.start(q_start), self.event(event)), dim=-1))


def build_event_spatial(include_tangent=False):
    unet = TemporalUnet(n_support_points=16, state_dim=7, unet_input_dim=32,
                        dim_mults=UNET_DIM_MULTS[1], conditioning_type="default", conditioning_embed_dim=128)
    model = GaussianDiffusionModel(denoise_fn=unet, context_model=SpatialEventContext(include_tangent),
                                   n_diffusion_steps=100, variance_schedule="cosine", predict_epsilon=True)
    # Use one device and portable state-dict keys, as in the exported Warehouse prior.
    model.model = unet
    return model


def event_context_version(version, context):
    if context not in ("full", "linear"):
        raise ValueError(f"unknown JD context: {context}")
    return version + "_linear" if context == "linear" else version


def select_event_task(full_task, context):
    return full_task[..., :23] if context == "linear" else full_task


def joint_event_task(condition, *, timed=True, context="full"):
    """Pack q0, position, row-major rotation, spline phase and base-frame TCP twist."""
    keys = ("q_start", "event_position", "event_rotation", "event_phase", "event_twist")
    if context == "linear":
        return torch.cat([condition[k] for k in keys[:-1]] + [condition["event_twist"][..., :3]], dim=-1)
    if timed:
        keys += ("event_time", "has_time")
    return torch.cat([condition[k] for k in keys], dim=-1)


class EventResidualDenoiser(FrozenResidualDenoiser):
    def __init__(self, prior, normalization, *, timed=True, context="full"):
        nn.Module.__init__(self)
        self.variant = "jd_kin"
        self.timed = timed
        self.event_context = context
        suffix = "v2" if timed else "v1"
        base_version = f"warehouse_event_jd_{'tangent_' if prior.context_model.include_tangent else ''}{suffix}"
        self.architecture_version = event_context_version(base_version, context)
        self.prior = prior.eval().requires_grad_(False)
        for name, key in (("q", "control_points"), ("qs", "qs")):
            for field in ("mean", "std"):
                self.register_buffer(name + "_" + field, torch.tensor(normalization[key][field], dtype=torch.float32))
        task_dim = 23 if context == "linear" else (28 if timed else 26)
        self._init_networks(task_dim, width=128, layers=3, attention_heads=4, world_width=128, timing_output_dropout=0.)

    @torch.no_grad()
    def spatial_only(self, p, step, task):
        # The two baseline start encoders use different affine coordinates.
        q_start = task[:, :7] * self.q_std + self.q_mean
        fields = dict(q_start=(q_start - self.qs_mean) / self.qs_std,
                      event_position=task[:, 7:10], event_rotation=task[:, 10:19],
                      event_phase=task[:, 19:20])
        if self.prior.context_model.include_tangent:
            # Both v1 physical twist and v2 normalized twist preserve linear
            # direction. The terminal parking twist is exactly zero.
            velocity = task[:, 20:23]
            speed = velocity.norm(dim=-1, keepdim=True)
            fields["event_tangent"] = torch.where((speed > 0) & (task[:, 19:20] < 1),
                                                  velocity / speed.clamp_min(1e-12), 0.)
        context = self.prior.context_model(**fields)
        return self.prior.model(p, step, context)


def build_event_jd(prior, normalization, *, timed=True, context="full"):
    denoiser = EventResidualDenoiser(prior, normalization, timed=timed, context=context)
    return FrozenResidualDiffusion(denoiser, num_diffusion_steps=100)
