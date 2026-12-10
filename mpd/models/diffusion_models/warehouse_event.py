"""Warehouse P21 spatial prior and Route B KIN tau_r with via-point conditions."""
import torch
from torch import nn

from mpd.models import TemporalUnet, UNET_DIM_MULTS
from mpd.models.diffusion_models.diffusion_model_base import GaussianDiffusionModel
from mpd.models.diffusion_models.jointdual_residual import FrozenResidualDenoiser, FrozenResidualDiffusion
from mpd.models.layers.layers import MLP
from mpd.parametric_trajectory.tau_r_dimension import TAU_R_DIMS


class SpatialEventContext(nn.Module):
    out_dim = 128

    def __init__(self, include_tangent=False, *, include_rotation=True):
        super().__init__()
        self.include_tangent = include_tangent
        self.include_rotation = include_rotation
        self.start = MLP(7, 128, hidden_dim=128, n_layers=2)
        event_dim = 4 + (9 if include_rotation else 0) + (3 if include_tangent else 0)
        self.event = MLP(event_dim, 128, hidden_dim=128, n_layers=2)
        self.fusion = MLP(256, 128, hidden_dim=128, n_layers=1)

    def forward(self, q_start, event_rotation=None, event_position=None, event_phase=None, **kwargs):
        fields = (event_position, event_phase)
        if getattr(self, "include_rotation", True):
            fields = (event_rotation,) + fields
        if self.include_tangent:
            fields += (kwargs["event_tangent"],)
        event = torch.cat(fields, dim=-1)
        return self.fusion(torch.cat((self.start(q_start), self.event(event)), dim=-1))


def build_event_spatial(include_tangent=False, *, include_rotation=True):
    unet = TemporalUnet(n_support_points=16, state_dim=7, unet_input_dim=32,
                        dim_mults=UNET_DIM_MULTS[1], conditioning_type="default", conditioning_embed_dim=128)
    context = SpatialEventContext(include_tangent, include_rotation=include_rotation)
    model = GaussianDiffusionModel(denoise_fn=unet, context_model=context,
                                   n_diffusion_steps=100, variance_schedule="cosine", predict_epsilon=True)
    # Use one device and portable state-dict keys, as in the exported Warehouse prior.
    model.model = unet
    return model


def event_context_version(version, context):
    if context not in ("full", "linear", "tcp_linear"):
        raise ValueError(f"unknown JD context: {context}")
    return version if context == "full" else f"{version}_{context}"


def select_event_task(full_task, context):
    if context == "tcp_linear":
        return torch.cat((full_task[..., :10], full_task[..., 19:23]), dim=-1)
    return full_task[..., :23] if context == "linear" else full_task


def joint_event_task(condition, *, timed=True, context="full"):
    """Pack q0, position, row-major rotation, spline phase and base-frame TCP twist."""
    keys = ("q_start", "event_position", "event_rotation", "event_phase", "event_twist")
    if context == "tcp_linear":
        return torch.cat([condition[k] for k in ("q_start", "event_position", "event_phase")]
                         + [condition["event_twist"][..., :3]], dim=-1)
    if context == "linear":
        return torch.cat([condition[k] for k in keys[:-1]] + [condition["event_twist"][..., :3]], dim=-1)
    if timed:
        keys += ("event_time", "has_time")
    return torch.cat([condition[k] for k in keys], dim=-1)


class EventResidualDenoiser(FrozenResidualDenoiser):
    def __init__(self, prior, normalization, *, timed=True, context="full", timing_dim=6):
        nn.Module.__init__(self)
        self.variant = "jd_kin"
        self.timed = timed
        self.event_context = context
        suffix = "v2" if timed else "v1"
        base_version = f"warehouse_event_jd_{'tangent_' if prior.context_model.include_tangent else ''}{suffix}"
        if timing_dim not in TAU_R_DIMS:
            raise ValueError("unsupported Warehouse JD timing dimension")
        self.architecture_version = event_context_version(base_version, context)
        if timing_dim != 6:
            self.architecture_version += f"_taur{timing_dim}"
        self.prior = prior.eval().requires_grad_(False)
        for name, key in (("q", "control_points"), ("qs", "qs")):
            for field in ("mean", "std"):
                self.register_buffer(name + "_" + field, torch.tensor(normalization[key][field], dtype=torch.float32))
        task_dim = {"tcp_linear": 14, "linear": 23, "full": 28 if timed else 26}[context]
        self._init_networks(task_dim, width=128, layers=3, attention_heads=4, world_width=128, timing_output_dropout=0.,
                            timing_dim=timing_dim)

    @torch.no_grad()
    def spatial_only(self, p, step, task):
        # The two baseline start encoders use different affine coordinates.
        q_start = task[:, :7] * self.q_std + self.q_mean
        phase_col = 10 if self.event_context == "tcp_linear" else 19
        phase = task[:, phase_col:phase_col + 1]
        fields = dict(q_start=(q_start - self.qs_mean) / self.qs_std,
                      event_position=task[:, 7:10], event_phase=phase)
        if self.event_context != "tcp_linear":
            fields["event_rotation"] = task[:, 10:19]
        if self.prior.context_model.include_tangent:
            # Both v1 physical twist and v2 normalized twist preserve linear
            # direction. The terminal parking twist is exactly zero.
            velocity = task[:, phase_col + 1:phase_col + 4]
            speed = velocity.norm(dim=-1, keepdim=True)
            fields["event_tangent"] = torch.where((speed > 0) & (phase < 1),
                                                  velocity / speed.clamp_min(1e-12), 0.)
        context = self.prior.context_model(**fields)
        return self.prior.model(p, step, context)


def build_event_jd(prior, normalization, *, timed=True, context="full", timing_dim=6):
    denoiser = EventResidualDenoiser(prior, normalization, timed=timed, context=context, timing_dim=timing_dim)
    return FrozenResidualDiffusion(denoiser, num_diffusion_steps=100)
