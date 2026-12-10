"""Route B: an independent frozen MPD prior plus joint epsilon residuals.

The public denoiser and diffusion signatures intentionally match JointDual.
"""
import copy
import hashlib
from pathlib import Path

import torch
from torch import nn

from mpd.models.diffusion_models.jointdual import GatedWorldAttention, JointDiffusion
from mpd.models.diffusion_models.world_encoder import WorldEncoder
from mpd.datasets.spacetime_legacy import open_uniform_knots
from mpd.timing_training.model import SinusoidalTimeEmbedding

PRIOR_VERSION = "jointdual_frozen_prior_v1"


def load_prior(path, expected_sha256=None):
    path = Path(path).expanduser()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("frozen prior artifact hash mismatch")
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    validate_prior(bundle)
    return bundle, digest


def validate_prior(bundle):
    if bundle.get("version") != PRIOR_VERSION:
        raise ValueError("unsupported frozen spatial prior bundle")
    if bundle["layout"] != dict(free_points=16, full_points=21, degree=5, dof=7):
        raise ValueError("Route B requires the P16/P21 degree-5 Panda layout")
    model = bundle["model"]
    if not isinstance(model, nn.Module) or model.context_model is None:
        raise ValueError("prior must include the legacy diffusion and task encoder")
    if model.state_dim != 7 or model.model.n_support_points != 16:
        raise ValueError("prior must have seven joint coordinates")
    alpha = model.alphas_cumprod
    if (alpha.ndim != 1 or not torch.isfinite(alpha).all() or
            not ((alpha > 0) & (alpha < 1)).all() or not (alpha[1:] < alpha[:-1]).all()):
        raise ValueError("invalid prior diffusion schedule")
    actual_hash = hashlib.sha256(alpha.detach().cpu().numpy().tobytes()).hexdigest()
    if bundle.get("alpha_sha256") != actual_hash:
        raise ValueError("prior alpha table hash mismatch")
    if not all(torch.isfinite(x).all() for x in model.state_dict().values()):
        raise ValueError("nonfinite frozen prior")
    for key, size in (("control_points", 7), ("qs", 7), ("ee_goal_position", 3)):
        for field in ("mean", "std"):
            value = torch.as_tensor(bundle["normalization"][key][field])
            if value.shape != (size,) or not torch.isfinite(value).all():
                raise ValueError("invalid prior normalization: " + key)
            if field == "std" and not (value > 0).all():
                raise ValueError("nonpositive prior normalization scale")


class PriorCoordinatesDataset:
    """Convert clean labels BEFORE adding noise; preserve the original family sampler."""
    def __init__(self, dataset, bundle):
        self.dataset = dataset
        self.normalization = copy.deepcopy(dataset.normalization)
        coords = bundle["normalization"]["control_points"]
        self.normalization.update(q_mean=coords["mean"], q_std=coords["std"])

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "dataset"), name)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = dict(self.dataset[index])
        old, new = self.dataset.normalization, self.normalization
        def convert(value):
            physical = value * value.new_tensor(old["q_std"]) + value.new_tensor(old["q_mean"])
            return (physical - value.new_tensor(new["q_mean"])) / value.new_tensor(new["q_std"])
        sample["p"] = convert(sample["p"])
        sample["task"] = sample["task"].clone()
        sample["task"][:7] = convert(sample["task"][:7])
        return sample


class FrozenResidualDenoiser(nn.Module):
    def __init__(self, bundle, normalization, variant="jd_kin", architecture_version="route_b_v1",
                 width=128, layers=3, attention_heads=4, world_width=128,
                 world_dropout=.1, timing_output_dropout=0., prior_path=None, prior_sha256=None):
        super().__init__()
        validate_prior(bundle)
        if architecture_version != "route_b_v1" or variant not in ("jd_kin", "jd_world"):
            raise ValueError("invalid Route B architecture/variant")
        if width < 2 or width % 2 or width % attention_heads or layers < 1:
            raise ValueError("invalid residual width/layers/attention heads")
        if not 0 <= world_dropout < 1 or not 0 <= timing_output_dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.variant, self.architecture_version = variant, architecture_version
        self.world_dropout = world_dropout
        self.prior = copy.deepcopy(bundle["model"]).cpu().eval().requires_grad_(False)
        for name, value in dict(q_mean=normalization["q_mean"], q_std=normalization["q_std"],
                                ee_mean=normalization["ee"]["mean"], ee_std=normalization["ee"]["std"]).items():
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))
        for key in ("qs", "ee_goal_position"):
            for field in ("mean", "std"):
                self.register_buffer(key + "_" + field,
                    torch.tensor(bundle["normalization"][key][field], dtype=torch.float32))
        self._init_networks(19, width, layers, attention_heads, world_width, timing_output_dropout)

    def _init_networks(self, task_dim, width, layers, attention_heads, world_width, timing_output_dropout, *, timing_dim=6):
        self.timing_dim = timing_dim
        self.time = nn.Sequential(SinusoidalTimeEmbedding(width), nn.Linear(width, width), nn.Mish())
        self.task = nn.Sequential(nn.Linear(task_dim, width), nn.Mish(), nn.Linear(width, width))
        self.timing = nn.Sequential(nn.Linear(timing_dim, width), nn.Mish(), nn.Linear(width, width))
        self.input = nn.Linear(14, width)
        knots = torch.tensor(open_uniform_knots(21, 5), dtype=torch.float32)
        phase = torch.cat((torch.stack([knots[i+1:i+6].mean() for i in range(3, 18)]), torch.ones(1)))
        angles = phase[:, None] * (torch.pi * 2**torch.linspace(0, 3, width//2))[None]
        self.register_buffer("position", torch.cat((angles.sin(), angles.cos()), -1))
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(width, attention_heads,
            dim_feedforward=2*width, dropout=0., activation="gelu", batch_first=True, norm_first=True)
            for _ in range(layers)])
        if self.variant == "jd_world":
            self.world_encoder = WorldEncoder(world_width, encoding_version="v2")
            self.world_attention = GatedWorldAttention(width, world_width, width, attention_heads)
        self.spatial_head = nn.Linear(width, 7)
        nn.init.zeros_(self.spatial_head.weight)
        nn.init.zeros_(self.spatial_head.bias)
        self.timing_output_dropout = nn.Dropout(timing_output_dropout)
        self.timing_head = nn.Sequential(nn.Linear(17*width, width), nn.Mish(), nn.Linear(width, timing_dim))

    def train(self, mode=True):
        super().train(mode)
        self.prior.eval().requires_grad_(False)
        return self

    def encode_world(self, features, mask, state):
        return None if self.variant == "jd_kin" else self.world_encoder(features, mask, state)

    @torch.no_grad()
    def spatial_only(self, p, step, task):
        """Raw prior epsilon, with independent legacy context and no clean clamp."""
        q = task[:, :7] * self.q_std + self.q_mean
        ee = task[:, 7:] * self.ee_std + self.ee_mean
        context = self.prior.context_model(
            qs_normalized=(q-self.qs_mean)/self.qs_std,
            ee_goal_position_normalized=(ee[:, :3]-self.ee_goal_position_mean)/self.ee_goal_position_std,
            ee_goal_orientation_normalized=ee[:, 3:])
        raw = self.prior.model(p, step, context)
        if self.prior.predict_epsilon:
            return raw
        a = self.prior.alphas_cumprod[step].to(p)[:, None, None]
        return (p-a.sqrt()*raw)/(1-a).sqrt()

    def forward(self, p, z, step, task, world_features=None, world_mask=None,
                world_state=None, encoded_world=None):
        timing_dim = getattr(self, "timing_dim", 6)
        if p.shape[1:] != (16, 7) or z.shape != (len(p), timing_dim) or task.shape != (len(p), self.task[0].in_features):
            raise ValueError(f"Route B expects P16, z{timing_dim}, task{self.task[0].in_features}")
        base = self.spatial_only(p, step, task)
        hz = self.timing(z)
        condition = self.time(step) + self.task(task) + hz
        x = self.input(torch.cat((p, base.detach()), -1)) + self.position + condition[:, None]
        for block in self.blocks:
            x = block(x)
        if self.variant == "jd_world":
            if encoded_world is None:
                if world_features is None or world_mask is None or world_state is None:
                    raise ValueError("WORLD requires explicit KNOWN/EMPTY/NULL context")
                state = world_state.clone()
                if self.training and self.world_dropout:
                    state[torch.rand(len(p), device=p.device) < self.world_dropout] = 2
                encoded_world = self.encode_world(world_features, world_mask, state)
            x = self.world_attention(x, *encoded_world, condition)
        # EMPTY and NULL retain the joint correction; only spatial_only bypasses it.
        timing = self.timing_head(self.timing_output_dropout(torch.cat((x.flatten(1), hz), -1)))
        return base + self.spatial_head(x), timing


class FrozenResidualDiffusion(JointDiffusion):
    def __init__(self, denoiser, num_diffusion_steps=100):
        super().__init__(denoiser, num_diffusion_steps)
        alpha = denoiser.prior.alphas_cumprod.detach().clone()
        if len(alpha) != num_diffusion_steps:
            raise ValueError("diffusion steps must match frozen prior")
        self.alphas_cumprod = alpha


def build_residual(model_config, diffusion_config, normalization, bundle=None):
    if bundle is None:
        bundle, _ = load_prior(model_config["prior_path"], model_config["prior_sha256"])
    return FrozenResidualDiffusion(FrozenResidualDenoiser(bundle, normalization, **model_config), **diffusion_config)
