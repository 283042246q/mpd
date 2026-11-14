"""Opt-in Route B ablations; legacy Route B graphs and checkpoints stay unchanged."""
import torch
from torch import nn
from scipy.interpolate import BSpline

from mpd.datasets.spacetime_legacy import open_uniform_knots
from mpd.models.diffusion_models.jointdual import GatedWorldAttention
from mpd.models.diffusion_models.jointdual_residual import (
    FrozenResidualDenoiser, FrozenResidualDiffusion, load_prior,
)

ARCHITECTURE = "route_b_ablation_v1"
EXPERIMENTS = ("B", "C", "D", "T0", "T1", "T2", "T3")


class TimingQueryHead(nn.Module):
    """Six noisy-coordinate queries read spatial features without writing back."""
    def __init__(self, width, heads, representation):
        super().__init__()
        self.value = nn.Linear(1, width)
        self.identity = nn.Embedding(6, width)
        self.kind = nn.Embedding(2, width)
        self.basis_projection = nn.Linear(16, width, bias=False)
        # Encode effective spline bases, including tied endpoints. Tau is global.
        knots = torch.tensor(open_uniform_knots(21, 5), dtype=torch.float64)
        phase = torch.cat((torch.stack([knots[i+1:i+6].mean() for i in range(3, 18)]), torch.ones(1)))
        basis = torch.tensor(BSpline(open_uniform_knots(8, 3), torch.eye(8).numpy(), 3)(phase.numpy()),
                             dtype=torch.float32)
        effective = torch.stack((basis[:, 0] + basis[:, 1], basis[:, 2], basis[:, 3],
                                 basis[:, 4], basis[:, 5], basis[:, 6] + basis[:, 7]))
        kinds = torch.zeros(6, dtype=torch.long)
        if representation == "tau_r":
            effective[0] = 1.
            kinds[0] = 1
        self.register_buffer("basis_features", effective)
        self.register_buffer("kinds", kinds)
        self.query_norm = nn.LayerNorm(width)
        self.path_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 2*width), nn.GELU(), nn.Linear(2*width, width))
        self.output = nn.Linear(width, 1)

    def read_path(self, z, path, condition):
        query = (self.value(z[..., None]) + self.identity.weight[None]
                 + self.kind(self.kinds)[None] + self.basis_projection(self.basis_features)[None]
                 + condition[:, None])
        path = self.path_norm(path)
        query = query + self.attention(self.query_norm(query), path, path, need_weights=False)[0]
        return query + self.ffn(self.ffn_norm(query))


class AblationResidualDenoiser(FrozenResidualDenoiser):
    def __init__(self, bundle, normalization, *, experiment, representation,
                 variant="jd_world", architecture_version=ARCHITECTURE,
                 width=128, layers=3, attention_heads=4, world_width=128,
                 world_dropout=.1, timing_output_dropout=0., prior_path=None, prior_sha256=None):
        if architecture_version != ARCHITECTURE or experiment not in EXPERIMENTS:
            raise ValueError("invalid Route B ablation architecture/experiment")
        if representation not in ("c", "tau_r"):
            raise ValueError("invalid ablation representation")
        expected_variant = "jd_kin" if experiment == "T0" else "jd_world"
        if variant != expected_variant:
            raise ValueError("ablation experiment/variant mismatch")
        if layers != 3:
            raise ValueError("B/C/D/T ablations require exactly three spatial blocks")
        # This preserves the legacy initialization order for all shared modules.
        super().__init__(bundle, normalization, variant=variant, architecture_version="route_b_v1",
                         width=width, layers=layers, attention_heads=attention_heads, world_width=world_width,
                         world_dropout=world_dropout, timing_output_dropout=timing_output_dropout,
                         prior_path=prior_path, prior_sha256=prior_sha256)
        self.architecture_version = architecture_version
        self.experiment, self.representation = experiment, representation
        self.world_position = {"B": 3, "C": 1, "D": 0, "T1": 1, "T3": 1}.get(experiment)
        # Fail even direct strict state_dict loads across same-shaped experiments.
        self.register_buffer("ablation_identity", torch.tensor(
            [EXPERIMENTS.index(experiment), ("c", "tau_r").index(representation)]))
        if experiment.startswith("T"):
            self.timing_head = TimingQueryHead(width, attention_heads, representation)
        if experiment in ("T2", "T3"):
            self.timing_world_attention = GatedWorldAttention(width, world_width, width, attention_heads)
        if experiment == "T2":
            del self.world_attention  # No unused spatial WORLD parameters or direct path.

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        identity = state_dict.get(prefix + "ablation_identity")
        if identity is not None and not torch.equal(identity.cpu(), self.ablation_identity.cpu()):
            error_msgs.append("ablation experiment/representation identity mismatch")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def forward(self, p, z, step, task, world_features=None, world_mask=None,
                world_state=None, encoded_world=None):
        if p.shape[1:] != (16, 7) or z.shape != (len(p), 6) or task.shape != (len(p), 19):
            raise ValueError("Route B expects P16, z6, task19")
        base = self.spatial_only(p, step, task)
        hz = self.timing(z)
        condition = self.time(step) + self.task(task) + hz
        x = self.input(torch.cat((p, base.detach()), -1)) + self.position + condition[:, None]
        if self.variant == "jd_world" and encoded_world is None:
            if world_features is None or world_mask is None or world_state is None:
                raise ValueError("WORLD requires explicit KNOWN/EMPTY/NULL context")
            state = world_state.clone()
            if self.training and self.world_dropout:
                state[torch.rand(len(p), device=p.device) < self.world_dropout] = 2
            encoded_world = self.encode_world(world_features, world_mask, state)
        # One shared dropout decision/encoding for both readers in T3.
        for index in range(4):
            if self.world_position == index:
                x = self.world_attention(x, *encoded_world, condition)
            if index < 3:
                x = self.blocks[index](x)
        if self.experiment.startswith("T"):
            query = self.timing_head.read_path(z, x, condition)
            if self.experiment in ("T2", "T3"):
                query = self.timing_world_attention(query, *encoded_world, condition)
            timing = self.timing_head.output(self.timing_output_dropout(query)).squeeze(-1)
        else:
            timing = self.timing_head(self.timing_output_dropout(torch.cat((x.flatten(1), hz), -1)))
        return base + self.spatial_head(x), timing


def build_ablation(model_config, diffusion_config, normalization, bundle=None):
    if bundle is None:
        bundle, _ = load_prior(model_config["prior_path"], model_config.get("prior_sha256"))
    return FrozenResidualDiffusion(AblationResidualDenoiser(bundle, normalization, **model_config),
                                   **diffusion_config)
