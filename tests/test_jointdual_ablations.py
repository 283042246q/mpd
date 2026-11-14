"""Forward, information-flow and checkpoint contracts for all 14 ablations."""
from pathlib import Path
from contextlib import ExitStack
import copy

import pytest
import torch
from torch import nn

from mpd.models.diffusion_models.jointdual_ablation import (
    EXPERIMENTS, AblationResidualDenoiser,
)
from mpd.models.diffusion_models.jointdual import GatedWorldAttention
from mpd.models.diffusion_models.jointdual_residual import FrozenResidualDenoiser
from mpd.joint_training.trainer import (
    _build_joint_model, _model_options, load_joint_checkpoint, CHECKPOINT_VERSION,
    _validate_model_representation,
    _train_jointdual,
)
from mpd.datasets.warehouse_joint_dataset import WORLD_CONTRACT
from mpd.parametric_trajectory.joint_timing_codec import CODEC_CONTRACT
from scripts.train.train_jointdual import load_config
from test_jointdual_route_b_contracts import fixture_bundle, norm


class Context(nn.Module):
    def forward(self, qs_normalized, ee_goal_position_normalized, ee_goal_orientation_normalized):
        return qs_normalized


class PriorNet(nn.Module):
    n_support_points = 16

    def forward(self, p, step, context):
        return .1 * p + .01 * context[:, None]


def bundle():
    value = fixture_bundle()
    value["model"].model = PriorNet()
    value["model"].context_model = Context()
    return value


def options(experiment, representation):
    path = Path(__file__).resolve().parents[1] / "scripts/train/cfgs"
    config = load_config(path / f"jointdual_route_b_ablation_{experiment.lower()}_{representation}.yaml")
    assert config["representation"] == representation
    return dict(config["model"], variant=config["variant"], width=16, world_width=16, attention_heads=2,
                world_dropout=0.)


def inputs():
    return dict(p=torch.randn(2, 16, 7), z=torch.randn(2, 6), step=torch.tensor([0, 2]),
                task=torch.randn(2, 19), world_features=torch.randn(2, 7, 13),
                world_mask=torch.ones(2, 7, dtype=torch.bool), world_state=torch.tensor([0, 0]))


def open_gates(net):
    with torch.no_grad():
        net.spatial_head.weight.normal_(std=.1)
        for module in net.modules():
            if isinstance(module, GatedWorldAttention):
                module.gates[-1].bias.fill_(.3)


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    torch.manual_seed(17)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("representation", ["c", "tau_r"])
@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_forward_backward_world_routing_and_roundtrip(tmp_path, experiment, representation):
    cfg = options(experiment, representation)
    assert _model_options(cfg)["experiment"] == experiment
    model = _build_joint_model(cfg, dict(num_diffusion_steps=3), norm(), bundle()).eval()
    net = model.denoiser
    open_gates(net)
    batch = inputs()
    batch["p"].requires_grad_()
    batch["z"].requires_grad_()
    pp, zz = net(**batch)
    assert pp.shape == (2, 16, 7) and zz.shape == (2, 6)
    assert all(torch.isfinite(x).all() for x in (pp, zz))
    assert torch.autograd.grad(zz.square().sum(), batch["p"], retain_graph=True)[0].norm() > 0
    assert torch.autograd.grad(zz.square().sum(), batch["z"], retain_graph=True)[0].norm() > 0
    changed = dict(batch, world_features=batch["world_features"] + 2)
    shifted = net(**changed)
    if experiment in ("T0", "T2"):
        torch.testing.assert_close(pp, shifted[0], rtol=0, atol=0)
    else:
        assert not torch.allclose(pp, shifted[0])
    if experiment == "T0":
        torch.testing.assert_close(zz, shifted[1], rtol=0, atol=0)
    else:
        assert not torch.allclose(zz, shifted[1])
        encoded = net.encode_world(batch["world_features"], batch["world_mask"], batch["world_state"])
        for a, b in zip((pp, zz), net(**dict(batch, encoded_world=encoded))):
            torch.testing.assert_close(a, b)
        permutation = torch.randperm(7)
        permuted = dict(batch, world_features=batch["world_features"][:, permutation],
                        world_mask=batch["world_mask"][:, permutation])
        for a, b in zip((pp, zz), net(**permuted)):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
        for state in (1, 2):
            hidden = dict(batch, world_state=torch.full((2,), state), world_mask=torch.zeros(2, 7, dtype=torch.bool))
            for a, b in zip(net(**hidden), net(**dict(hidden, world_features=changed["world_features"]))):
                assert torch.isfinite(a).all()
                torch.testing.assert_close(a, b, atol=0, rtol=0)
    loss, _ = model.training_loss({k: v for k, v in batch.items() if k != "step"})
    loss.backward()
    assert net.spatial_head.weight.grad.norm() > 0
    assert net.timing_head.parameters().__next__().grad is not None
    assert all(p.grad is None for p in net.prior.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    path = tmp_path / "checkpoint.pt"
    payload = dict(checkpoint_version=CHECKPOINT_VERSION, variant=cfg["variant"], representation=representation,
                   model_config=cfg, diffusion_config=dict(num_diffusion_steps=3), normalization=norm(),
                   spatial_prior_bundle=bundle(), codec_contract=CODEC_CONTRACT, world_contract=WORLD_CONTRACT,
                   model_state_dict=model.state_dict(), ema_model_state_dict=model.state_dict())
    torch.save(payload, path)
    restored, _ = load_joint_checkpoint(path, representation=representation)
    for a, b in zip(net(**batch), restored.denoiser(**batch)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    payload["representation"] = "tau_r" if representation == "c" else "c"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="representation mismatch"):
        load_joint_checkpoint(path)


@pytest.mark.parametrize("representation", ["c", "tau_r"])
def test_late_matches_legacy_and_position_parameter_counts(representation):
    legacy = FrozenResidualDenoiser(bundle(), norm(), variant="jd_world", width=16, world_width=16,
                                    attention_heads=2, world_dropout=0.).eval()
    open_gates(legacy)
    new = AblationResidualDenoiser(bundle(), norm(), **options("B", representation)).eval()
    state = dict(legacy.state_dict(), ablation_identity=new.ablation_identity)
    new.load_state_dict(state, strict=True)
    batch = inputs()
    for a, b in zip(legacy(**batch), new(**batch)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    counts = []
    for experiment in ("B", "C", "D"):
        net = AblationResidualDenoiser(bundle(), norm(), **options(experiment, representation)).eval()
        counts.append(sum(p.numel() for p in net.parameters()))
        trace, handles = [], []
        for name, module in [("B1", net.blocks[0]), ("B2", net.blocks[1]), ("B3", net.blocks[2]), ("W", net.world_attention)]:
            handles.append(module.register_forward_hook(lambda m, a, o, name=name: trace.append(name)))
        net(**batch)
        for handle in handles:
            handle.remove()
        assert trace == {"B": ["B1", "B2", "B3", "W"], "C": ["B1", "W", "B2", "B3"],
                         "D": ["W", "B1", "B2", "B3"]}[experiment]
    assert len(set(counts)) == 1


def test_reject_cross_experiment_and_representation_weights():
    source = AblationResidualDenoiser(bundle(), norm(), **options("B", "c"))
    for experiment, representation in (("C", "c"), ("B", "tau_r")):
        target = AblationResidualDenoiser(bundle(), norm(), **options(experiment, representation))
        with pytest.raises(RuntimeError, match="identity mismatch"):
            target.load_state_dict(source.state_dict())
    with pytest.raises(ValueError, match="variant mismatch"):
        AblationResidualDenoiser(bundle(), norm(), **dict(options("T0", "c"), variant="jd_world"))
    with pytest.raises(ValueError, match="representation mismatch"):
        _validate_model_representation(options("T0", "c"), "tau_r")


class TinyDataset:
    def __init__(self):
        self.normalization = norm()
        self.snapshot = dict(identity="fixture", robot_hashes={}, static_geometry_hashes={})
        self.entries = [dict(family=0), dict(family=1)]
        self.batch = {k: v for k, v in inputs().items() if k != "step"}

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return {k: v[index].clone() for k, v in self.batch.items()}

    def close(self):
        pass


@pytest.mark.parametrize("representation", ["c", "tau_r"])
@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_training_warmup_resume_and_experiment_isolation(tmp_path, experiment, representation):
    prior = bundle()
    prior["robot_hashes"] = {}
    prior_path = tmp_path / "prior.pt"
    torch.save(prior, prior_path)
    cfg = options(experiment, representation)
    cfg["prior_path"] = str(prior_path)
    config = dict(variant=cfg["variant"], representation=representation, model=cfg,
                  diffusion=dict(num_diffusion_steps=3), training=dict(device="cpu", torch_threads=2,
                  max_steps=1, batch_size=2, accumulate_steps=1, timing_warmup_steps=1,
                  tensorboard=False, checkpoint_every=1, validate_every=1, seed=23))
    data = TinyDataset()

    def run(config, directory, resume=None):
        with ExitStack() as resources:
            return _train_jointdual(config, tmp_path / "snapshot.json", directory,
                                    data, data, resources=resources, resume=resume)

    path = run(config, tmp_path / "run")
    first = torch.load(path, weights_only=False)
    assert torch.count_nonzero(first["model_state_dict"]["denoiser.spatial_head.weight"]) == 0
    config["training"]["max_steps"] = 2
    run(config, tmp_path / "run", resume=path)
    trained = torch.load(path, weights_only=False)
    assert torch.count_nonzero(trained["model_state_dict"]["denoiser.spatial_head.weight"]) > 0
    straight = torch.load(run(config, tmp_path / "straight"), weights_only=False)
    for field in ("model_state_dict", "ema_model_state_dict"):
        for key, value in trained[field].items():
            torch.testing.assert_close(value, straight[field][key], atol=0, rtol=0)
    restored, _ = load_joint_checkpoint(path)
    assert restored.denoiser.experiment == experiment
    changed = copy.deepcopy(config)
    changed["training"]["max_steps"] = 3
    changed["model"]["experiment"] = "C" if experiment == "B" else "B"
    changed["variant"] = changed["model"]["variant"] = "jd_world"
    with pytest.raises(ValueError, match="contract mismatch"):
        run(changed, tmp_path / "wrong-experiment", resume=path)
