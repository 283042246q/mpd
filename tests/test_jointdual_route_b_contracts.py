"""CPU contract tests only: no network forward, training, or planning."""
import copy
import hashlib
import pickle

import pytest
import torch
from torch import nn

from mpd.models.diffusion_models.jointdual_residual import (
    PRIOR_VERSION, FrozenResidualDenoiser, FrozenResidualDiffusion,
    PriorCoordinatesDataset, validate_prior,
)
from mpd.joint_training.trainer import _model_options, load_joint_checkpoint, CHECKPOINT_VERSION
from mpd.datasets.warehouse_joint_dataset import WORLD_CONTRACT
from mpd.parametric_trajectory.joint_timing_codec import CODEC_CONTRACT
from scripts.train.train_jointdual import load_config
from pathlib import Path


class NoForwardPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Linear(7, 7)
        self.model.n_support_points = 16
        self.context_model = nn.Linear(19, 8)
        self.state_dim = 7
        self.predict_epsilon = True
        self.register_buffer("alphas_cumprod", torch.tensor([.9, .6, .2]))

    def forward(self, *args, **kwargs):
        raise AssertionError("These tests must not execute model forwards")


def fixture_bundle():
    prior = NoForwardPrior()
    return dict(version=PRIOR_VERSION, model=prior,
        layout=dict(free_points=16, full_points=21, degree=5, dof=7),
        alpha_sha256=hashlib.sha256(prior.alphas_cumprod.numpy().tobytes()).hexdigest(),
        normalization={k: dict(mean=[1.]*d, std=[2.]*d)
                       for k, d in (("control_points", 7), ("qs", 7), ("ee_goal_position", 3))})


def norm():
    return dict(q_mean=[1.]*7, q_std=[2.]*7, ee=dict(mean=[0.]*12, std=[1.]*12))


@pytest.mark.parametrize("variant", ["jd_kin", "jd_world"])
@pytest.mark.parametrize("representation", ["c", "tau_r"])
def test_config_freeze_schedule_and_checkpoint_roundtrip(tmp_path, variant, representation):
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / f"scripts/train/cfgs/jointdual_route_b_{variant[3:]}_{representation}.yaml")
    assert (config["variant"], config["representation"]) == (variant, representation)
    cfg = dict(config["model"], variant=variant, width=8, layers=1, attention_heads=2, world_width=8)
    assert _model_options(cfg)["architecture_version"] == "route_b_v1"
    bundle = fixture_bundle()
    denoiser = FrozenResidualDenoiser(bundle, norm(), **cfg)
    model = FrozenResidualDiffusion(denoiser, num_diffusion_steps=3)
    model.train()
    assert not denoiser.prior.training
    assert not any(p.requires_grad for p in denoiser.prior.parameters())
    assert all(p.requires_grad for p in denoiser.spatial_head.parameters())
    assert all(torch.count_nonzero(p) == 0 for p in denoiser.spatial_head.parameters())
    assert hasattr(denoiser, "world_encoder") == (variant == "jd_world")
    assert torch.equal(model.alphas_cumprod, bundle["model"].alphas_cumprod)
    path = tmp_path / "checkpoint.pt"
    payload = dict(checkpoint_version=CHECKPOINT_VERSION, variant=variant, representation=representation,
        model_config=cfg, diffusion_config=dict(num_diffusion_steps=3), normalization=norm(),
        spatial_prior_bundle=bundle, codec_contract=CODEC_CONTRACT, world_contract=WORLD_CONTRACT,
        model_state_dict=model.state_dict(), ema_model_state_dict=model.state_dict())
    torch.save(payload, path)
    # prior_path does not exist: loading must use the embedded artifact.
    restored, _ = load_joint_checkpoint(path)
    assert not restored.training
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key]), key
    with pytest.raises(ValueError, match="representation mismatch"):
        load_joint_checkpoint(path, representation="c" if representation == "tau_r" else "tau_r")


class SampleDataset:
    def __init__(self):
        self.normalization = norm()
        self.normalization.update(q_mean=[0.]*7, q_std=[1.]*7)
        self.entries = [dict(family=1)]
    def __len__(self):
        return 1
    def __getitem__(self, index):
        return dict(p=torch.full((16, 7), 8.), task=torch.zeros(19), z=torch.arange(6.))


def test_clean_coordinate_conversion_and_pickle():
    source = SampleDataset()
    wrapped = PriorCoordinatesDataset(source, fixture_bundle())
    wrapped = pickle.loads(pickle.dumps(wrapped))
    sample = wrapped[0]
    # Explicitly do not clip out-of-range clean labels.
    assert torch.equal(sample["p"], torch.full((16, 7), 3.5))
    assert torch.equal(sample["task"][:7], torch.full((7,), -.5))
    assert torch.equal(sample["z"], source[0]["z"])
    assert source.normalization["q_mean"] == [0.]*7
    assert wrapped.entries == source.entries


def test_reject_wrong_layout_schedule_and_normalizer():
    bundle = fixture_bundle()
    bundle["model"].alphas_cumprod[0] = .8
    with pytest.raises(ValueError, match="hash"):
        validate_prior(bundle)
    bundle = fixture_bundle()
    bundle["normalization"]["control_points"]["std"][0] = 0
    with pytest.raises(ValueError, match="scale"):
        validate_prior(bundle)
    with pytest.raises(ValueError, match="steps"):
        FrozenResidualDiffusion(FrozenResidualDenoiser(fixture_bundle(), norm(), width=8), num_diffusion_steps=4)
