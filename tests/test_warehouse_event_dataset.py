from itertools import islice
from types import SimpleNamespace

import torch

from mpd.datasets.spacetime_schema import load_panda_robot_bundle
from mpd.datasets.warehouse_event_dataset import REPO, WarehouseEventCollator, WarehouseEventSampler


def _collator(dynamic):
    normalization = dict(
        control_points=dict(mean=[0.0] * 7, std=[1.0] * 7),
        qs=dict(mean=[0.0] * 7, std=[1.0] * 7),
        ee_goal_position=dict(mean=[0.0] * 3, std=[1.0] * 3),
    )
    source = None
    if dynamic:
        source = SimpleNamespace(
            normalization=dict(
                q_mean=[0.0] * 7,
                q_std=[1.0] * 7,
                tau_r=dict(mean=[0.0] * 6, std=[1.0] * 6),
                ee=dict(mean=[0.0] * 12, std=[1.0] * 12),
            )
        )
    return WarehouseEventCollator(
        SimpleNamespace(
            _dynamic=source,
            manifest=dict(prior_normalization=normalization, robot_hashes=load_panda_robot_bundle(REPO).hashes),
        )
    )


def _samples(dynamic):
    start = torch.tensor([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.0])
    p = start.repeat(16, 1)
    p[:, 0] = torch.linspace(0, 0.5, 16)
    sample = dict(p=p, q_start=start, sample_index=torch.tensor(9), family_id=torch.tensor(4))
    if dynamic:
        sample.update(z=torch.zeros(6), source_goal=torch.zeros(12))
    return [dict(sample, event_phase=torch.tensor([phase], dtype=torch.float64)) for phase in (0.55, 1.0)]


def test_static_events_keep_the_same_complete_path_and_hide_the_endpoint():
    batch = _collator(False)(_samples(False))
    assert torch.equal(batch["p"][0], batch["p"][1])
    assert torch.equal(batch["labels"]["q_event"][1], batch["labels"]["q_end"][1])
    assert not torch.allclose(batch["labels"]["q_event"][0], batch["labels"]["q_end"][0])
    assert "q_end" not in batch["spatial_condition"]
    assert "event_twist" not in batch["spatial_condition"]
    assert "z" not in batch


def test_dynamic_twist_uses_physical_seconds_and_matches_fk_difference():
    collator = _collator(True)
    samples = _samples(True)
    batch = collator(samples)
    joint = batch["joint_condition"]
    assert joint["event_twist_mask"][1].all() and not joint["event_twist"][1].count_nonzero()
    assert batch["labels"]["event_time_s"][1] == batch["labels"]["duration_s"][1]

    sample = samples[0]
    codec = collator._codec
    context = codec.prepare(codec.full_path(sample["p"][None], sample["q_start"][None]), sample["z"][None])
    seconds = batch["labels"]["event_time_s"][0].double() + torch.tensor([-0.001, 0.001], dtype=torch.float64)
    phases = codec.phase_at_times(context, seconds)
    q = codec.evaluate(context, phases).q[0]
    poses = collator._kinematics[0](q)[0]
    v_fd = (poses[1, :, 3] - poses[0, :, 3]) / 0.002
    torch.testing.assert_close(joint["event_twist"][0, :3].double(), v_fd, atol=2e-4, rtol=1e-3)


def test_sampler_draws_one_world_per_family_and_repeats_by_epoch():
    class Dataset:
        source, split = "multiworld", "train"
        _dynamic = SimpleNamespace(entries=[dict(family=family) for family in (0, 0, 1, 2, 2)])

        def __len__(self):
            return len(self._dynamic.entries)

    dataset = Dataset()
    sampler = WarehouseEventSampler(dataset, seed=8, terminal_probability=0)
    first = list(sampler)
    assert first == list(sampler)
    assert len({dataset._dynamic.entries[index]["family"] for index, _ in first}) == 3
    assert all(0 < phase < 1 for _, phase in first)
    sampler.set_epoch(0, offset=1)
    assert list(sampler) == first[1:] and len(sampler) == len(first) - 1
    sampler.set_epoch(1)
    assert first != list(sampler)
    dataset.split = "validation"
    sampler = WarehouseEventSampler(dataset)
    phases = (1.0, 0.10, 0.35, 0.55, 0.75, 0.90, 0.95, 0.99)
    assert list(islice(sampler, len(phases))) == [(0, phase) for phase in phases]
    assert len(sampler) == len(dataset) * len(phases)


def test_default_training_phase_mix():
    class Dataset:
        source, split = "static", "train"

        def __len__(self):
            return 50000

    phases = torch.tensor([s for _, s in WarehouseEventSampler(Dataset(), seed=42)])
    assert (phases > 0).all()
    groups = (phases == 1, phases < 0.25, (phases >= 0.25) & (phases < 0.85), (phases >= 0.85) & (phases < 1))
    fractions = torch.stack([group.float().mean() for group in groups])
    torch.testing.assert_close(fractions, torch.tensor([0.30, 0.10, 0.50, 0.10]), atol=0.01, rtol=0)
