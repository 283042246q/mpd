import torch

from mpd.models.diffusion_models.warehouse_event import (
    EventResidualDenoiser, build_event_spatial, joint_event_task, select_event_task,
)


def test_joint_event_order_and_frozen_spatial_prediction():
    spatial = build_event_spatial()
    stats = dict(control_points=dict(mean=[1.] * 7, std=[2.] * 7), qs=dict(mean=[-1.] * 7, std=[4.] * 7))
    jd = EventResidualDenoiser(spatial, stats).train()
    task = torch.randn(2, 28)
    q, position, rotation, phase, twist, time, mask = task.split([7, 3, 9, 1, 6, 1, 1], dim=-1)
    condition = dict(q_start=q, event_position=position, event_rotation=rotation, event_phase=phase, event_twist=twist, event_time=time, has_time=mask)
    torch.testing.assert_close(joint_event_task(condition), task)
    assert not spatial.training and not any(p.requires_grad for p in spatial.parameters())
    p, z, step = torch.randn(2, 16, 7), torch.randn(2, 6), torch.tensor([0, 50])
    with torch.no_grad():
        # Both layers must see the same physical q0, pose and phase.
        context = spatial.context_model(**dict(condition, q_start=(q * 2 + 2) / 4))
        expected = spatial.model(p, step, context)
        prediction, timing = jd(p, z, step, task)
        torch.testing.assert_close(prediction, expected)
        assert timing.shape == z.shape
        changed = task.clone()
        changed[:, -2:] += 1
        torch.testing.assert_close(jd.spatial_only(p, step, changed), expected)
        assert not torch.equal(jd(p, z, step, changed)[1], timing)


def test_tangent_prior_uses_velocity_direction_and_zero_at_terminal():
    spatial = build_event_spatial(include_tangent=True)
    stats = dict(control_points=dict(mean=[0.] * 7, std=[1.] * 7),
                 qs=dict(mean=[0.] * 7, std=[1.] * 7))
    jd = EventResidualDenoiser(spatial, stats)
    assert jd.architecture_version == "warehouse_event_jd_tangent_v2"
    task = torch.zeros(3, 28)
    task[:, 19] = torch.tensor([.5, 1., .5])
    task[0, 20:23] = torch.tensor([3., 4., 0.])
    task[1, 20:23] = torch.tensor([3., 4., 0.])
    p, step = torch.randn(3, 16, 7), torch.tensor([0, 10, 50])
    fields = dict(q_start=task[:, :7], event_position=task[:, 7:10],
                  event_rotation=task[:, 10:19], event_phase=task[:, 19:20],
                  event_tangent=torch.tensor([[.6, .8, 0.], [0., 0., 0.], [0., 0., 0.]]))
    with torch.no_grad():
        expected = spatial.model(p, step, spatial.context_model(**fields))
        torch.testing.assert_close(jd.spatial_only(p, step, task), expected)


def test_linear_context_matches_offline_and_online_layouts():
    spatial = build_event_spatial(include_tangent=True)
    stats = {key: dict(mean=[0.] * 7, std=[1.] * 7) for key in ("control_points", "qs")}
    jd = EventResidualDenoiser(spatial, stats, context="linear")
    full = torch.randn(2, 28)
    q, position, rotation, phase, twist, time, mask = full.split([7, 3, 9, 1, 6, 1, 1], dim=-1)
    condition = dict(q_start=q, event_position=position, event_rotation=rotation,
                     event_phase=phase, event_twist=twist)
    linear = joint_event_task(condition, context="linear")
    updated = dict(condition, event_twist=torch.cat((twist[:, :3], torch.randn_like(twist[:, 3:])), dim=-1),
                   event_time=time, has_time=mask)
    torch.testing.assert_close(linear, joint_event_task(updated, context="linear"))
    torch.testing.assert_close(linear, select_event_task(full, "linear"))
    assert jd.task[0].in_features == 23
    assert jd.architecture_version == "warehouse_event_jd_tangent_v2_linear"
