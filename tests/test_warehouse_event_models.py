import torch

from mpd.models.diffusion_models.warehouse_event import build_event_spatial, EventResidualDenoiser, joint_event_task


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
