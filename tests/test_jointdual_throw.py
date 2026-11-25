import unittest

import numpy as np
import torch

from mpd.inference.jointdual_throw import (
    ThrowGoal,
    ballistic_landing_xy,
    landing_point,
    region_violation_squared,
    release_state,
)
from mpd.parametric_trajectory.joint_timing_codec import JointTimingCodec
from torch_robotics.robots import RobotPanda


class JointDualThrowTest(unittest.TestCase):
    def test_throw_velocity_and_gradients_match_finite_differences(self):
        tensor_args = dict(device=torch.device("cpu"), dtype=torch.float64)
        robot = RobotPanda(tensor_args=tensor_args)
        start = (robot.q_pos_min + robot.q_pos_max) / 2
        rng = torch.Generator().manual_seed(239)
        p = (torch.randn(1, 16, 7, generator=rng, **tensor_args) * 0.015).requires_grad_()
        z = (torch.randn(1, 6, generator=rng, **tensor_args) * 0.2).requires_grad_()
        codec = JointTimingCodec(
            dict(q_mean=start, q_std=torch.ones_like(start), tau_r=dict(mean=[0] * 6, std=[1] * 6)),
            "tau_r",
            robot.dq_max,
            robot.ddq_max,
        )
        goal = ThrowGoal(0.63, (0.4, 0.2, 0.5), (0.2, 0.1, 0.3), offset_ee=(0.02, 0.01, 0.06))
        context = codec.prepare(codec.full_path(p, start), z)
        position, velocity, _ = release_state(codec, context, robot, goal)
        ds = 1e-5
        with torch.no_grad():
            samples = codec.evaluate(context, p.new_tensor([goal.phase - ds, goal.phase + ds]))
            poses = robot.get_EE_pose(samples.q[0])
            held_points = poses[:, :3, 3] + poses[:, :3, :3] @ p.new_tensor(goal.offset_ee)
            numerical_velocity = (held_points[1] - held_points[0]) / samples.time_from_start.diff().item()
        torch.testing.assert_close(velocity[0], numerical_velocity, atol=5e-5, rtol=1e-3)

        landing_goal = ThrowGoal.from_request(
            dict(mode="landing", phase=goal.phase, landing_position_xy=[0.7, 0.3], offset_ee=goal.offset_ee)
        )

        def make_objective(landing):
            def objective(space, timing):
                decoded = codec.prepare(codec.full_path(space, start), timing)
                point, vel, _ = release_state(codec, decoded, robot, goal)
                if landing:
                    return landing_goal.landing_error_squared(point, vel).sum()
                return (vel - vel.new_tensor(goal.velocity)).square().sum()

            return objective

        def directional_check(value, grad, objective_fn):
            direction = torch.randn(value.shape, generator=rng, **tensor_args)
            numerical = (objective_fn(value + ds * direction) - objective_fn(value - ds * direction)) / (2 * ds)
            torch.testing.assert_close((grad * direction).sum(), numerical, atol=1e-7, rtol=1e-4)

        assert position.shape == (1, 3)
        for landing in (False, True):
            objective = make_objective(landing)
            dp, dz = torch.autograd.grad(objective(p, z), (p, z))
            assert dp.norm() > 0 and dz.norm() > 0
            with torch.no_grad():
                directional_check(p, dp, lambda value: objective(value, z))
                directional_check(z, dz, lambda value: objective(p, value))

        phased_goal = ThrowGoal.from_request(
            dict(
                mode="throwing",
                landing_position_xy=[1.8, 1.2],
                landing_radius_m=0.03,
                stop_center_xyz=[0.4, 0.2, 0.5],
                stop_radius_m=0.03,
                offset_ee=goal.offset_ee,
            )
        )
        phases = p.new_tensor([goal.phase], requires_grad=True)

        def phase_objective(phase):
            point, vel, _ = release_state(codec, context, robot, phased_goal, phase)
            xy = ballistic_landing_xy(point, vel, phased_goal.ground_z_m)
            return region_violation_squared(xy - xy.new_tensor(phased_goal.landing_position_xy), 0.03).sum()

        (gradient,) = torch.autograd.grad(phase_objective(phases), phases)
        assert gradient.abs().item() > 1e-5
        with torch.no_grad():
            directional_check(phases, gradient, phase_objective)

    def test_throwing_regions_and_paired_initial_phases(self):
        fields = dict(
            mode="throwing",
            landing_position_xy=[0.6, 0.2],
            landing_radius_m=0.05,
            stop_center_xyz=[0.4, 0.2, 0.5],
            stop_radius_m=0.03,
        )
        phases = [
            ThrowGoal.from_request(dict(fields, phase_distribution=name)).initial_phases(100, 42, "cpu")
            for name in ("early", "uniform", "late")
        ]
        assert (0.25 < phases[0]).all() and (phases[2] < 0.85).all()
        assert (phases[0] < phases[1]).all() and (phases[1] < phases[2]).all()
        assert all(phase.unique().numel() == 100 for phase in phases)

        center, edges = [
            ThrowGoal.from_request(dict(fields, phase_distribution=name)).initial_phases(100, 42, "cpu")
            for name in ("center", "edges")
        ]
        uniform_distance = (phases[1] - 0.55).abs()
        assert ((center - 0.55).abs() < uniform_distance).all()
        assert ((edges - 0.55).abs() > uniform_distance).all()

        offsets = torch.tensor([[0.0, 0.0], [0.02, 0.0], [0.04, 0.0]], requires_grad=True)
        losses = region_violation_squared(offsets, 0.03)
        torch.testing.assert_close(losses, torch.tensor([0.0, 0.0, 0.01**2]))
        (grad,) = torch.autograd.grad(losses.sum(), offsets)
        torch.testing.assert_close(grad, torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.02, 0.0]]))

    def test_throw_goal_and_landing_plane(self):
        fields = dict(phase=0.5, position=[0, 0, 4.905], velocity=[2, 0, 0])
        goal = ThrowGoal.from_request(fields)
        np.testing.assert_allclose(landing_point(np.array(goal.position), np.array(goal.velocity), 0), [2, 0, 0])
        metrics = goal.metrics(goal.position, (2, 0.1, 0), 1.0)
        assert metrics["release_within_tolerance"]
        self.assertAlmostEqual(metrics["landing_position_error_m"], 0.1)
        for invalid in (dict(phase=1), dict(velocity=[1, 2]), dict(ground_z_m=5), dict(velocity_weight=-1)):
            with self.assertRaisesRegex(ValueError, "invalid throw goal"):
                ThrowGoal.from_request(dict(fields, **invalid))

    def test_rectangular_landing_region(self):
        fields = dict(
            mode="throwing",
            landing_position_xy=[0.6, 0.2],
            landing_half_extents_xy=[0.04, 0.03],
            stop_center_xyz=[0.4, 0.2, 0.5],
            stop_radius_m=0.03,
        )
        goal = ThrowGoal.from_request(fields)
        offsets = torch.tensor([[0.039, 0.029], [0.05, 0.05]], requires_grad=True)
        assert goal.landing_in_region(offsets).tolist() == [True, False]
        cost = goal.landing_region_violation(offsets)
        torch.testing.assert_close(cost, torch.tensor([0.0, 0.01**2 + 0.02**2]))
        (gradient,) = torch.autograd.grad(cost.sum(), offsets)
        torch.testing.assert_close(gradient, torch.tensor([[0.0, 0.0], [0.02, 0.04]]))
        with self.assertRaisesRegex(ValueError, "either"):
            ThrowGoal.from_request(dict(fields, landing_radius_m=0.03))

    def test_throwing_margin_penalizes_shell_inside_outer_acceptance(self):
        fields = dict(
            mode="throwing",
            landing_position_xy=[0.6, 0.2],
            landing_radius_m=0.03,
            stop_center_xyz=[0.4, 0.2, 0.5],
            stop_radius_m=0.03,
            stop_margin_m=0.01,
            release_center_xyz=[0.5, 0.2, 0.6],
            release_radius_m=0.06,
            release_margin_m=0.02,
        )
        goal = ThrowGoal.from_request(fields)
        for inner, outer in (
            (goal.release_inner_radius_m, goal.release_radius_m),
            (goal.stop_inner_radius_m, goal.stop_radius_m),
        ):
            offsets = torch.tensor([[0.5 * inner, 0, 0], [(inner + outer) / 2, 0, 0]], requires_grad=True)
            losses = region_violation_squared(offsets, inner)
            assert losses[0] == 0 and losses[1] > 0
            assert (offsets.norm(dim=-1) <= outer).all()
            (gradient,) = torch.autograd.grad(losses.sum(), offsets)
            assert gradient[0, 0] == 0 and gradient[1, 0] > 0
        for invalid in (dict(stop_margin_m=0.03), dict(release_margin_m=-0.01), dict(release_center_xyz=None)):
            with self.assertRaisesRegex(ValueError, "invalid throw goal"):
                ThrowGoal.from_request(dict(fields, **invalid))

    def test_landing_target_and_ballistics(self):
        fields = dict(mode="landing", phase=0.6, landing_position_xy=[0.6, -0.15], ground_z_m=0.1)
        goal = ThrowGoal.from_request(fields)
        points = torch.tensor([[0.4, 0.2, 0.8], [0.6, 0.1, 0.1]], dtype=torch.float64, requires_grad=True)
        for vz in (-0.4, 0.0, 0.4):
            velocities = torch.tensor([[0.5, -0.2, vz]] * 2, dtype=torch.float64, requires_grad=True)
            actual = ballistic_landing_xy(points, velocities, goal.ground_z_m)
            expected = np.array(
                [
                    landing_point(p, v, goal.ground_z_m)[:2]
                    for p, v in zip(points.detach().numpy(), velocities.detach().numpy())
                ]
            )
            np.testing.assert_allclose(actual.detach().numpy(), expected)
            for gradient in torch.autograd.grad(actual.sum(), (points, velocities)):
                assert torch.isfinite(gradient).all()
        metrics = goal.metrics([0.6, -0.15, 0.6], [0, 0, 0], 1.0)
        assert metrics["landing_position_error_m"] == 0
        assert metrics["release_within_tolerance"] is None
        for invalid in (dict(landing_position_xy=None), dict(landing_position_xy=[1, 2, 3]), dict(position=[1, 2, 3])):
            with self.assertRaisesRegex(ValueError, "invalid throw goal"):
                ThrowGoal.from_request(dict(fields, **invalid))
