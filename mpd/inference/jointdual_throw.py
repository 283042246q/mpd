"""Release-point kinematics and loss for an interior JointDual phase."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math

import numpy as np
import torch


GRAVITY_M_S2 = 9.81
PHASE_DISTRIBUTIONS = ("uniform", "early", "late", "center", "edges")


@dataclass(frozen=True)
class ThrowGoal:
    phase: float | None = None
    position: tuple[float, float, float] | None = None
    velocity: tuple[float, float, float] | None = None
    offset_ee: tuple[float, float, float] = (0.0, 0.0, 0.0)
    position_tolerance_m: float = 0.03
    velocity_tolerance_m_s: float = 0.15
    position_weight: float = 0.002
    velocity_weight: float = 0.006
    ground_z_m: float = 0.0
    mode: str = "release"
    landing_position_xy: tuple[float, float] | None = None
    landing_weight: float = 0.008
    landing_scale_m: float = 0.05
    landing_radius_m: float | None = None
    landing_half_extents_xy: tuple[float, float] | None = None
    stop_center_xyz: tuple[float, float, float] | None = None
    stop_radius_m: float | None = None
    phase_bounds: tuple[float, float] = (0.25, 0.85)
    phase_distribution: str = "uniform"
    phase_lr: float = 0.05
    phase_step_cap: float = 0.025
    release_center_xyz: tuple[float, float, float] | None = None
    release_radius_m: float | None = None
    release_margin_m: float = 0.0
    stop_margin_m: float = 0.0

    @classmethod
    def from_request(cls, fields):
        try:
            if not isinstance(fields, Mapping):
                raise ValueError("expected a JSON object")
            values = dict(fields)
            for key, dimension in (
                ("position", 3),
                ("velocity", 3),
                ("offset_ee", 3),
                ("landing_position_xy", 2),
                ("landing_half_extents_xy", 2),
                ("stop_center_xyz", 3),
                ("release_center_xyz", 3),
                ("phase_bounds", 2),
            ):
                if key in values and (values[key] is not None or key in ("offset_ee", "phase_bounds")):
                    vector = np.asarray(values[key], dtype=float)
                    if vector.shape != (dimension,) or not np.isfinite(vector).all():
                        raise ValueError(f"{key} must be a finite {dimension}-vector")
                    values[key] = tuple(vector.tolist())
            goal = cls(**values)
            if goal.mode != "throwing" and (
                goal.phase is None or not math.isfinite(goal.phase) or not 0 < goal.phase < 1
            ):
                raise ValueError("phase must be strictly between 0 and 1")
            if goal.mode != "throwing" and any(
                value is not None
                for value in (
                    goal.stop_center_xyz,
                    goal.stop_radius_m,
                    goal.landing_radius_m,
                    goal.landing_half_extents_xy,
                    goal.release_center_xyz,
                    goal.release_radius_m,
                )
            ):
                raise ValueError("region geometry requires throwing mode")
            if goal.mode != "throwing" and (goal.release_margin_m != 0 or goal.stop_margin_m != 0):
                raise ValueError("region margins require throwing mode")
            for value in (goal.position_tolerance_m, goal.velocity_tolerance_m_s, goal.landing_scale_m):
                if not math.isfinite(value) or value <= 0:
                    raise ValueError("tolerances and landing scale must be positive and finite")
            for value in (goal.position_weight, goal.velocity_weight, goal.landing_weight):
                if not math.isfinite(value) or value < 0:
                    raise ValueError("weights must be nonnegative and finite")
            if not math.isfinite(goal.ground_z_m):
                raise ValueError("ground height must be finite")
            if goal.mode == "release":
                if goal.position is None or goal.velocity is None or goal.landing_position_xy is not None:
                    raise ValueError("release mode requires position and velocity")
                if goal.position[2] <= goal.ground_z_m:
                    raise ValueError("target release height must be above the ground plane")
            elif goal.mode == "landing":
                if goal.landing_position_xy is None or goal.position is not None or goal.velocity is not None:
                    raise ValueError("landing mode requires landing_position_xy and omits position and velocity")
            elif goal.mode == "throwing":
                if (
                    goal.phase is not None
                    or goal.position is not None
                    or goal.velocity is not None
                    or goal.landing_position_xy is None
                    or goal.stop_center_xyz is None
                ):
                    raise ValueError("throwing requires landing_position_xy and stop_center_xyz with random phases")
                if (goal.landing_radius_m is None) == (goal.landing_half_extents_xy is None):
                    raise ValueError("provide either landing_radius_m or landing_half_extents_xy")
                landing_extents = (
                    (goal.landing_radius_m,) if goal.landing_radius_m is not None else goal.landing_half_extents_xy
                )
                if any(not math.isfinite(value) or value <= 0 for value in landing_extents):
                    raise ValueError("landing dimensions must be finite and positive")
                for key in ("stop_radius_m", "phase_lr", "phase_step_cap"):
                    value = getattr(goal, key)
                    if value is None or not math.isfinite(value) or value <= 0:
                        raise ValueError(f"{key} must be finite and positive")
                if (goal.release_center_xyz is None) != (goal.release_radius_m is None):
                    raise ValueError("release_center_xyz and release_radius_m must be supplied together")
                if goal.release_radius_m is not None and (
                    not math.isfinite(goal.release_radius_m) or goal.release_radius_m <= 0
                ):
                    raise ValueError("release_radius_m must be finite and positive")
                if goal.release_radius_m is None and goal.release_margin_m != 0:
                    raise ValueError("release_margin_m requires a release region")
                for key, radius in (
                    ("release_margin_m", goal.release_radius_m),
                    ("stop_margin_m", goal.stop_radius_m),
                ):
                    margin = getattr(goal, key)
                    if not math.isfinite(margin) or margin < 0 or (radius is not None and margin >= radius):
                        raise ValueError(f"{key} must satisfy 0 <= margin < radius")
                if not 0 < goal.phase_bounds[0] < goal.phase_bounds[1] < 1:
                    raise ValueError("phase_bounds must be ascending and strictly between 0 and 1")
                if goal.phase_distribution not in PHASE_DISTRIBUTIONS:
                    raise ValueError("phase_distribution must be one of " + ", ".join(PHASE_DISTRIBUTIONS))
            else:
                raise ValueError("mode must be release, landing, or throwing")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid throw goal: {exc}") from exc
        return goal

    def initial_phases(self, count, seed, device):
        # A separate CPU RNG keeps both the trajectory noise and phase quantiles paired.
        generator = torch.Generator().manual_seed(seed)
        quantiles = torch.rand(count, generator=generator, dtype=torch.float64)
        if self.phase_distribution == "early":
            quantiles = quantiles.square()
        elif self.phase_distribution == "late":
            quantiles = 1 - (1 - quantiles).square()
        elif self.phase_distribution == "center":
            quantiles = torch.where(quantiles < 0.5, (quantiles * 0.5).sqrt(), 1 - ((1 - quantiles) * 0.5).sqrt())
        elif self.phase_distribution == "edges":
            centered = 2 * quantiles - 1
            quantiles = 0.5 * (1 + centered.sign() * centered.abs().sqrt())
        lo, hi = self.phase_bounds
        return (lo + (hi - lo) * quantiles).to(device)

    def errors(self, position, velocity):
        return (
            (position - position.new_tensor(self.position)).norm(dim=-1),
            (velocity - velocity.new_tensor(self.velocity)).norm(dim=-1),
        )

    def landing_error_squared(self, position, velocity):
        return self.landing_offset(position, velocity).square().sum(-1)

    def landing_offset(self, position, velocity):
        xy = ballistic_landing_xy(position, velocity, self.ground_z_m)
        return xy - xy.new_tensor(self.landing_position_xy)

    def landing_region_violation(self, offset):
        if self.landing_half_extents_xy is not None:
            return torch.relu(offset.abs() - offset.new_tensor(self.landing_half_extents_xy)).square().sum(-1)
        return region_violation_squared(offset, self.landing_radius_m)

    def landing_in_region(self, offset):
        if self.landing_half_extents_xy is not None:
            return (offset.abs() <= offset.new_tensor(self.landing_half_extents_xy)).all(-1)
        return offset.square().sum(-1) <= self.landing_radius_m**2

    @property
    def release_inner_radius_m(self):
        return self.release_radius_m - self.release_margin_m

    @property
    def stop_inner_radius_m(self):
        return self.stop_radius_m - self.stop_margin_m

    def metrics(self, position, velocity, time_s):
        position, velocity = np.asarray(position), np.asarray(velocity)
        actual_landing = landing_point(position, velocity, self.ground_z_m)
        position_error = velocity_error = release_within_tolerance = None
        if self.mode in ("landing", "throwing"):
            target_landing = np.array([*self.landing_position_xy, self.ground_z_m])
        else:
            target_position, target_velocity = np.asarray(self.position), np.asarray(self.velocity)
            target_landing = landing_point(target_position, target_velocity, self.ground_z_m)
            position_error = float(np.linalg.norm(position - target_position))
            velocity_error = float(np.linalg.norm(velocity - target_velocity))
            release_within_tolerance = (
                position_error <= self.position_tolerance_m and velocity_error <= self.velocity_tolerance_m_s
            )
        return dict(
            target=asdict(self),
            release_time_s=float(time_s),
            release_position_m=position.tolist(),
            release_velocity_m_s=velocity.tolist(),
            release_position_error_m=position_error,
            release_velocity_error_m_s=velocity_error,
            release_within_tolerance=release_within_tolerance,
            expected_landing_position_m=target_landing.tolist(),
            achieved_landing_position_m=actual_landing.tolist() if actual_landing is not None else None,
            landing_position_error_m=(
                float(np.linalg.norm(actual_landing - target_landing)) if actual_landing is not None else None
            ),
            gravity_m_s2=GRAVITY_M_S2,
        )


def landing_point(position, velocity, ground_z_m):
    """First descending intersection of a ballistic point mass and a horizontal plane."""
    height = position[2] - ground_z_m
    if height < 0:
        return None
    vertical_speed = velocity[2]
    root = math.sqrt(vertical_speed**2 + 2 * GRAVITY_M_S2 * height)
    # Rationalize the root when the initial velocity already points down.
    time = 2 * height / (root - vertical_speed) if vertical_speed < 0 else (vertical_speed + root) / GRAVITY_M_S2
    return np.array([*(position[:2] + time * velocity[:2]), ground_z_m])


def ballistic_landing_xy(position, velocity, ground_z_m):
    """Differentiable landing projection, extended to ground level for below-plane inputs."""
    height = (position[..., 2] - ground_z_m).clamp_min(0)
    vertical_speed = velocity[..., 2]
    # Bound the square root's derivative at grazing contact.
    discriminant = vertical_speed.square() + 2 * GRAVITY_M_S2 * height
    root = torch.where(discriminant == 0, 0.0, discriminant.clamp_min(1e-12).sqrt())
    upward_time = (vertical_speed + root) / GRAVITY_M_S2
    downward_time = 2 * height / (root - vertical_speed).clamp_min(1e-6)
    time = torch.where(vertical_speed < 0, downward_time, upward_time)
    return position[..., :2] + time[..., None] * velocity[..., :2]


def region_violation_squared(offset, radius):
    return torch.relu(torch.linalg.vector_norm(offset, dim=-1) - radius).square()


def release_state(codec, context, robot, goal, phase=None):
    """Evaluate the held point and its velocity in the robot base frame."""
    phase = context["p"].new_tensor([goal.phase]) if phase is None else phase[:, None]
    sample = codec.evaluate(context, phase)
    position, velocity = held_point_state(robot, sample.q[:, 0], sample.dq[:, 0], goal.offset_ee)
    return position, velocity, sample.time_from_start[:, 0]


def held_point_state(robot, q, dq, offset_ee):
    """Cartesian position and velocity of a point rigidly attached to the tool."""
    q = q.to(**robot.tensor_args)
    jacobians, poses = robot.jfk_s_ee(q)
    pose = poses[0]
    position = pose[:, :3, 3] + pose[:, :3, :3] @ q.new_tensor(offset_ee)
    twist = (jacobians[0] @ dq.to(q).unsqueeze(-1)).squeeze(-1)
    # TorchKin returns a spatial twist about the base-frame origin.
    velocity = twist[:, :3] + torch.linalg.cross(twist[:, 3:], position)
    return position, velocity
