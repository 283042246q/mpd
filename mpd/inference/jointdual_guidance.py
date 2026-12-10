"""Physical joint guidance reusing Phase5 time-weighted costs."""

import torch
from torchlie.functional import SE3 as SE3_Func

from mpd.inference.jointdual_collision_backends import active_static_penalty, validate_backend
from mpd.inference.jointdual_throw import region_violation_squared, release_state
from mpd.inference.space_time_guidance import (
    SpaceTimeCostEvaluator,
    SpaceTimeTrajectoryState,
    SpaceTimeGuidanceSettings,
    _clip_per_candidate,
)
from mpd.parametric_trajectory.timing_spline import TimingSplineEvaluation


class _EmptyWorld:
    def minimum_signed_distance(self, points, **kwargs):
        return torch.full(points.shape[:-1], float("inf"), device=points.device, dtype=points.dtype)


class JointDualCostGuide:
    def __init__(
        self,
        codec,
        collision,
        world,
        q_start,
        ee_goal,
        *,
        cost_points=128,
        settings=None,
        gradient_backend="autograd",
        throw_goal=None,
    ):
        self.gradient_backend = validate_backend(gradient_backend)
        self.codec, self.collision, self.world = codec, collision, world
        self.q_start, self.ee_goal = q_start, ee_goal
        self.throw_goal = throw_goal
        self.release_phases = None
        self.cost_points = cost_points
        self.statistics = []
        # Request-local caches: constants have no graph; geometry is cached only
        # for detached spatial states. Never reuse a graph across guide calls.
        self._fixed_grid_cache = {}
        self._geometry_cache = []
        self.settings = settings or SpaceTimeGuidanceSettings(duration_min=2.0, duration_max=14.0)
        robot = collision.robot
        kwargs = dict(
            collision_margins=robot.link_collision_spheres_radii,
            cutoff_margin=collision.margin,
            velocity_limits=robot.dq_max,
            acceleration_limits=robot.ddq_max,
            settings=self.settings,
        )
        self.base_cost = SpaceTimeCostEvaluator(None, _EmptyWorld(), **kwargs)
        self.dynamic_cost = SpaceTimeCostEvaluator(None, world, **kwargs)

    def centers(self, q):
        q = q.to(**self.collision.tensor_args)
        parent = torch.stack(self.collision.robot.fk_collision_sphere_parent_links(q), dim=1)
        selected = parent[:, self.collision.robot.collision_sphere_parent_indices]
        return (
            torch.einsum("bsij,sj->bsi", selected[..., :3, :3], self.collision.robot.collision_sphere_local_positions)
            + selected[..., :3, 3]
        )

    def _fixed_grid(self, p):
        key = (len(p), p.device, p.dtype, self.cost_points)
        if key not in self._fixed_grid_cache:
            with torch.no_grad():
                phase = torch.linspace(0, 1, self.cost_points, device=p.device, dtype=p.dtype)
                phase = phase[None].expand(len(p), -1)
                basis = (self.codec.basis(phase, 21, 5), self.codec.basis(phase, len(self.codec.timing_knots) - 4, 3,
                                          knots=self.codec.timing_knots))
            self._fixed_grid_cache.clear()
            self._fixed_grid_cache[key] = (phase, basis)
        return self._fixed_grid_cache[key]

    def _geometry(self, p, *, with_query=False):
        # Keep the source alive: a data_ptr-only cache could match recycled memory.
        # The version also invalidates cached geometry after an in-place edit.
        cacheable = not p.requires_grad
        entry = None
        if cacheable:
            for source, version, cached in self._geometry_cache:
                if source is p and version == p._version:
                    entry = cached
                    break
        if entry is None:
            full = self.codec.full_path(p, self.q_start)
            canonical = self.codec.prepare_spatial(full)
            entry = dict(full=full, canonical=canonical)
            if cacheable:
                self._geometry_cache.append((p, p._version, entry))
                self._geometry_cache[:] = self._geometry_cache[-2:]
        if with_query and "query" not in entry:
            phase, basis = self._fixed_grid(entry["canonical"]["p"])
            query = tuple(torch.einsum("bsh,bhd->bsd", b, entry["canonical"]["p"]) for b in basis[0])
            positions = self.centers(query[0].reshape(-1, 7)).reshape(len(p), self.cost_points, -1, 3)
            entry.update(query=query, positions=positions, phase=phase, basis=basis)
        return entry

    def state(self, p, z, phase=None):
        if phase is not None:
            full = self.codec.full_path(p, self.q_start)
            context = self.codec.prepare(full, z)
            timing = self.codec.evaluate(context, phase)
            positions = self.centers(timing.q.reshape(-1, 7)).reshape(len(p), timing.q.shape[1], -1, 3)
        else:
            geometry = self._geometry(p, with_query=True)
            context = self.codec.prepare(geometry["full"], z, spatial=geometry["canonical"])
            timing = self.codec.evaluate(context, geometry["phase"], basis=geometry["basis"], spatial=geometry["query"])
            positions = geometry["positions"]
        return context, SpaceTimeTrajectoryState(timing.q, None, None, timing, collision_sphere_positions=positions)

    def _timing_cost(self, context, state):
        """All and only z-dependent terms on a fixed phase grid and spatial path."""
        total, breakdown, _ = self.base_cost(trajectory_state=state)
        feasible = (
            torch.isfinite(state.timing.duration)
            & (state.timing.duration <= 14 + 1e-8)
            & (state.timing.duration >= 2 - 1e-8)
        )
        risk = total * 0
        ids = torch.nonzero(feasible, as_tuple=False).flatten()
        if len(ids):
            timing = TimingSplineEvaluation(
                *[
                    getattr(state.timing, k).to(state.collision_sphere_positions).index_select(0, ids)
                    for k in ("phase", "log_density", "u", "u_s", "time_from_start", "duration", "q", "dq", "ddq")
                ]
            )
            subset = SpaceTimeTrajectoryState(
                timing.q, None, None, timing, collision_sphere_positions=state.collision_sphere_positions[ids]
            )
            _, parts, _ = self.dynamic_cost(trajectory_state=subset)
            risk = risk.index_copy(0, ids, parts["dynamic_collision"].to(risk))
            if self.settings.dynamic_guidance_enabled:
                total = total + self.settings.dynamic_collision_weight * risk
        return total, dict(breakdown, dynamic_collision=risk)

    def _release_cost(self, context, *, timing_only=False):
        goal = self.throw_goal
        position, velocity, _ = release_state(self.codec, context, self.collision.robot, goal, self.release_phases)
        if goal.mode in ("landing", "throwing"):
            if goal.mode == "throwing":
                landing_offset = goal.landing_offset(position, velocity)
                landing = goal.landing_region_violation(landing_offset)
            else:
                landing = goal.landing_error_squared(position, velocity)
            below_ground = torch.relu(goal.ground_z_m - position[:, 2]).square()
            cost = goal.landing_weight * (landing + below_ground) / goal.landing_scale_m**2
            parts = dict(landing_position=landing, release_below_ground=below_ground)
            if goal.release_center_xyz is not None and not timing_only:
                release = region_violation_squared(
                    position - position.new_tensor(goal.release_center_xyz), goal.release_inner_radius_m
                )
                cost = cost + goal.position_weight * release / goal.position_tolerance_m**2
                parts["release_position"] = release
            return cost, parts
        position_cost = (position - position.new_tensor(goal.position)).square().sum(-1)
        velocity_cost = (velocity - velocity.new_tensor(goal.velocity)).square().sum(-1)
        cost = goal.velocity_weight * velocity_cost / goal.velocity_tolerance_m_s**2
        if not timing_only:
            cost = cost + goal.position_weight * position_cost / goal.position_tolerance_m**2
        return cost, dict(release_position=position_cost, release_velocity=velocity_cost)

    def evaluate_time(self, p, z):
        """Time gradient on clean geometry, without static/self/goal evaluation.

        Positions on the fixed phase grid do not depend on z, including tau_r.
        Its path-dependent duration floor and all time derivatives remain intact.
        """
        if p.requires_grad:
            p = p.detach()
        context, state = self.state(p, z)
        total, breakdown = self._timing_cost(context, state)
        deadline = torch.relu(context["duration"] - 14).square() + torch.relu(2 - context["duration"]).square()
        if self.throw_goal is not None:
            release, parts = self._release_cost(context, timing_only=True)
            total = total + release
            breakdown.update(parts)
        return total + 10 * deadline, breakdown, context, state

    def clear_geometry_cache(self):
        self._geometry_cache.clear()

    def evaluate(self, p, z):
        context, state = self.state(p, z)
        total, breakdown = self._timing_cost(context, state)
        robot = self.collision.robot
        positions = state.collision_sphere_positions
        # Some Warehouse primitives expose SDF values but no analytic gradient
        # method. Autograd through their SDF preserves the same hinge objective.
        if self.gradient_backend == "active_static_sdf":
            margins = robot.link_collision_spheres_radii.to(positions) + self.collision.margin
            static_penalty = active_static_penalty(positions, margins, self.collision.field)
        else:
            static = self.collision.field.object_signed_distances(positions).amin(-2)
            margins = robot.link_collision_spheres_radii.to(static) + self.collision.margin
            static_penalty = torch.relu(margins - static).sum(-1).mean(-1)
        # Reuse the self field's stable analytic gradient without retaining every
        # sphere pair in the joint graph.
        with torch.no_grad():
            self_cost, self_grad = robot.df_collision_self.compute_distance_field_cost_and_gradient(
                positions.detach(), pair_chunk_size=4096
            )
        delta = positions - positions.detach()
        self_penalty = (self_cost + (delta * self_grad).sum((-1, -2))).mean(-1)
        achieved = robot.get_EE_pose(state.q[:, -1].to(**self.collision.tensor_args))
        goal = self.ee_goal.to(achieved)
        if self.throw_goal is not None and self.throw_goal.mode == "throwing":
            position_error = 0.5 * region_violation_squared(
                achieved[..., :3, 3] - goal[:3, 3], self.throw_goal.stop_inner_radius_m
            )
            orientation_error = torch.zeros_like(position_error)
        else:
            pose_error = SE3_Func.log(SE3_Func.compose(goal.expand_as(achieved), SE3_Func.inv(achieved)))
            position_error = 0.5 * pose_error[..., :3].square().sum(-1)
            orientation_error = 0.5 * pose_error[..., 3:].square().sum(-1)
        deadline = torch.relu(context["duration"] - 14).square() + torch.relu(2 - context["duration"]).square()
        total = total + 10 * static_penalty + self_penalty + position_error + orientation_error + 10 * deadline
        if self.throw_goal is not None:
            release, parts = self._release_cost(context)
            total = total + release
            breakdown.update(parts)
        return total, dict(breakdown, ee_position=position_error, ee_orientation=orientation_error), context, state

    @staticmethod
    def _duration_violation(duration):
        return torch.relu(duration - 14) + torch.relu(2 - duration)

    def violation(self, p, z):
        geometry = self._geometry(p)
        duration = self.codec.prepare(geometry["full"], z, spatial=geometry["canonical"])["duration"]
        return self._duration_violation(duration)

    @torch.no_grad()
    def _duration_backtrack(self, p, z, proposed_p, proposed_z, baseline_duration, *, decoupled):
        baseline = self.violation(p, z) if baseline_duration is None else self._duration_violation(baseline_duration)
        count = torch.zeros(len(p), device=p.device, dtype=torch.long)
        for _ in range(8):
            value = self.violation(proposed_p, proposed_z)
            invalid = ~torch.isfinite(value) | (value > baseline + 1e-6)
            if not invalid.any():
                return proposed_p.detach(), proposed_z.detach(), count, invalid
            count += invalid.long()
            if not decoupled:
                proposed_p = torch.where(invalid[:, None, None], 0.5 * (p + proposed_p), proposed_p)
            proposed_z = torch.where(invalid[:, None], 0.5 * (z + proposed_z), proposed_z)
        # The eighth shrink produced a proposal that has not been checked yet.
        value = self.violation(proposed_p, proposed_z)
        invalid = ~torch.isfinite(value) | (value > baseline + 1e-6)
        if not decoupled:
            proposed_p = torch.where(invalid[:, None, None], p, proposed_p)
        proposed_z = torch.where(invalid[:, None], z, proposed_z)
        return proposed_p, proposed_z, count, invalid

    def _guidance_gradients(self, total, p, z):
        phases = getattr(self, "release_phases", None)
        if phases is None:
            return torch.autograd.grad(total.sum(), (p, z))

        gp, gz, phase_gradient = torch.autograd.grad(total.sum(), (p, z, phases))
        goal = self.throw_goal
        with torch.no_grad():
            step = (goal.phase_lr * phase_gradient).clamp(-goal.phase_step_cap, goal.phase_step_cap)
            # Use the same phase tensor in the runtime and its sampler's wrapped guide.
            proposal = (phases - step).clamp(*goal.phase_bounds)
            phases.copy_(torch.where(phase_gradient.isfinite(), proposal, phases))
        return gp, gz

    @torch.enable_grad()
    def refine(self, p, z, settings):
        pp = p.detach().requires_grad_()
        zz = z.detach().requires_grad_()
        total, _, context, _ = self.evaluate(pp, zz)
        duration = context["duration"].detach() if context is not None else None
        del context
        gp, gz = self._guidance_gradients(total, pp, zz)
        finite = torch.isfinite(gp).flatten(1).all(-1) & torch.isfinite(gz).all(-1)
        gp = torch.where(finite[:, None, None], gp, torch.zeros_like(gp))
        gz = torch.where(finite[:, None], gz, torch.zeros_like(gz))
        gp, p_norm, p_clipped = _clip_per_candidate(gp, settings.space_clip)
        gz, z_norm, z_clipped = _clip_per_candidate(gz, settings.timing_clip)
        if settings.record_gradient_statistics:
            self.statistics.append(
                dict(
                    p_gradient_norm=p_norm.detach().cpu().tolist(),
                    z_gradient_norm=z_norm.detach().cpu().tolist(),
                    p_clipped=p_clipped.detach().cpu().tolist(),
                    z_clipped=z_clipped.detach().cpu().tolist(),
                    finite=finite.detach().cpu().tolist(),
                )
            )
        proposed_p = (p - settings.space_lr * gp).clamp(-1, 1)
        proposed_z = z - settings.timing_lr * gz
        new_p, new_z, _, _ = self._duration_backtrack(p, z, proposed_p, proposed_z, duration, decoupled=False)
        return new_p.detach(), new_z.detach()
