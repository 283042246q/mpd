"""Opt-in shared 128-point candidate checks and Phase4 weighted ranking."""

from types import SimpleNamespace
import time
import torch
from mpd.inference.inference import _compute_candidate_ranking


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def select_candidates(task, validator, config, contract, q, dq, ddq, times, goal, start):
    q, dq, ddq = [v.to(device=start.device, dtype=torch.float32) for v in (q, dq, ddq)]
    times = times.to(q)
    if times.ndim == 1:
        times = times[None].expand(len(q), -1)
    if q.shape[1] != 128 or times.shape != q.shape[:2]:
        raise ValueError("shared check requires 128 candidate knots")
    # Use the same full-batch FK/collision path as Phase4 for every method.
    validator.config["chunking"] = {"enabled": False}
    sync(q.device)
    began = time.perf_counter()
    finite = torch.stack([torch.isfinite(v).flatten(1).all(-1) for v in (q, dq, ddq, times)]).all(0)
    coverage = (
        (times[:, 0].abs() <= 1e-8)
        & (times.diff(dim=1) > 0).all(-1)
        & (times[:, -1] >= contract["duration_min_s"])
        & (times[:, -1] <= contract["duration_max_s"])
    )
    eligible = finite & coverage
    ids = eligible.nonzero().flatten()
    valid = torch.zeros(len(q), dtype=torch.bool, device=q.device)
    # Invalid times must never enter dynamic-world queries.
    dense = None
    pos = q.new_full((len(q),), float("inf"))
    angle = pos.clone()
    boundary = pos.clone()
    if len(ids):
        dense = validator.validate(
            control_points=None,
            num_points=128,
            q_position=q[ids],
            q_velocity=dq[ids],
            q_acceleration=ddq[ids],
            trajectory_times=times[ids],
            check_environment=True,
            check_self_collision=True,
            check_joint_position=True,
            check_joint_velocity=True,
            check_joint_acceleration=True,
        )
        achieved = task.robot.get_EE_pose(q[ids, -1])
        pos[ids] = torch.linalg.vector_norm(achieved[:, :3, 3] - goal[:3, 3].to(q), dim=-1)
        relative = goal[:3, :3].to(q).T @ achieved[:, :3, :3]
        angle[ids] = torch.acos(((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)) * 180 / torch.pi
        boundary[ids] = torch.stack(
            [
                (q[ids, 0] - start).abs().amax(-1),
                dq[ids, 0].abs().amax(-1),
                ddq[ids, 0].abs().amax(-1),
                dq[ids, -1].abs().amax(-1),
                ddq[ids, -1].abs().amax(-1),
            ]
        ).amax(0)
        valid[ids] = (
            dense.trajectory_valid_mask
            & (dense.minimum_environment_clearance > contract["margin_m"])
            & (dense.minimum_self_clearance > contract["margin_m"])
            & (pos[ids] <= contract["ee_position_tolerance_m"])
            & (angle[ids] <= contract["ee_orientation_tolerance_deg"])
            & (boundary[ids] <= contract["boundary_tolerance"])
        )
    sync(q.device)
    validation_s = time.perf_counter() - began
    selected = valid.nonzero().flatten()
    began = time.perf_counter()
    scores = q.new_empty(0)
    if len(selected):
        scores, _ = _compute_candidate_ranking(
            "weighted_metrics",
            config,
            SimpleNamespace(context_ee_goal_pose=True),
            task,
            None,
            None,
            q[selected],
            dq[selected],
            ddq[selected],
            goal.to(q),
        )
    sync(q.device)
    ranking_s = time.perf_counter() - began
    return dict(
        valid=valid,
        ids=selected,
        scores=scores,
        dense=dense,
        checked_ids=ids,
        q=q,
        dq=dq,
        ddq=ddq,
        times=times,
        position=pos,
        angle=angle,
        boundary=boundary,
        validation_s=validation_s,
        ranking_s=ranking_s,
    )


@torch.no_grad()
def legacy_selection(engine, results):
    contract = engine.args_inference["benchmark_selection"]
    q, dq, ddq = [results[k] for k in ("q_trajs_pos_iter_0", "q_trajs_vel_iter_0", "q_trajs_acc_iter_0")]
    parameters = None
    if hasattr(engine, "space_time_guide"):
        engine._corridor_a_stats = dict(enabled=False)
        guide = engine.space_time_guide
        normalized = engine.planner.dataset.normalize_control_points(results.control_points_iter_0)
        parameters = guide.timing_control_points
        state = (
            guide.state(normalized, parameters, collision_kinematics=False)
            if hasattr(guide, "codec")
            else guide._phase_trajectory(normalized, parameters)
        )
        timing = state.timing
        q, dq, ddq = timing.q, timing.dq, timing.ddq
        times = timing.time_from_start
    else:
        times = results.timesteps
    outcome = select_candidates(
        engine.planning_task,
        engine.planner.dense_validator,
        engine.args_inference,
        contract,
        q,
        dq,
        ddq,
        times,
        results.ee_pose_goal,
        results.q_pos_start,
    )
    engine.last_plan_diagnostics = dict(
        timing=dict(dense_validation_sec=outcome["validation_s"], trajectory_ranking_sec=outcome["ranking_s"]),
        candidates=dict(generated=len(q), valid=len(outcome["ids"])),
    )
    q, dq, ddq, times = [outcome[k] for k in ("q", "dq", "ddq", "times")]
    ids = outcome["ids"]
    dense = outcome["dense"]
    checked = outcome["checked_ids"]
    n, h = q.shape[:2]
    env = torch.zeros(n, h, dtype=torch.bool, device=q.device)
    own = env.clone()
    envclear = q.new_full((n,), -torch.inf)
    ownclear = envclear.clone()
    if dense is not None:
        env[checked] = dense.environment_collision_mask
        own[checked] = dense.self_collision_mask
        envclear[checked] = dense.minimum_environment_clearance
        ownclear[checked] = dense.minimum_self_clearance
    best = int(ids[torch.argmin(outcome["scores"])]) if len(ids) else None
    cp = results.control_points_iter_0
    results.update(
        q_trajs_pos_iter_0=q,
        q_trajs_vel_iter_0=dq,
        q_trajs_acc_iter_0=ddq,
        valid_trajectory_mask=outcome["valid"],
        control_points_valid=cp[ids],
        q_trajs_pos_valid=q[ids],
        q_trajs_vel_valid=dq[ids],
        q_trajs_acc_valid=ddq[ids],
        valid_trajectory_selection_scores=outcome["scores"],
        control_points_best=None if best is None else cp[best],
        q_trajs_pos_best=None if best is None else q[best],
        q_trajs_vel_best=None if best is None else dq[best],
        q_trajs_acc_best=None if best is None else ddq[best],
        timesteps=None if best is None else times[best],
        candidate_timesteps=times,
        valid_candidate_timesteps=times[ids],
        candidate_durations=times[:, -1],
        collision_waypoint_mask=env | own,
        collision_trajectory_mask=(env | own).any(-1),
        dense_validation_enabled=True,
        dense_validation_points=128,
        dense_validation_complete=True,
        dense_validation_candidates_checked=n,
        dense_validation_time=outcome["validation_s"],
        trajectory_ranking_time=outcome["ranking_s"],
        dense_environment_collision_mask=env,
        dense_self_collision_mask=own,
        dense_minimum_environment_clearance=envclear,
        dense_minimum_self_clearance=ownclear,
        best_trajectory_selection_details=dict(
            method="shared_phase4_weighted_metrics_128",
            selected_candidate_index=best,
            selected_valid_index=None if best is None else int(torch.argmin(outcome["scores"])),
        ),
    )
    results.update(
        first_collision_steps=torch.where(
            (env | own).any(-1), (env | own).long().argmax(-1), torch.full((n,), -1, device=q.device, dtype=torch.long)
        ),
        joint_position_violation_mask=(
            (q < engine.planning_task.robot.q_pos_min) | (q > engine.planning_task.robot.q_pos_max)
        )
        .any(-1)
        .any(-1),
        joint_velocity_violation_mask=(dq.abs() > engine.planning_task.robot.dq_max).any(-1).any(-1),
        joint_acceleration_violation_mask=(ddq.abs() > engine.planning_task.robot.ddq_max).any(-1).any(-1),
        dense_validation_checked_mask=torch.ones(n, dtype=torch.bool, device=q.device),
        dense_validation_batches_evaluated=1,
        dense_validation_bucket_capacities=[n],
        dense_validation_padding_slots=0,
        dense_validation_ranked_early_exit=False,
        dense_first_invalid_index=torch.full((n,), -1, dtype=torch.long, device=q.device),
        gradient_pruning_statistics=[],
    )
    if parameters is not None:
        results.update(timing_control_points=parameters, valid_timing_control_points=parameters[ids])
    return results
