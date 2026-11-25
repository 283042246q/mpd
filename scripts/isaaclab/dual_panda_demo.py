"""Run a scripted Panda and plan a second Panda against its known trajectory."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from scripts.isaaclab.dual_panda_timeline import Trajectory, save_trajectory, write_json
from scripts.isaaclab.dual_panda_warehouse import (
    MARGIN,
    REGIONS,
    RegionSampler,
    make_collision,
    rotation,
    warehouse_layout,
    world_points,
)

ROOT = Path(__file__).resolve().parents[2]
MODULE = "scripts.isaaclab.dual_panda_demo"
WEIGHT = ROOT / "data_public/data_trained_models/jointdual_route_b/kin_tau_r_multi/step-00300000.pt"
BUFFER = 0.020
CHECK_DT = 0.005
A_DWELL = 0.05
A_MIN_SEGMENT = 4.5
PROTOCOL = dict(
    duration_min_s=2.0,
    duration_max_s=14.0,
    ee_position_tolerance_m=0.03,
    ee_orientation_tolerance_deg=5.0,
    terminal_hold_s=0.0,
    boundary_tolerance=5e-5,
    validation_dt_s=0.01,
)


def make_engine(args, collision, label):
    import yaml
    from scripts.runtime.jointdual_runtime_engine import DEFAULT_CONFIG
    from scripts.runtime.routeb_sweep_runtime import RouteBSweepRuntimeEngine

    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    config.update(
        scene_id=collision.environment.name,
        candidates=args.candidates,
        collision_margin=MARGIN,
        gradient_backend="active_static_sdf",
        ee_position_tolerance=0.03,
        ee_orientation_tolerance_deg=5.0,
        benchmark_selection=dict(PROTOCOL, margin_m=MARGIN),
    )
    path = args.output / f"runtime_{label}.yaml"
    path.write_text(yaml.safe_dump(config))
    engine = RouteBSweepRuntimeEngine(
        space_update_norm=0.06,
        ablation_identity={"demo_arm": label},
        joint_checkpoint=args.checkpoint,
        config_path=path,
        runtime_output_root=args.output,
        device_text=args.device,
        allow_static_scene_transfer=True,
        collision_backend=collision,
    )
    if engine.payload["variant"] != "jd_kin" or engine.payload["representation"] != "tau_r":
        raise ValueError("demo requires a KIN tau_r checkpoint")
    return engine


def request(collision, name, start, goal, seed):
    from scipy.spatial.transform import Rotation
    from scripts.runtime.infer_once import EXPECTED_JOINT_NAMES

    pose = [*goal[:3, 3].tolist(), *Rotation.from_matrix(goal[:3, :3]).as_quat().tolist()]
    return dict(
        schema_version=1,
        request_id=name,
        scene_id=collision.environment.name,
        joint_names=list(EXPECTED_JOINT_NAMES),
        q_pos_start=list(start),
        goal_type="cartesian",
        ee_pose_goal=pose,
        ik_candidates=0,
        seed=seed,
    )


def candidate(artifacts, index):
    arrays = artifacts.trajectory_arrays
    return SimpleNamespace(
        trajectory_arrays={
            key: value[index : index + 1]
            for key, value in arrays.items()
            if key in ("topk_positions", "topk_velocities", "topk_accelerations", "topk_time_from_start")
        }
    )


def trajectory_states(item):
    arrays = item.trajectory_arrays
    return tuple(
        arrays[key][0].copy()
        for key in ("topk_time_from_start", "topk_positions", "topk_velocities", "topk_accelerations")
    )


def check_times(end, *knots):
    import numpy as np

    return np.unique(np.concatenate([np.linspace(0.0, end, int(np.ceil(end / CHECK_DT)) + 1), *knots]))


def empty_world(collision):
    import numpy as np
    from mpd.inference.prescribed_world import PrescribedDynamicWorld

    world = PrescribedDynamicWorld(1, trajectory_duration_s=14.0, tensor_args=collision.tensor_args)
    world.load_forecast([0.0, 14.0], np.empty((2, 0, 3)), np.empty(0, int), np.empty((0, 3)))
    return world


def box_gap(points, radii, layout, arm):
    local = (points - points.new_tensor(layout[f"origin_{arm}"])) @ points.new_tensor(rotation(layout, arm))
    base = layout["base_keepout"]
    delta = (local - points.new_tensor(base["position"])).abs() - points.new_tensor(base["size"]) / 2.0
    return delta.clamp_min(0).norm(dim=-1) + delta.amax(-1).clamp_max(0) - radii


def audit_pair(collision, a, b, parked_b, start_s, layout):
    """Check the playback interpolants directly, including both terminal holds."""
    import numpy as np
    import torch

    end = max(a.duration, start_s + b.duration if b is not None else start_s)
    times = check_times(end, a.times, [start_s] if b is None else start_s + b.times)
    radii = collision.robot.link_collision_spheres_radii.flatten()
    # Bernstein derivative bounds and a conservative 2 m moment arm bound
    # the rate of change of each distance. Refine only uncertain intervals.
    va = 2.0 * a.max_joint_speed_bound().sum()
    vb = 0.0 if b is None else 2.0 * b.max_joint_speed_bound().sum()
    speed = np.array([va + vb, va, vb])

    @torch.no_grad()
    def clearances(sample_times):
        chunks = []
        for part in np.array_split(sample_times, max(1, int(np.ceil(len(sample_times) / 256)))):
            ca = world_points(collision.centers(a(part)), layout, "a")
            qb = np.broadcast_to(parked_b, (len(part), 7)).copy() if b is None else b(part - start_s)
            cb = world_points(collision.centers(qb), layout, "b")
            cross = (ca[:, :, None] - cb[:, None, :]).norm(dim=-1) - radii[:, None] - radii
            chunks.append(
                torch.stack(
                    (
                        cross.amin((1, 2)),
                        box_gap(ca, radii, layout, "b").amin(1),
                        box_gap(cb, radii, layout, "a").amin(1),
                    ),
                    dim=1,
                )
            )
        return torch.cat(chunks).cpu().numpy()

    values = clearances(times)
    gaps = values.min(axis=0)
    count = len(times)
    start, end = times[:-1], times[1:]
    left, right = values[:-1], values[1:]
    certified = np.full(3, np.inf)
    for level in range(4):
        lower_bound = np.minimum(left, right) - (end - start)[:, None] * speed / 2
        needs_samples = (lower_bound <= MARGIN).any(axis=1)
        if (gaps <= MARGIN).any() or not needs_samples.any() or level == 3:
            certified = np.minimum(certified, lower_bound.min(axis=0))
            break
        if (~needs_samples).any():
            certified = np.minimum(certified, lower_bound[~needs_samples].min(axis=0))
        start, end = start[needs_samples], end[needs_samples]
        left, right = left[needs_samples], right[needs_samples]
        middle = (start + end) / 2
        mid_values = clearances(middle)
        gaps = np.minimum(gaps, mid_values.min(axis=0))
        count += len(middle)
        start, end = np.r_[start, middle], np.r_[middle, end]
        left, right = np.r_[left, mid_values], np.r_[mid_values, right]
    return dict(
        valid=bool(np.all(certified > MARGIN)),
        points=count,
        minimum_arm_arm_m=float(gaps[0]),
        minimum_a_to_b_base_m=float(gaps[1]),
        minimum_b_to_a_base_m=float(gaps[2]),
        between_samples_guard_m=(gaps - certified).tolist(),
        certified_clearance_lower_bound_m=certified.tolist(),
    )


def prepare(args):
    import numpy as np
    import yaml

    np.random.seed(args.seed)
    layout = warehouse_layout()
    regions = yaml.safe_load(REGIONS.read_text())
    samplers = {}
    try:
        for arm in ("a", "b"):
            samplers[arm] = RegionSampler(layout, arm, regions)
        prepare_segments(args, layout, samplers["a"], samplers["b"])
    finally:
        for sampler in samplers.values():
            sampler.close()


def prepare_segments(args, layout, sampler_a, sampler_b):
    import numpy as np
    import torch
    from scripts.benchmarks.oracle_single_plan import validate_artifact
    from scripts.runtime.infer_once import NoValidTrajectoryError

    collision = make_collision(args.device, layout, "a")
    engine = make_engine(args, collision, "a")
    empty = empty_world(collision)
    attempts = []
    for attempt in range(24):
        print(f"Sampling Warehouse dual-arm task {attempt + 1}/24", flush=True)
        reports = []
        record = dict(attempt=attempt, segment_reports=reports)
        attempts.append(record)
        try:
            parked_b, b_start_pose = sampler_b.pose(sampler_b.start)
            b_target, b_goal = sampler_b.pose(sampler_b.goal, parked_b)
            start, a_start_pose = sampler_a.pose(sampler_a.start)
        except RuntimeError as error:
            record["error"] = str(error)
            continue
        b_request = request(sampler_b.collision, "panda-b", parked_b, b_goal, args.seed + 100 + attempt)
        segments = []
        for i, region in enumerate((sampler_a.start, sampler_a.goal, sampler_a.start)):
            try:
                _, target = sampler_a.pose(region, start)
            except RuntimeError as error:
                reports.append(dict(valid=False, reason=str(error)))
                break
            req = request(collision, f"panda-a-{attempt}-{i}", start, target, args.seed + 10 * attempt + i)
            try:
                artifacts = engine.plan(req, oracle_world=empty)
            except NoValidTrajectoryError:
                reports.append({"valid": False, "reason": "no_internal_solution"})
                break
            selected = None
            for rank in range(len(artifacts.trajectory_arrays["topk_positions"])):
                item = candidate(artifacts, rank)
                report = validate_artifact(item, collision, empty, req, PROTOCOL)
                if report["valid"]:
                    selected = trajectory_states(item)
                    report["minimum_dynamic_clearance_m"] = None
                    reports.append(dict(report, rank=rank, target_pose_local=req["ee_pose_goal"]))
                    break
            if selected is None:
                reports.append({"valid": False, "reason": "no_public_solution"})
                break
            ts, q, dq, ddq = selected
            scale_time = max(1.0, A_MIN_SEGMENT / ts[-1])
            dq, ddq = dq / scale_time, ddq / scale_time**2
            dq[[0, -1]] = ddq[[0, -1]] = 0.0
            q[0] = start
            start = q[-1].tolist()
            segments.append((ts * scale_time, q, dq, ddq))
        record = dict(attempt=attempt, segment_reports=reports)
        attempts.append(record)
        if len(segments) != 3:
            print(f"  A rejected: {reports[-1]['reason']}", flush=True)
            continue
        offset, joins, merged = 0.0, [], [[] for _ in range(4)]
        for i, (ts, q, dq, ddq) in enumerate(segments):
            joins.append(
                dict(
                    start_s=offset,
                    end_s=offset + float(ts[-1]),
                    start_q=q[0].tolist(),
                    end_q=q[-1].tolist(),
                    ee_position_error_m=reports[i]["ee_position_error_m"],
                )
            )
            for dest, src in zip(merged, (ts + offset, q, dq, ddq)):
                dest.append(src)
            offset += float(ts[-1]) + A_DWELL
        path = args.output / "arm_a.npz"
        save_trajectory(path, *(np.concatenate(chunks) for chunks in merged))
        a = Trajectory(path)
        safety = audit_pair(collision, a, None, parked_b, args.delay, layout)
        record.update(parked_b_audit=safety)
        if not safety["valid"]:
            print(f"  A / parked B clearance check rejected: {safety}", flush=True)
        if safety["valid"]:
            with torch.no_grad():
                a_q = collision.robot.get_EE_pose(
                    torch.as_tensor(a(np.linspace(0, a.duration, 300)), **collision.tensor_args)
                )[:, :3, 3]
                nominal_b = np.linspace(parked_b, b_target, 150)
                b_q = collision.robot.get_EE_pose(torch.as_tensor(nominal_b, **collision.tensor_args))[:, :3, 3]
                overlap = float(torch.cdist(world_points(a_q, layout, "a"), world_points(b_q, layout, "b")).min())
            record["nominal_ee_path_distance_m"] = overlap
            print(f"  Closest A/B reference EE points: {overlap:.3f} m", flush=True)
            if overlap <= 0.15:
                # Recheck the exact stitched interpolant after stretching and
                # snapping the rest-to-rest endpoints.
                a_q = a(check_times(a.duration, a.times))
                if not collision.static_collision(a_q).any():
                    write_json(
                        args.output / "demo.json",
                        dict(
                            **layout,
                            sampling=dict(
                                region_yaml=str(REGIONS.relative_to(ROOT)),
                                a_regions=dict(start=sampler_a.start, goal=sampler_a.goal),
                                b_regions=dict(start=sampler_b.start, goal=sampler_b.goal),
                                a_start_pose_local=a_start_pose.tolist(),
                                b_start_pose_local=b_start_pose.tolist(),
                                seed=args.seed,
                            ),
                            delay_s=args.delay,
                            a_duration_s=a.duration,
                            a_segment_dwell_s=A_DWELL,
                            a_segments=joins,
                            b_request=b_request,
                            preparation_attempts=attempts,
                        ),
                    )
                    return
    write_json(args.output / "prepare_failure.json", attempts)
    raise RuntimeError("no three-segment A task passed the base, parked arm and workspace checks")


def worker(args):
    from scripts.runtime.dual_panda_forecast import DualPandaForecast
    from scripts.benchmarks.oracle_single_plan import validate_artifact

    output = args.output
    manifest = json.loads((output / "demo.json").read_text())
    a = Trajectory(output / "arm_a.npz")
    delay = manifest["delay_s"]
    import numpy as np

    collision = make_collision(args.device, manifest, "b", include_other_base=True)
    engine = make_engine(args, collision, "b")
    req = manifest["b_request"]
    world_to_b = rotation(manifest, "b").T
    a_to_b = world_to_b @ rotation(manifest, "a")
    relative_a = world_to_b @ (np.asarray(manifest["origin_a"]) - manifest["origin_b"])
    forecast = DualPandaForecast(collision, a, relative_a, delay, 14.0, BUFFER + MARGIN, rotation=a_to_b)
    verification = DualPandaForecast(
        collision, a, relative_a, delay, 14.0, BUFFER + MARGIN, exact_fk=True, rotation=a_to_b
    )
    write_json(output / "worker_ready.json", {"pid": os.getpid()})
    try:
        while not args.start_now and not (output / "start.json").exists():
            time.sleep(0.01)
        started = time.monotonic()
        artifacts = engine.plan(req, oracle_world=forecast)
        planned = time.monotonic()
        reports = []
        scratch = output / "b_candidate.npz"
        for rank in range(len(artifacts.trajectory_arrays["topk_positions"])):
            item = candidate(artifacts, rank)
            public = validate_artifact(item, collision, verification, req, PROTOCOL)
            record = dict(rank=rank, public=public)
            reports.append(record)
            if not public["valid"]:
                continue
            save_trajectory(scratch, *trajectory_states(item))
            b = Trajectory(scratch)
            record["joint_replay_audit"] = audit_pair(collision, a, b, req["q_pos_start"], delay, manifest)
            if record["joint_replay_audit"]["valid"]:
                scratch.replace(output / "arm_b.npz")
                write_json(
                    output / "b_result.json",
                    dict(
                        valid=True,
                        planned_s=planned - started,
                        ready_s=time.monotonic() - started,
                        planned_at_monotonic=planned,
                        ready_at_monotonic=time.monotonic(),
                        rank=rank,
                        reports=reports,
                        start_s=delay,
                        timing=artifacts.result_payload["timing"],
                    ),
                )
                return
        write_json(output / "b_result.json", {"valid": False, "reports": reports})
        raise RuntimeError("no B candidate passed exact joint replay validation")
    except Exception as error:
        if not (output / "b_result.json").exists():
            write_json(output / "b_result.json", {"valid": False, "error": str(error)})
        raise


def run_isaac(args, status_path, *, saved=False):
    from scripts.isaaclab.subprocess_utils import _clean_isaaclab_subprocess_env, _terminate_process

    command = [
        str(args.isaac_python),
        str(ROOT / "scripts/isaaclab/replay_dual_panda_demo.py"),
        "--output",
        str(args.output),
        "--device",
        args.sim_device,
        "--status-path",
        str(status_path),
    ]
    if args.headless:
        command.append("--headless")
    if args.robot_usd:
        command += ["--robot-usd", args.robot_usd]
    if saved:
        command.append("--replay")
        if args.video:
            command += [
                "--video",
                str(args.video.resolve()),
                "--fps",
                str(args.fps),
                "--width",
                str(args.width),
                "--height",
                str(args.height),
            ]
    simulator = subprocess.Popen(command, cwd=ROOT, env=_clean_isaaclab_subprocess_env(), start_new_session=True)
    try:
        startup_deadline = time.monotonic() + 120
        while not status_path.exists():
            if simulator.poll() is not None:
                raise RuntimeError("IsaacLab exited before reporting a result")
            if not saved and time.monotonic() >= startup_deadline and not (args.output / "start.json").exists():
                raise TimeoutError("IsaacLab did not start the demo within 120 seconds")
            time.sleep(0.05)
        result = json.loads(status_path.read_text())
        if result["status"] not in {"complete", "closed"}:
            raise RuntimeError(result.get("traceback") or f"IsaacLab reported {result['status']}. See {status_path}")
        if saved:
            print(json.dumps(result, ensure_ascii=False), flush=True)
        try:
            simulator.wait(timeout=8)
        except subprocess.TimeoutExpired:
            print("Simulation output saved. Closing the IsaacLab process.", flush=True)
    finally:
        if simulator.poll() is None:
            _terminate_process(simulator, terminate_timeout_s=2, kill_timeout_s=2)


def run(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("choose an empty demo output directory")
    common = [
        "--output",
        str(args.output),
        "--device",
        args.device,
        "--checkpoint",
        str(args.checkpoint),
        "--candidates",
        str(args.candidates),
        "--delay",
        str(args.delay),
        "--seed",
        str(args.seed),
    ]
    command = [sys.executable, "-m", MODULE]
    subprocess.run([*command, "prepare", *common], cwd=ROOT, check=True)
    with (args.output / "planner_b.log").open("w") as log:
        planner = subprocess.Popen([*command, "worker", *common], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            ready = args.output / "worker_ready.json"
            while not ready.exists():
                if planner.poll() is not None:
                    raise RuntimeError("B planner failed to warm up. See planner_b.log")
                if time.monotonic() >= deadline:
                    raise TimeoutError("B planner warmup exceeded 120 seconds")
                time.sleep(0.05)
            run_isaac(args, args.output / "simulation.json")
        finally:
            if planner.poll() is None:
                planner.terminate()
                try:
                    planner.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    planner.kill()
                    planner.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "prepare", "worker", "replay"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=WEIGHT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument(
        "--delay", type=float, default=6.0, help="B execution start and forecast origin in simulation seconds"
    )
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--isaac-python", type=Path, default=Path.home() / "anaconda3/envs/env_isaaclab/bin/python")
    parser.add_argument("--sim-device", default="cpu")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--robot-usd")
    parser.add_argument("--video", type=Path, help="write an MP4 when replaying a saved demo")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--start-now", action="store_true", help="offline B planner check")
    args = parser.parse_args()
    if args.video and args.command != "replay":
        parser.error("--video is available with replay")
    if args.candidates < 1 or not 0 < args.delay < 14:
        parser.error("positive candidates and an execution delay in (0, 14) required")
    args.output, args.checkpoint = args.output.resolve(), args.checkpoint.resolve()
    if args.command == "prepare":
        if args.output.exists() and any(args.output.iterdir()):
            raise FileExistsError("choose an empty preparation directory")
        args.output.mkdir(parents=True, exist_ok=True)
        prepare(args)
    elif args.command == "worker":
        if (args.output / "b_result.json").exists() or (args.output / "worker_ready.json").exists():
            raise FileExistsError("B worker requires a fresh preparation directory")
        worker(args)
    elif args.command == "replay":
        from tempfile import TemporaryDirectory

        for name in ("demo.json", "arm_a.npz", "arm_b.npz", "b_result.json"):
            if not (args.output / name).is_file():
                parser.error(f"saved replay is missing {name}")
        with TemporaryDirectory(prefix="dual-panda-replay-") as tmp:
            run_isaac(args, Path(tmp) / "status.json", saved=True)
    else:
        run(args)


if __name__ == "__main__":
    # h5py loads its HDF5 library before the OMPL runtime imports another one.
    import h5py  # noqa: F401

    main()
