"""Compare paired JointDual throwing phase distributions on frozen Warehouse tasks."""

import argparse
import fcntl
import json
from pathlib import Path
from statistics import mean

import numpy as np

from mpd.inference.jointdual_throw import PHASE_DISTRIBUTIONS, ThrowGoal, held_point_state, landing_point
from scripts.runtime.infer_jointdual_throw import build_throw_engine, load_throw_world, run_throw
from scripts.runtime.infer_once import _atomic_write_json, _sha256_file

DEFAULT_CASES = Path("benchmark_results/oracle_routeb_four_env_20261112/warehouse")
DEFAULT_CHECKPOINT = Path("data_public/data_trained_models/jointdual_route_b/kin_tau_r_multi/step-00300000.pt")
CANDIDATES = 100
REFERENCE_PHASE = 0.55
OFFSET_EE = (0.0, 0.0, 0.06)


def read_json(path):
    return json.loads(path.read_text())


def prepare_tasks(cases):
    import torch
    from torch_robotics.robots import RobotPanda

    robot = RobotPanda(tensor_args=dict(device=torch.device("cpu"), dtype=torch.float64))
    tasks = {}
    for case in cases:
        request = read_json(case / "request.json")
        with np.load(case / "reference.npz", allow_pickle=False) as reference:
            q, times = reference["q"], reference["time_from_start"]
            release_time = np.interp(REFERENCE_PHASE, reference["phase"], times)
        dq = np.gradient(q, times, axis=0, edge_order=2)
        q_at_release = np.array([np.interp(release_time, times, column) for column in q.T])
        dq_at_release = np.array([np.interp(release_time, times, column) for column in dq.T])
        with torch.no_grad():
            position, velocity = held_point_state(
                robot, torch.tensor(q_at_release[None]), torch.tensor(dq_at_release[None]), OFFSET_EE
            )
        hit = landing_point(position[0].numpy(), velocity[0].numpy(), 0.0)
        if hit is None or not np.isfinite(hit).all():
            raise ValueError(f"{case.name}: reference release has no finite ground landing")
        goal = dict(
            mode="throwing",
            stop_center_xyz=request["ee_pose_goal"][:3],
            stop_radius_m=0.03,
            landing_position_xy=hit[:2].tolist(),
            landing_radius_m=0.03,
            offset_ee=list(OFFSET_EE),
            phase_bounds=[0.25, 0.85],
        )
        ThrowGoal.from_request(goal)
        tasks[case.name] = goal
    return tasks


def summarize(result):
    throw = result["throw"]
    initial, final = throw["initial_release_phases"], throw["final_release_phases"]
    if len(initial) != len(final):
        raise ValueError("initial and final release phases must have the same length")
    best = throw["best"]
    return dict(
        success=result["status"] == "success",
        valid=result["candidates"]["valid"],
        hits=throw["landing_valid_candidates"],
        initial_mean=mean(initial),
        final_mean=mean(final),
        mean_phase_move=mean(abs(a - b) for a, b in zip(initial, final)),
        landing_error_mm=1000 * best["landing_position_error_m"] if best is not None else None,
    )


def write_report(out, rows, case_count):
    report = [
        "# JD 投掷初始相位分布对照",
        "",
        f"计划 {case_count} 个 Warehouse 冻结任务，每任务五种分布，每组 {CANDIDATES} 条候选。"
        "各组共享任务 seed、扩散噪声和用于生成初始相位的均匀随机样本。",
        "",
        "停车球与落地圆盘半径均为 30 mm。落地区中心通过冻结参考轨迹在相位 0.55 的质心状态推算。"
        "所有分布的允许相位范围为 [0.25, 0.85]。",
        "",
        "| 分布 | 完成 | 成功任务 | 路径与停车达标 | 加上落地达标 | 初始相位均值 | 最终相位均值 | 平均相位改变量 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in PHASE_DISTRIBUTIONS:
        results = [row for (_, name), row in rows.items() if name == variant]
        averages = (
            [f"{mean(row[key] for row in results):.3f}" for key in ("initial_mean", "final_mean", "mean_phase_move")]
            if results
            else ["—"] * 3
        )
        report.append(
            f"| {variant} | {len(results)}/{case_count} | {sum(row['success'] for row in results)} | "
            f"{sum(row['valid'] for row in results)} | {sum(row['hits'] for row in results)} | {' | '.join(averages)} |"
        )
    report += [
        "",
        "| 任务 | 分布 | 路径与停车达标 | 落地也达标 | 最佳落点误差 mm |",
        "|---|---|---:|---:|---:|",
    ]
    for (case, variant), row in sorted(
        rows.items(), key=lambda item: (item[0][0], PHASE_DISTRIBUTIONS.index(item[0][1]))
    ):
        error = "—" if row["landing_error_mm"] is None else f"{row['landing_error_mm']:.2f}"
        if not row["success"] and error != "—":
            error += "（失败候选）"
        report.append(f"| {case} | {variant} | {row['valid']} | {row['hits']} | {error} |")
    temporary = out / "report.md.tmp"
    temporary.write_text("\n".join(report) + "\n")
    temporary.replace(out / "report.md")


def run(args, cases):
    out = args.output_dir
    manifest = dict(
        schema="jointdual_throw_phase_distributions_v1",
        checkpoint=str(args.joint_checkpoint.resolve()),
        checkpoint_sha256=_sha256_file(args.joint_checkpoint),
        case_root=str(args.case_root.resolve()),
        distributions=list(PHASE_DISTRIBUTIONS),
        candidates=CANDIDATES,
        device=args.device,
        reference_phase=REFERENCE_PHASE,
        cases={
            case.name: {name: _sha256_file(case / name) for name in ("request.json", "world.npz", "reference.npz")}
            for case in cases
        },
    )
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("output directory belongs to a different experiment")
    tasks_path = out / "tasks.json"
    if manifest_path.exists() and tasks_path.exists():
        tasks = read_json(tasks_path)
    else:
        tasks = prepare_tasks(cases)
        _atomic_write_json(tasks_path, tasks)
        _atomic_write_json(manifest_path, manifest)

    rows = {}
    for case in cases:
        for variant in PHASE_DISTRIBUTIONS:
            result = out / case.name / variant / "result.json"
            if result.exists():
                rows[case.name, variant] = summarize(read_json(result))
    write_report(out, rows, len(cases))
    if args.prepare_only or len(rows) == len(cases) * len(PHASE_DISTRIBUTIONS):
        print(
            f"{len(cases)} tasks × {len(PHASE_DISTRIBUTIONS)} distributions, {len(rows)} completed. {out / 'report.md'}"
        )
        return

    requests = {case.name: read_json(case / "request.json") for case in cases}
    scenes = {request["scene_id"] for request in requests.values()}
    if len(scenes) != 1:
        raise ValueError("all tasks must use the same scene")
    engine = build_throw_engine(args.joint_checkpoint, scenes.pop(), CANDIDATES, args.device, out / "config.yaml")
    for case in cases:
        pending = [variant for variant in PHASE_DISTRIBUTIONS if (case.name, variant) not in rows]
        if not pending:
            continue
        world = load_throw_world(engine, case)
        for variant in pending:
            request = dict(requests[case.name], throw=dict(tasks[case.name], phase_distribution=variant))
            result = run_throw(engine, request, world, out / case.name / variant)
            row = summarize(result)
            rows[case.name, variant] = row
            print(f"{case.name} {variant}: {row['hits']}/{CANDIDATES} hits", flush=True)
        write_report(out, rows, len(cases))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-root", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--joint-checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=60)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    cases = sorted(path for path in args.case_root.glob("warehouse-[0-9][0-9][0-9][0-9]") if path.is_dir())
    if not 0 < args.cases <= len(cases):
        parser.error(f"--cases must be between 1 and {len(cases)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("this output directory is already in use")
        run(args, cases[: args.cases])


if __name__ == "__main__":
    main()
