"""Paired phase-initialization benchmark on 20 fixed Warehouse throw targets."""

import argparse
import fcntl
from itertools import product
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from mpd.inference.jointdual_throw import PHASE_DISTRIBUTIONS, ThrowGoal
from scripts.benchmarks.jointdual_throw_phase_distributions import summarize
from scripts.benchmarks.jointdual_throw_physics import Perturbation, RADIUS_M, WAREHOUSE_FLOOR_Z_M, simulate
from scripts.benchmarks.jointdual_warehouse_throw_groups import (
    CHECKPOINT,
    OFFSET,
    SCENE,
    WAREHOUSE,
    WarehouseGeometry,
    ik_survey,
    orientations,
    read_json,
)
from scripts.runtime.infer_jointdual_throw import build_throw_engine, load_throw_world, run_throw
from scripts.runtime.infer_once import EXPECTED_JOINT_NAMES, _atomic_write_json, _sha256_file


BASE = Path("benchmark_results/jointdual_warehouse_throw_groups_20261124")
BASKETS_GROUND = Path("benchmark_results/jointdual_warehouse_baskets_ground_20261124")
PHYSICS_TOP_K = 8
NEW_TARGETS = (
    ("small_shelf_front", "small_shelf", (0.66, -0.30, 0.43), (0.67, -0.59), (0.05, 0.05)),
    ("small_shelf_front_mid", "small_shelf", (0.56, -0.35, 0.47), (0.52, -0.59), (0.05, 0.05)),
    ("small_shelf_back_mid", "small_shelf", (0.43, -0.35, 0.45), (0.37, -0.59), (0.05, 0.05)),
    ("small_shelf_back", "small_shelf", (0.30, -0.34, 0.43), (0.22, -0.59), (0.05, 0.05)),
    ("ground_further_south", "ground", (0.77, -0.118, 0.34), (1.42, -0.15), (0.085, 0.08)),
    ("ground_further_north", "ground", (0.77, 0.11, 0.35), (1.56, 0.15), (0.10, 0.09)),
)


def create_design(scene_path, base_design, basket_design):
    import pybullet as pb
    import pybullet_data
    import torch

    from scripts.benchmarks.oracle_single_plan import scene_collision

    initial = read_json(base_design)
    latest = read_json(basket_design)
    if initial["starts"] != latest["starts"]:
        raise ValueError("the two source designs must use identical frozen starts")

    groups = {
        name: dict(spec, kind="surface", family="shelf" if name.startswith("shelf_") else "table")
        for name, spec in initial["groups"].items()
    }
    groups.update((name, dict(spec, family=spec["kind"], support="ground")) for name, spec in latest["groups"].items())
    torch.set_num_threads(1)
    geometry = WarehouseGeometry(read_json(scene_path))
    collision = scene_collision(SCENE, "cpu", 0.0)
    rng = np.random.default_rng(2026112404)
    rotations = orientations(False) + orientations(True)
    client = pb.connect(pb.DIRECT)
    try:
        pb.setAdditionalSearchPath(pybullet_data.getDataPath())
        arm = pb.loadURDF("franka_panda/panda.urdf", useFixedBase=True)
        for name, family, stop, xy, half_extents in NEW_TARGETS:
            support = "small_shelf_0_0" if family == "small_shelf" else "ground"
            height = geometry.support(support, xy, half_extents) if family == "small_shelf" else WAREHOUSE_FLOOR_Z_M
            _, poses, clearance, valid, directions = ik_survey(pb, arm, collision, stop, rotations, rng, seeds=10)
            if not valid.any():
                raise ValueError(f"no collision-free parking IK for {name}")
            index = np.argmax(np.where(valid, clearance, -np.inf))
            groups[name] = dict(
                kind="surface" if family == "small_shelf" else "ground",
                family=family,
                support=support,
                orientation_xyzw=poses[index, 3:].tolist(),
                parking_ik_orientations=directions,
                parking_clearance_mm=1000.0 * float(clearance[index]),
                goal=dict(
                    mode="throwing",
                    stop_center_xyz=list(stop),
                    stop_radius_m=0.03,
                    stop_margin_m=0.01,
                    ground_z_m=round(height, 6),
                    landing_position_xy=list(xy),
                    landing_half_extents_xy=list(half_extents),
                    offset_ee=OFFSET.tolist(),
                ),
            )
    finally:
        pb.disconnect(client)

    if len(groups) != 20 or len(initial["starts"]) != 4:
        raise ValueError("expected 20 distinct target pairs and four starts")
    for spec in groups.values():
        ThrowGoal.from_request(spec["goal"])
        ThrowGoal.from_request(planner_goal(spec, "uniform"))
    return dict(starts=initial["starts"], groups=groups)


def planner_goal(spec, distribution):
    goal = dict(spec["goal"], phase_distribution=distribution)
    if spec["kind"] == "basket":
        # The centroid needs a sphere radius of clearance at each edge.
        goal["landing_half_extents_xy"] = [
            round(half_width - RADIUS_M, 8) for half_width in goal["landing_half_extents_xy"]
        ]
    return goal


def physical_evaluation(path, result, spec, scene, world):
    trials = []
    if result["status"] == "success":
        with np.load(path / "trajectory.npz", allow_pickle=False) as arrays:
            for rank, metrics in enumerate(result["throw"]["top_k"][:PHYSICS_TOP_K]):
                time = arrays["topk_time_from_start"][rank]
                replay = CubicHermiteSpline(time, arrays["topk_positions"][rank], arrays["topk_velocities"][rank])
                target = dict(metrics["target"], landing_half_extents_xy=spec["goal"]["landing_half_extents_xy"])
                physical, _ = simulate(
                    (dict(metrics, target=target), replay, time[-1], scene, world),
                    Perturbation(),
                    basket=spec["kind"] == "basket",
                    floor_z_m=WAREHOUSE_FLOOR_Z_M,
                )
                contact = physical["first_environment_contact"]
                accepted = physical["success"] and contact["surface"] == spec["support"]
                trials.append(dict(rank=rank, candidate=metrics["candidate"], accepted=accepted, **physical))
    first = next((trial for trial in trials if trial["accepted"]), None)
    return dict(
        passed=first is not None,
        screened=len(trials),
        hits=sum(trial["accepted"] for trial in trials),
        first_success_rank=first["rank"] if first else None,
        error_mm=first["landing_error_mm"] if first else None,
        trials=trials,
    )


def write_report(out, design, matrix, rows, candidates):
    families = sorted({design["groups"][group]["family"] for group, _ in matrix})
    lines = [
        "# Warehouse 固定点位 · JD 初始相位分布",
        "",
        f"{len(matrix)} 个点位与起点配对，每个配对五种分布，每组 {candidates} 条候选。"
        "每个起点在五组使用相同 seed 和扩散噪声。场景为静态 Warehouse，地面 z=-0.80 m。",
        "",
        "L0 按规划验收，悬空篮口预扣球半径。L1 用同一标准刚体与夹爪参数筛选规划排序前八条，"
        "按实际穿篮口或首次接触指定承载面验收。误差取排名最靠前且通过 L1 的候选。",
        "",
        "| 分布 | 完成 | L0 成功 | L1 成功 | L0 联合达标候选 | L1 达标/筛查候选 | L0 误差中位数 mm | L1 误差中位数 mm | 平均绝对相位变化 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in PHASE_DISTRIBUTIONS:
        matching = [row for key, row in rows.items() if key[2] == variant]
        l0_errors = [row["l0"]["landing_error_mm"] for row in matching if row["l0"]["success"]]
        errors = [row["l1"]["error_mm"] for row in matching if row["l1"]["passed"]]
        l0_error = f"{median(l0_errors):.2f}" if l0_errors else "—"
        error = f"{median(errors):.2f}" if errors else "—"
        motion = f'{mean(row["l0"]["mean_phase_move"] for row in matching):.3f}' if matching else "—"
        lines.append(
            f"| {variant} | {len(matching)}/{len(matrix)} | {sum(row['l0']['success'] for row in matching)} | "
            f"{sum(row['l1']['passed'] for row in matching)} | {sum(row['l0']['hits'] for row in matching)} | "
            f"{sum(row['l1']['hits'] for row in matching)}/{sum(row['l1']['screened'] for row in matching)} | "
            f"{l0_error} | {error} | {motion} |"
        )
    lines += [
        "",
        "| 类型 | 配对数 | uniform L1 | early L1 | late L1 | center L1 | edges L1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for family in families:
        cases = [(g, s) for g, s in matrix if design["groups"][g]["family"] == family]
        ratios = []
        for variant in PHASE_DISTRIBUTIONS:
            matching = [rows[g, s, variant]["l1"] for g, s in cases if (g, s, variant) in rows]
            ratios.append(f"{sum(row['passed'] for row in matching)}/{len(matching)}")
        lines.append(f"| {family} | {len(cases)} | {' | '.join(ratios)} |")
    lines += [
        "",
        "| 分布对 uniform | 已配对 | L0 仅当前成功 | L0 仅 uniform 成功 | L1 仅当前成功 | L1 仅 uniform 成功 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for variant in PHASE_DISTRIBUTIONS[1:]:
        matches = [
            (rows[group, start, variant], rows[group, start, "uniform"])
            for group, start in matrix
            if (group, start, variant) in rows and (group, start, "uniform") in rows
        ]
        discordant = []
        for level, key in (("l0", "success"), ("l1", "passed")):
            discordant.extend(
                (
                    sum(
                        variant_row[level][key] and not uniform_row[level][key] for variant_row, uniform_row in matches
                    ),
                    sum(
                        uniform_row[level][key] and not variant_row[level][key] for variant_row, uniform_row in matches
                    ),
                )
            )
        lines.append(f"| {variant} | {len(matches)} | {' | '.join(map(str, discordant))} |")
    lines += ["", "| 点位 | 起点 | 分布 | L0 达标候选 | L1 达标/筛查 | L1 误差 mm |", "|---|---|---|---:|---:|---:|"]
    for (group, start, variant), row in rows.items():
        l1 = row["l1"]
        error = f"{l1['error_mm']:.2f}" if l1["passed"] else "—"
        lines.append(
            f"| {group} | {start} | {variant} | {row['l0']['hits']} | {l1['hits']}/{l1['screened']} | {error} |"
        )
    temporary = out / "report.md.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(out / "report.md")


def run(args):
    out = args.output_dir
    scene_path = args.warehouse / "static_scene.json"
    world_path = args.base_dir / "world.npz"
    base_design = args.base_dir / "design.json"
    basket_design = args.basket_dir / "design.json"
    sources = dict(
        scene=_sha256_file(scene_path),
        world=_sha256_file(world_path),
        base_design=_sha256_file(base_design),
        latest_design=_sha256_file(basket_design),
    )
    design_path = out / "design.json"
    if design_path.exists():
        design = read_json(design_path)
        if design["sources"] != sources:
            raise ValueError("source inputs changed; use a new output directory")
    else:
        design = create_design(scene_path, base_design, basket_design)
        design["sources"] = sources
        _atomic_write_json(design_path, design)
    starts = {item["id"]: item for item in design["starts"]}
    groups = design["groups"]
    group_ids = args.target or sorted(groups)
    start_ids = args.start or list(starts)
    if set(group_ids) - groups.keys() or set(start_ids) - starts.keys():
        raise ValueError(f"choose targets from {list(groups)} and starts from {list(starts)}")
    matrix = list(product(dict.fromkeys(group_ids), dict.fromkeys(start_ids)))
    manifest = dict(
        schema="warehouse_throw_phase_compare_v1",
        design_sha256=_sha256_file(design_path),
        checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=_sha256_file(args.checkpoint),
        device=args.device,
        candidates=args.candidates,
        physics_top_k=min(PHYSICS_TOP_K, args.candidates),
        cases=[list(item) for item in matrix],
        distributions=list(PHASE_DISTRIBUTIONS),
    )
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("experiment settings changed; use a new output directory")
    _atomic_write_json(manifest_path, manifest)

    rows = {}
    for group, start, variant in ((*case, kind) for case in matrix for kind in PHASE_DISTRIBUTIONS):
        path = out / group / start / variant
        if (path / "comparison.json").exists():
            rows[group, start, variant] = read_json(path / "comparison.json")
    write_report(out, design, matrix, rows, args.candidates)
    total = len(matrix) * len(PHASE_DISTRIBUTIONS)
    if args.prepare_only or len(rows) == total:
        print(
            f"{len(matrix)} target/start pairs × {len(PHASE_DISTRIBUTIONS)} distributions, {len(rows)}/{total} completed"
        )
        return
    scene = read_json(scene_path)
    with np.load(world_path, allow_pickle=False) as arrays:
        world_np = {name: arrays[name] for name in ("times", "positions", "shapes", "sizes")}
    engine = build_throw_engine(
        args.checkpoint, SCENE, args.candidates, args.device, out / "config.yaml", top_k=manifest["physics_top_k"]
    )
    world = load_throw_world(engine, BASE)
    for group, start in matrix:
        spec = groups[group]
        pickup = starts[start]
        for variant in PHASE_DISTRIBUTIONS:
            if (group, start, variant) in rows:
                continue
            path = out / group / start / variant
            result_path = path / "result.json"
            if result_path.exists():
                result = read_json(result_path)
            else:
                goal = planner_goal(spec, variant)
                request = dict(
                    scene_id=SCENE,
                    request_id=f"{group}-{start}-{variant}",
                    schema_version=1,
                    goal_type="cartesian",
                    joint_names=list(EXPECTED_JOINT_NAMES),
                    q_pos_start=pickup["q"],
                    ee_pose_goal=[*goal["stop_center_xyz"], *spec["orientation_xyzw"]],
                    ik_candidates=0,
                    seed=pickup["seed"],
                    throw=goal,
                )
                result = run_throw(engine, request, world, path)
            row = dict(l0=summarize(result), l1=physical_evaluation(path, result, spec, scene, world_np))
            _atomic_write_json(path / "comparison.json", row)
            rows[group, start, variant] = row
            print(f"{group} {start} {variant} L0={row['l0']['success']} L1={row['l1']['passed']}", flush=True)
        write_report(out, design, matrix, rows, args.candidates)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--warehouse", type=Path, default=WAREHOUSE)
    parser.add_argument("--base-dir", type=Path, default=BASE)
    parser.add_argument("--basket-dir", type=Path, default=BASKETS_GROUND)
    parser.add_argument("--checkpoint", default=CHECKPOINT, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--candidates", default=100, type=int)
    parser.add_argument("--target", action="append", help="limit a smoke run to a specified target, repeatable")
    parser.add_argument("--start", action="append", help="limit to a specified start, repeatable")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if args.candidates < 1:
        parser.error("candidates must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another benchmark is using this output directory")
        run(args)


if __name__ == "__main__":
    main()
