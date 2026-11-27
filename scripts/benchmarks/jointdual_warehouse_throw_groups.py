"""Evaluate eight fixed parking and landing pairs on independent Warehouse pickup starts."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from mpd.inference.jointdual_throw import GRAVITY_M_S2, ThrowGoal, landing_point
from scripts.runtime.infer_jointdual_throw import build_throw_engine, load_throw_world, run_throw
from scripts.runtime.infer_once import EXPECTED_JOINT_NAMES, _atomic_write_json, _atomic_write_npz

WAREHOUSE = Path("benchmark_results/oracle_routeb_four_env_20261112/warehouse")
CHECKPOINT = Path("data_public/data_trained_models/jointdual_route_b/kin_tau_r_multi/step-00300000.pt")
SCENE = "EnvWarehouseExtraObjectsV00"
PAYLOAD_RADIUS = 0.018
HALF_EXTENTS = np.array([0.04, 0.03])
OFFSET = np.array([0.0, 0.0, 0.06])
# Parking center, box XY, and supporting surface. Centers depend on scene geometry only.
GROUPS = (
    ("front_center", "易", (0.38, -0.19, 0.28), (0.36, -0.14), "table_0_0"),
    ("front_right", "易", (0.62, -0.11, 0.28), (0.65, -0.15), "table_0_0"),
    ("divider_left", "中", (0.35, 0.10, 0.32), (0.35, 0.16), "table_0_0"),
    ("divider_right", "中", (0.67, 0.10, 0.34), (0.65, 0.17), "table_0_0"),
    ("far_front", "中", (0.73, -0.17, 0.29), (0.80, -0.16), "table_0_0"),
    ("divider_gap", "难", (0.58, 0.16, 0.40), (0.59, 0.17), "table_0_0"),
    ("shelf_lower", "难", (0.36, 0.37, 0.40), (0.36, 0.49), "shelf_0_6"),
    ("shelf_upper", "难", (0.51, 0.37, 0.65), (0.53, 0.49), "shelf_0_7"),
)


def read_json(path):
    return json.loads(path.read_text())


class WarehouseGeometry:
    """Warehouse OBB distances and support heights from the exported scene."""

    def __init__(self, scene):
        self.objects = {
            row["name"]: (
                np.asarray(row["position"]),
                np.asarray(row["size"]) / 2,
                Rotation.from_quat([*row["orientation"][1:], row["orientation"][0]]),
            )
            for row in scene["obstacles"]
            if row["type"] == "box"
        }
        if len(self.objects) != len(scene["obstacles"]):
            raise ValueError("expected Warehouse geometry to contain boxes only")

    def support(self, name, xy, half_extents=HALF_EXTENTS):
        center, half, rotation = self.objects[name]
        if not np.allclose(rotation.apply([0, 0, 1]), [0, 0, 1]):
            raise ValueError(f"{name} is not horizontal")
        corners = np.asarray(xy) + np.array(list(itertools.product([-1, 1], repeat=2))) * half_extents
        local = rotation.inv().apply(np.c_[corners - center[:2], np.zeros(len(corners))])
        if np.any(np.abs(local[:, :2]) > half[:2]):
            raise ValueError(f"{name} does not support the whole landing box")
        return float(center[2] + half[2])

    def clearance(self, points, support):
        distances = []
        for name, (center, half, rotation) in self.objects.items():
            if name == support:
                continue
            offset = np.abs(rotation.inv().apply(points - center)) - half
            distances.append(np.linalg.norm(np.maximum(offset, 0), axis=-1) + np.minimum(offset.max(axis=-1), 0))
        return np.min(distances, axis=0) - PAYLOAD_RADIUS


def orientations(shelf):
    tilt = -np.pi / 2 if shelf else np.pi
    return [
        (Rotation.from_euler("x", tilt) * Rotation.from_euler("z", yaw)).as_quat()
        for yaw in np.linspace(0, 2 * np.pi, 8, endpoint=False)
    ]


def ik_survey(pb, arm, collision, position, rotations, rng, seeds=8):
    robot = collision.robot
    lower = robot.q_pos_min.numpy()
    upper = robot.q_pos_max.numpy()
    q_candidates = []
    for quaternion in rotations:
        for q_seed in rng.uniform(lower, upper, size=(seeds, 7)):
            for joint, value in enumerate(q_seed):
                pb.resetJointState(arm, joint, value)
            q = pb.calculateInverseKinematics(
                arm,
                8,
                position,
                quaternion,
                lowerLimits=[*lower, 0.0, 0.0],
                upperLimits=[*upper, 0.04, 0.04],
                jointRanges=[*(upper - lower), 0.04, 0.04],
                restPoses=[*q_seed, 0.03, 0.03],
                maxNumIterations=130,
                residualThreshold=0.0004,
            )
            q_candidates.append(q[:7])
    q = torch.as_tensor(q_candidates, dtype=torch.float32)
    with torch.no_grad():
        pose = robot.get_EE_pose(q, flatten_pos_quat=True, quat_xyzw=True).numpy()
        clearances = collision.clearances(q)[:, :2].amin(dim=1).numpy()
    wanted = np.repeat(np.asarray(rotations), seeds, axis=0)
    pe = np.linalg.norm(pose[:, :3] - position, axis=1)
    dot = np.abs(np.sum(wanted * pose[:, 3:], axis=1))
    ae = 2 * np.arccos(np.clip(dot, 0, 1))
    valid = (pe <= 0.008) & (ae <= np.deg2rad(8)) & (clearances >= 0.005)
    return q.numpy(), pose, clearances, valid, int(valid.reshape(len(rotations), seeds).any(axis=1).sum())


def sample_pickups(pb, arm, collision, rng, per_surface):
    starts = []
    for surface, low, high, shelf in (
        ("table", (0.23, -0.23, 0.12), (0.72, -0.04, 0.20), False),
        ("shelf", (0.26, 0.465, 0.318), (0.55, 0.535, 0.385), True),
    ):
        rotations = orientations(shelf)
        accepted = 0
        for _ in range(120):
            pickup = rng.uniform(low, high)
            rotation = rotations[int(rng.integers(len(rotations)))]
            hand = pickup - Rotation.from_quat(rotation).apply(OFFSET)
            q, pose, clearance, valid, _ = ik_survey(pb, arm, collision, hand, [rotation], rng)
            ids = np.flatnonzero(valid)
            if not ids.size:
                continue
            index = int(ids[np.argmax(clearance[ids])])
            hand_pose = pose[index]
            payload = hand_pose[:3] + Rotation.from_quat(hand_pose[3:]).apply(OFFSET)
            starts.append(
                dict(
                    id=f"{surface}-{accepted + 1:02d}",
                    source=surface,
                    q=q[index].tolist(),
                    pickup_xyz=payload.tolist(),
                    clearance_mm=round(1000 * float(clearance[index]), 2),
                    seed=int(rng.integers(0, 2**31)),
                )
            )
            accepted += 1
            if accepted == per_surface:
                break
        if accepted != per_surface:
            raise ValueError(f"only {accepted} independent pickups found for {surface}")
    return starts


def prepare(scene_path, per_surface):
    import pybullet as pb
    import pybullet_data

    from scripts.benchmarks.oracle_single_plan import scene_collision

    torch.set_num_threads(1)
    rng = np.random.default_rng(20261124)
    geometry = WarehouseGeometry(read_json(scene_path))
    collision = scene_collision(SCENE, "cpu", 0.0)
    connection = pb.connect(pb.DIRECT)
    try:
        pb.setAdditionalSearchPath(pybullet_data.getDataPath())
        arm = pb.loadURDF("franka_panda/panda.urdf", useFixedBase=True)
        # All pickup states are frozen before any target pair is evaluated.
        starts = sample_pickups(pb, arm, collision, rng, per_surface)
        groups = {}
        for name, difficulty, stop, xy, support in GROUPS:
            height = geometry.support(support, xy)
            rots = orientations(support.startswith("shelf"))
            _, pose, clearance, valid, accessible = ik_survey(pb, arm, collision, stop, rots, rng)
            if not valid.any():
                raise ValueError(f"{name}: no collision-free IK at parking center")
            selected = int(np.argmax(np.where(valid, clearance, -np.inf)))
            nominal = pose[selected, 3:]
            goal = dict(
                mode="throwing",
                stop_center_xyz=stop,
                stop_radius_m=0.03,
                stop_margin_m=0.01,
                ground_z_m=round(height, 5),
                landing_position_xy=xy,
                landing_half_extents_xy=HALF_EXTENTS.tolist(),
                offset_ee=OFFSET.tolist(),
                phase_distribution="center",
            )
            ThrowGoal.from_request(goal)
            # Sample vertical access over the whole box, from first sphere contact to 20 cm above it.
            grid = np.array(list(itertools.product(np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))))
            floor = np.c_[xy + grid * HALF_EXTENTS, np.full(len(grid), height + PAYLOAD_RADIUS)]
            columns = floor[:, None, :] + np.c_[np.zeros((21, 2)), np.linspace(0, 0.20, 21)][None]
            clear = geometry.clearance(columns.reshape(-1, 3), support).reshape(len(grid), -1).min(axis=-1)
            groups[name] = dict(
                difficulty=difficulty,
                support=support,
                goal=goal,
                orientation_xyzw=nominal.tolist(),
                parking_ik_orientations=accessible,
                parking_max_clearance_mm=1000 * float(clearance[selected]),
                clear_drop_columns=int((clear > 0).sum()),
                drop_worst_clearance_mm=1000 * float(clear.min()),
            )
    finally:
        pb.disconnect(connection)
    return dict(starts=starts, groups=groups)


def checked_flight(metrics, geometry, group):
    """Test the executed launch state against the static room using the L1 sphere radius."""
    goal = group["goal"]
    p = np.asarray(metrics["release_position_m"])
    v = np.asarray(metrics["release_velocity_m_s"])
    plane = goal["ground_z_m"] + PAYLOAD_RADIUS
    hit = landing_point(p, v, plane)
    if hit is None:
        return False
    h = p[2] - plane
    root = np.sqrt(v[2] ** 2 + 2 * GRAVITY_M_S2 * h)
    t_end = (v[2] + root) / GRAVITY_M_S2
    time = np.linspace(0, t_end, int(np.ceil(t_end / 0.002)) + 2)
    path = p + time[:, None] * v
    path[:, 2] -= 0.5 * GRAVITY_M_S2 * time**2
    return bool(
        (geometry.clearance(path, group["support"]) > 0).all()
        and (np.abs(hit[:2] - goal["landing_position_xy"]) <= HALF_EXTENTS).all()
    )


def report(out, design, candidates, geometry):
    lines = [
        "# Warehouse 固定停车区与着陆框",
        "",
        f"每组 {len(design['starts'])} 个配对起点，每次规划 {candidates} 个候选。"
        "采用静态 Warehouse，起点为桌面和货架的独立随机 IK 解。"
        "所有停车球为 30 mm，内球 20 mm，着陆框为 80 × 60 mm。"
        "预计命中由 L0 质点模型判定。球体飞行预检仅检查每条已导出候选的静态场景碰撞和半径修正后的着陆位置。",
        "",
        "| 配对 | 设计难度 | 停车中心 xyz m | 着陆框中心 xyz m | 停车 IK 方向 /8 | 停车最大间隙 mm | 竖直通道 /25 | 路径及停车成功 | L0 着陆成功 | L0 达标候选 | 球体飞行预检 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_surface = []
    for name, *_ in GROUPS:
        group = design["groups"][name]
        results = []
        tested = {"table": 0, "shelf": 0}
        surface_hits = {"table": 0, "shelf": 0}
        flights = []
        for start in design["starts"]:
            result = out / name / start["id"] / "result.json"
            if result.exists():
                row = read_json(result)
                results.append(row)
                tested[start["source"]] += 1
                if row["status"] == "success":
                    surface_hits[start["source"]] += 1
                    best = row["throw"]["best"]
                    flights.append(
                        1000
                        * np.linalg.norm(
                            np.asarray(best["achieved_landing_position_m"][:2]) - best["release_position_m"][:2]
                        )
                    )
        paths = sum(row["candidates"]["valid"] > 0 for row in results)
        hits = sum(row["status"] == "success" for row in results)
        candidate_hits = sum(row["throw"]["landing_valid_candidates"] for row in results)
        flight = sum(any(checked_flight(c, geometry, group) for c in row["throw"].get("top_k", [])) for row in results)
        goal = group["goal"]
        lines.append(
            f"| {name} | {group['difficulty']} | {tuple(goal['stop_center_xyz'])} | "
            f"{(*goal['landing_position_xy'], goal['ground_z_m'])} | {group['parking_ik_orientations']} | "
            f"{group['parking_max_clearance_mm']:.1f} | {group['clear_drop_columns']} | "
            f"{paths}/{len(results)} | {hits}/{len(results)} | {candidate_hits}/{candidates * len(results)} | "
            f"{flight}/{len(results)} |"
        )
        horizontal = f"{np.median(flights):.1f}" if flights else "—"
        by_surface.append(
            f"| {name} | {surface_hits['table']}/{tested['table']} | {surface_hits['shelf']}/{tested['shelf']} | "
            f"{horizontal} |"
        )
    lines += [
        "",
        "竖直通道是在框内 5 × 5 位置上筛查直径 36 mm 球体上方 200 mm 空间。"
        "球体飞行预检用 2 ms 采样，未包含飞行期间机械臂自体及夹爪接触。",
        "",
        "| 配对 | 桌面起点命中 | 货架起点命中 | 所选轨迹的水平飞行距离中位数 mm |",
        "|---|---:|---:|---:|",
        *by_surface,
        "",
        "| 起点 | 物体初始位置 xyz m | 关节构型最小间隙 mm |",
        "|---|---|---:|",
    ]
    for start in design["starts"]:
        lines.append(
            f"| {start['id']} | {tuple(round(v, 3) for v in start['pickup_xyz'])} | {start['clearance_mm']:.2f} |"
        )
    temporary = out / "report.md.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(out / "report.md")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warehouse", type=Path, default=WAREHOUSE)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--starts-per-surface", type=int, default=2)
    parser.add_argument("--candidates", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if args.starts_per_surface < 1 or args.candidates < 1:
        parser.error("starts and candidate counts must be positive")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    scene_path = args.warehouse / "static_scene.json"
    geometry = WarehouseGeometry(read_json(scene_path))
    design_path = out / "design.json"
    if design_path.exists():
        design = read_json(design_path)
        if design["starts_per_surface"] != args.starts_per_surface or design["candidates"] != args.candidates:
            parser.error("resume with the original candidate and pickup counts")
    else:
        design = prepare(scene_path, args.starts_per_surface)
        design.update(starts_per_surface=args.starts_per_surface, candidates=args.candidates)
        _atomic_write_json(design_path, design)
    report(out, design, args.candidates, geometry)
    completed = all(
        (out / group / start["id"] / "result.json").exists() for group in design["groups"] for start in design["starts"]
    )
    if args.prepare_only or completed:
        return
    engine = build_throw_engine(args.checkpoint, SCENE, args.candidates, args.device, out / "config.yaml")
    _atomic_write_npz(
        out / "world.npz",
        times=np.array([0.0, 14.0]),
        positions=np.empty((2, 0, 3)),
        shapes=np.empty(0, dtype=int),
        sizes=np.empty((0, 3)),
    )
    world = load_throw_world(engine, out)
    for name, group in design["groups"].items():
        for start in design["starts"]:
            path = out / name / start["id"]
            if (path / "result.json").exists():
                continue
            request = dict(
                scene_id=SCENE,
                request_id=f"{name}-{start['id']}",
                schema_version=1,
                goal_type="cartesian",
                joint_names=list(EXPECTED_JOINT_NAMES),
                q_pos_start=start["q"],
                ee_pose_goal=[*group["goal"]["stop_center_xyz"], *group["orientation_xyzw"]],
                ik_candidates=0,
                seed=start["seed"],
                throw=group["goal"],
            )
            result = run_throw(engine, request, world, path)
            print(name, start["id"], result["status"], flush=True)
        report(out, design, args.candidates, geometry)


if __name__ == "__main__":
    main()
