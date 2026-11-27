"""Replay a planned JointDual throw with rigid contacts and bounded L2 perturbations."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pybullet as pb
import pybullet_data
from scipy.interpolate import CubicHermiteSpline

from mpd.inference.jointdual_throw import GRAVITY_M_S2, landing_point
from scripts.runtime.infer_once import _atomic_write_json, _atomic_write_npz, _sha256_file


DT = 1 / 500
IDENTITY = (0, 0, 0, 1)
ARM = tuple(range(7))
HAND = 8
FINGERS = (9, 10)
MASS_KG = 0.055
RADIUS_M = 0.018
GRASP_SETTLE_S = 0.20
CONTACT_DEBOUNCE_STEPS = 4
BASKET_RIM_HALF_THICKNESS_M = 0.002
WAREHOUSE_FLOOR_Z_M = -0.80
DEFAULT_PLAN = Path("benchmark_results/jointdual_throw_phase_regions_20261123/warehouse-0000/early/guided")
DEFAULT_CASE = Path("benchmark_results/oracle_routeb_four_env_20261112/warehouse/warehouse-0000")


@dataclass(frozen=True)
class Perturbation:
    com_offset_m: tuple = (0.0, 0.0, 0.0)
    release_delay_s: float = 0.0
    drag_coefficient_kg_m: float = 0.0
    finger_friction: float = 0.8


def read_json(path):
    return json.loads(path.read_text())


def input_data(plan, case):
    result = read_json(plan / "result.json")
    request = read_json(plan / "request.json")
    if result["status"] != "success" or request["request_id"] != read_json(case / "request.json")["request_id"]:
        raise ValueError("provide a successful throw plan and its matching frozen case")
    selected = result["throw"]["best"]
    if selected["target"]["mode"] != "throwing":
        raise ValueError("the physics benchmark uses throwing plans with parking and landing regions")
    with np.load(plan / "trajectory.npz", allow_pickle=False) as arrays:
        index = int(arrays["best_trajectory_topk_index"])
        if int(arrays["topk_source_candidate_indices"][index]) != selected["candidate"]:
            raise ValueError("the selected trajectory does not match the reported release candidate")
        times = arrays["topk_time_from_start"][index]
        replay = CubicHermiteSpline(times, arrays["topk_positions"][index], arrays["topk_velocities"][index])
    with np.load(case / "world.npz", allow_pickle=False) as arrays:
        world = {key: arrays[key] for key in ("times", "positions", "shapes", "sizes")}
    scene = read_json(case.parent / "static_scene.json")
    return selected, replay, times[-1], scene, world


def body(shape, position, orientation=IDENTITY, **dimensions):
    collision = pb.createCollisionShape(shape, **dimensions)
    return pb.createMultiBody(0, collision, basePosition=position, baseOrientation=orientation)


def setup_scene(scene, world, ground_z):
    ground = pb.loadURDF("plane.urdf", basePosition=[0, 0, ground_z])
    names = {ground: "ground"}
    for obstacle in scene["obstacles"]:
        w, x, y, z = obstacle["orientation"]
        settings = (
            dict(halfExtents=np.asarray(obstacle["size"]) / 2)
            if obstacle["type"] == "box"
            else dict(radius=obstacle["radius"])
        )
        shape = {"box": pb.GEOM_BOX, "sphere": pb.GEOM_SPHERE}[obstacle["type"]]
        names[body(shape, obstacle["position"], (x, y, z, w), **settings)] = obstacle["name"]
    moving = []
    if len(world["shapes"]) != len(world["sizes"]):
        raise ValueError("world obstacle shapes and sizes must have the same length")
    for index, (kind, size) in enumerate(zip(world["shapes"], world["sizes"])):
        shape, settings = {
            0: (pb.GEOM_SPHERE, dict(radius=size[0])),
            1: (pb.GEOM_BOX, dict(halfExtents=size)),
            2: (pb.GEOM_CAPSULE, dict(radius=size[0], height=2 * size[1])),
        }[int(kind)]
        moving.append(body(shape, world["positions"][0, index], **settings))
        names[moving[-1]] = f"moving_{index}"
    return names, moving


def add_basket_rim(names, goal):
    x, y = goal["landing_position_xy"]
    dx, dy = goal["landing_half_extents_xy"]
    z, edge = goal["ground_z_m"], BASKET_RIM_HALF_THICKNESS_M
    for sign in (-1, 1):
        names[body(pb.GEOM_BOX, (x, y + sign * (dy + edge), z), halfExtents=(dx + 2 * edge, edge, edge))] = "basket_rim"
        names[body(pb.GEOM_BOX, (x + sign * (dx + edge), y, z), halfExtents=(edge, dy, edge))] = "basket_rim"


def downward_crossing(previous, current, z):
    before = np.asarray(previous["position_m"])
    after = np.asarray(current["position_m"])
    if not before[2] > z >= after[2]:
        return None
    fraction = (before[2] - z) / (before[2] - after[2])
    return dict(
        time_s=previous["time_s"] + fraction * (current["time_s"] - previous["time_s"]),
        position_m=(before + fraction * (after - before)).tolist(),
    )


def tracking_command(arm, replay, time_s, open_gripper):
    pb.setJointMotorControlArray(
        arm,
        ARM,
        pb.POSITION_CONTROL,
        targetPositions=replay(time_s),
        targetVelocities=replay(time_s, 1),
        forces=[87, 87, 87, 87, 12, 12, 12],
        positionGains=[0.27] * 7,
    )
    pb.setJointMotorControlArray(
        arm,
        FINGERS,
        pb.POSITION_CONTROL,
        targetPositions=[0.04 if open_gripper else 0.007] * 2,
        forces=[12.0] * 2,
    )


def object_state(payload, time_s):
    position, _ = pb.getBasePositionAndOrientation(payload)
    velocity, angular_velocity = pb.getBaseVelocity(payload)
    return dict(time_s=time_s, position_m=position, velocity_m_s=velocity, angular_velocity_rad_s=angular_velocity)


def simulate(data, perturbation, trace=False, robot_trace=None, *, basket=False, floor_z_m=None):
    plan, replay, duration, scene, world = data
    target = plan["target"]
    ground_z = target["ground_z_m"]
    command_time = plan["release_time_s"] + perturbation.release_delay_s
    client = pb.connect(pb.DIRECT)
    try:
        pb.setAdditionalSearchPath(pybullet_data.getDataPath())
        pb.setGravity(0, 0, -GRAVITY_M_S2)
        pb.setTimeStep(DT)
        pb.setPhysicsEngineParameter(numSolverIterations=80, deterministicOverlappingPairs=1)
        floor_z = min(0.0, ground_z) if target.get("landing_half_extents_xy") is not None else ground_z
        if basket:
            floor_z = WAREHOUSE_FLOOR_Z_M
        if floor_z_m is not None:
            floor_z = floor_z_m
        names, moving = setup_scene(scene, world, floor_z)
        if basket:
            add_basket_rim(names, target)
        arm = pb.loadURDF("franka_panda/panda.urdf", useFixedBase=True)
        initial_angles = replay(0)
        if len(initial_angles) != len(ARM):
            raise ValueError("the replay must specify an angle for each Panda arm joint")
        for joint, angle in zip(ARM, initial_angles):
            pb.resetJointState(arm, joint, angle)
        for finger in FINGERS:
            pb.resetJointState(arm, finger, RADIUS_M)
            pb.changeDynamics(arm, finger, lateralFriction=perturbation.finger_friction)
        hand_position, hand_rotation = pb.getLinkState(arm, HAND, computeForwardKinematics=1)[4:6]
        position, rotation = pb.multiplyTransforms(hand_position, hand_rotation, target["offset_ee"], IDENTITY)
        payload = pb.createMultiBody(
            MASS_KG,
            pb.createCollisionShape(pb.GEOM_SPHERE, radius=RADIUS_M),
            basePosition=position,
            baseOrientation=rotation,
            baseInertialFramePosition=perturbation.com_offset_m,
        )
        pb.changeDynamics(
            payload,
            -1,
            localInertiaDiagonal=[0.4 * MASS_KG * RADIUS_M**2] * 3,
            lateralFriction=0.8,
            linearDamping=0.0,
            angularDamping=0.0,
            restitution=0.0,
        )
        tracking_command(arm, replay, 0.0, False)
        for _ in range(round(GRASP_SETTLE_S / DT)):
            pb.stepSimulation()
        initial_grasp = {c[4] for c in pb.getContactPoints(payload, arm) if c[9] > 0}
        release = first_contact = None
        basket_crossing = None
        previous_state = object_state(payload, 0.0)
        free_samples = []
        trajectory = []
        arm_contacts = set()
        opened = None
        arm_recontact = False
        for step in range(round((duration + 2) / DT)):
            time_s = step * DT
            for index, obstacle in enumerate(moving):
                center = [np.interp(time_s, world["times"], column) for column in world["positions"][:, index].T]
                pb.resetBasePositionAndOrientation(obstacle, center, IDENTITY)
            if time_s >= command_time and opened is None:
                opened = time_s
            tracking_command(arm, replay, min(time_s, duration), opened is not None)
            if perturbation.drag_coefficient_kg_m:
                position, _ = pb.getBasePositionAndOrientation(payload)
                speed = np.asarray(pb.getBaseVelocity(payload)[0])
                force = -perturbation.drag_coefficient_kg_m * np.linalg.norm(speed) * speed
                pb.applyExternalForce(payload, -1, force, position, pb.WORLD_FRAME)
            pb.stepSimulation()
            state = object_state(payload, time_s + DT)
            contacts = pb.getContactPoints(bodyA=payload)
            touching_arm = any(contact[2] == arm and contact[9] > 0 for contact in contacts)
            if release is not None and touching_arm:
                arm_recontact = True
            if release is None:
                if touching_arm:
                    free_samples.clear()
                else:
                    free_samples.append(state)
                    if len(free_samples) >= CONTACT_DEBOUNCE_STEPS:
                        release = free_samples[0]
            if first_contact is None:
                contact = next((hit for hit in contacts if hit[2] in names and hit[9] > 0), None)
                if contact is not None:
                    first_contact = dict(
                        **state,
                        surface=names[contact[2]],
                        surface_contact_m=contact[6],
                        ground_height_contact=abs(contact[6][2] - ground_z) < 0.003 and contact[7][2] > 0.5,
                    )
                elif basket and release is not None and basket_crossing is None:
                    basket_crossing = downward_crossing(previous_state, state, ground_z)
            previous_state = state
            arm_contacts.update(
                names[hit[2]]
                for hit in pb.getContactPoints(bodyA=arm)
                if hit[2] in names and hit[3] in (*ARM, HAND, *FINGERS) and hit[9] > 0
            )
            if trace:
                trajectory.append([state["time_s"], *state["position_m"], *state["velocity_m_s"]])
            if robot_trace is not None:
                joints = [item[0] for item in pb.getJointStates(arm, (*ARM, *FINGERS))]
                _, rotation = pb.getBasePositionAndOrientation(payload)
                robot_trace.append([state["time_s"], *joints, *state["position_m"], *rotation])
            if first_contact is not None and time_s >= duration:
                break
        stop_position = np.asarray(pb.getLinkState(arm, HAND)[4])
    finally:
        pb.disconnect(client)

    target_xy = np.asarray(target["landing_position_xy"])
    ground_landing = (
        first_contact is not None
        and first_contact["ground_height_contact"]
        and release is not None
        and first_contact["time_s"] >= release["time_s"]
    )
    scored_event = first_contact if ground_landing else None
    if basket:
        clean_entry = first_contact is not None and first_contact["surface"] == "ground"
        scored_event = basket_crossing if clean_entry else None
    landing_error = (
        float(np.linalg.norm(np.asarray(scored_event["position_m"][:2]) - target_xy))
        if scored_event is not None
        else None
    )
    landing_hit = False
    if scored_event is not None:
        half_extents = target.get("landing_half_extents_xy")
        if half_extents is None:
            landing_hit = landing_error <= target["landing_radius_m"]
        else:
            available = np.asarray(half_extents) - (RADIUS_M if basket else 0.0)
            landing_hit = bool((np.abs(np.asarray(scored_event["position_m"][:2]) - target_xy) <= available).all())
    flight_range = (
        float(np.linalg.norm(np.asarray(scored_event["position_m"][:2]) - release["position_m"][:2]))
        if scored_event is not None
        else None
    )
    predicted = None
    release_center = target.get("release_center_xyz")
    release_error = None
    release_hit = None
    if release_center is not None:
        if release is not None:
            release_error = float(np.linalg.norm(np.asarray(release["position_m"]) - release_center))
        release_hit = release_error is not None and release_error <= target["release_radius_m"]
    if release is not None:
        contact_height = ground_z if basket else ground_z + RADIUS_M
        predicted = landing_point(
            np.asarray(release["position_m"]), np.asarray(release["velocity_m_s"]), contact_height
        )
    early_release = release is not None and (opened is None or release["time_s"] < opened)
    grasped = set(FINGERS).issubset(initial_grasp)
    executed = grasped and release is not None and not early_release and not arm_contacts and not arm_recontact
    stop_error = float(np.linalg.norm(stop_position - np.asarray(target["stop_center_xyz"])))
    return (
        dict(
            perturbation=asdict(perturbation),
            initial_grasp_confirmed=grasped,
            gripper_open_command_time_s=opened,
            actual_release=release,
            release_position_error_mm=None if release_error is None else 1000 * release_error,
            release_within_region=release_hit,
            actual_release_delay_ms=1000 * (release["time_s"] - opened) if release and opened is not None else None,
            early_release=early_release,
            arm_recontact=arm_recontact,
            predicted_landing_from_actual_release_m=predicted,
            first_environment_contact=first_contact,
            basket_crossing=basket_crossing,
            ground_landing=ground_landing,
            landing_error_mm=None if landing_error is None else 1000 * landing_error,
            horizontal_flight_m=flight_range,
            arm_environment_contacts=sorted(arm_contacts),
            stop_position_error_mm=1000 * stop_error,
            landing_hit=landing_hit,
            success=executed and release_hit is not False and landing_hit and stop_error <= target["stop_radius_m"],
        ),
        trajectory,
    )


def perturbations(seed, trials):
    rng = np.random.default_rng(seed)
    # Pair the same draw across isolated and combined perturbations.
    groups = {name: [] for name in ("com", "delay", "drag", "friction", "combined")}
    for _ in range(trials):
        direction = rng.normal(size=3)
        offset = tuple(0.004 * rng.random() ** (1 / 3) * direction / np.linalg.norm(direction))
        delay = rng.uniform(0, 0.04)
        drag = rng.uniform(0.00015, 0.00060)
        friction = rng.uniform(0.35, 0.95)
        groups["com"].append(Perturbation(com_offset_m=offset))
        groups["delay"].append(Perturbation(release_delay_s=delay))
        groups["drag"].append(Perturbation(drag_coefficient_kg_m=drag))
        groups["friction"].append(Perturbation(finger_friction=friction))
        groups["combined"].append(Perturbation(offset, delay, drag, friction))
    return groups


def landing_xy(value):
    return "—" if value is None else f"({value[0]:.5f}, {value[1]:.5f})"


def report_l1(plan, nominal):
    origin = plan["achieved_landing_position_m"]
    actual = nominal["actual_release"]
    contact = nominal["first_environment_contact"]
    lines = [
        "# L1 刚体接触释放",
        "",
        "PyBullet Panda 关节位置控制，球形刚体质量 55 g、半径 18 mm，仿真步长 2 ms。"
        "夹爪闭合建立摩擦接触后回放规划轨迹，在计划时刻发出张开命令。"
        "连续四步未检测到机器人接触时，记录其中第一步为脱手时刻。"
        "Warehouse 静态物体和移动障碍轨迹来自冻结任务。",
        "",
        "| 数据 | 水平位置 m |",
        "|---|---|",
        f"| 落地目标中心 | {landing_xy(plan['expected_landing_position_m'])} |",
        f"| L0 计划状态推算落点 | {landing_xy(origin)} |",
        f"| 实际脱手状态推算落点 | {landing_xy(nominal['predicted_landing_from_actual_release_m'])} |",
        f"| 仿真首次环境接触时的质心水平坐标 | {landing_xy(contact['position_m'] if contact else None)} |",
        "",
        f"计划释放时刻 {plan['release_time_s']:.4f} s，规划落点误差 {plan['landing_position_error_m']*1000:.2f} mm。",
    ]
    if actual and contact:
        release_offset = np.linalg.norm(np.asarray(actual["position_m"]) - plan["release_position_m"])
        speed_offset = np.linalg.norm(np.asarray(actual["velocity_m_s"]) - plan["release_velocity_m_s"])
        analytic = nominal["predicted_landing_from_actual_release_m"]
        discrepancy = (
            np.linalg.norm(np.asarray(contact["position_m"][:2]) - analytic[:2]) if analytic is not None else None
        )
        lines += [
            f"张开命令 {nominal['gripper_open_command_time_s']:.4f} s，实际脱手 {actual['time_s']:.4f} s，"
            f"脱手时的位置变化 {release_offset*1000:.2f} mm，速度向量变化 {speed_offset:.4f} m/s。",
            f"首次接触物体为 {contact['surface']}，时刻 {contact['time_s']:.4f} s。",
        ]
        if discrepancy is not None:
            lines.append(f"由实际脱手预测的水平落点与仿真首次接触时的质心水平坐标相差 {discrepancy*1000:.2f} mm。")
    if nominal["landing_error_mm"] is not None:
        lines.append(f"首次地面接触的落点误差 {nominal['landing_error_mm']:.2f} mm。")
    if nominal["release_within_region"] is not None:
        error = nominal["release_position_error_mm"]
        distance = "无脱手读数" if error is None else f"距球心 {error:.2f} mm"
        status = "通过" if nominal["release_within_region"] else "失败"
        lines.append(f"实际脱手位置验收{status}，{distance}。")
    lines += [
        f"停车误差 {nominal['stop_position_error_mm']:.2f} mm，"
        f"联合验收{'通过' if nominal['success'] else '失败'}。",
        "",
        "实际脱手状态的解析估计使用球半径调整接地高度。首次接地以球体接触水平承载面时的质心水平投影计量。",
    ]
    return "\n".join(lines) + "\n"


def report_l2(groups, nominal, seed):
    lines = [
        "# L2 刚体不确定性实验",
        "",
        f"固定同一条 L1 计划，seed 为 {seed}。分别改变质心偏移（半径 4 mm 的球内均匀采样）、夹爪摩擦"
        "（0.35–0.95）、张开命令附加延迟（0–40 ms）、二次阻力系数（0.00015–0.00060 kg/m）。"
        "联合组复用四个单项扰动组的对应采样。落点为首次水平承载面接触时的质心水平投影。",
        "",
        "| 组 | 试次 | 落地区命中 | 联合通过 | 首次接触误差中位数 mm | 最大 mm |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group, rows in dict(nominal=[nominal], **groups).items():
        errors = [row["landing_error_mm"] for row in rows if row["landing_error_mm"] is not None]
        median = f"{np.median(errors):.2f}" if errors else "—"
        worst = f"{max(errors):.2f}" if errors else "—"
        lines.append(
            f"| {group} | {len(rows)} | {sum(row['landing_hit'] for row in rows)} | "
            f"{sum(row['success'] for row in rows)} | {median} | {worst} |"
        )
    lines += [
        "",
        "联合通过要求抓持建立、按命令脱手、无重新接触、机械臂全程无环境接触，且停车和落点均在各自范围内。"
        "配置释放球时，实际脱手质心也须在释放外球内。",
        "质心偏移与阻力的数值用于受控扰动实验。",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("l1", "l2"))
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--case", type=Path, default=DEFAULT_CASE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay-dir", type=Path, help="export a successful rectangular L1 replay to this directory")
    parser.add_argument("--trials", type=int, default=16, help="L2 trials per perturbation group")
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args(argv)
    if args.trials <= 0 or args.seed < 0:
        parser.error("trials must be positive and seed must be nonnegative")
    if args.replay_dir is not None and args.stage != "l1":
        parser.error("--replay-dir requires l1")
    data = input_data(args.plan, args.case)
    if args.replay_dir is not None and data[0]["target"].get("landing_half_extents_xy") is None:
        parser.error("--replay-dir requires a rectangular landing region")
    args.out.mkdir(parents=True, exist_ok=True)
    provenance = {
        str(path.resolve()): _sha256_file(path)
        for path in (
            args.plan / "result.json",
            args.plan / "trajectory.npz",
            args.plan / "request.json",
            args.case / "request.json",
            args.case / "world.npz",
            args.case.parent / "static_scene.json",
        )
    }
    l1_path = args.out / "l1.json"
    if args.stage == "l1":
        robot_trace = [] if args.replay_dir is not None else None
        nominal, trace = simulate(data, Perturbation(), trace=True, robot_trace=robot_trace)
        if args.replay_dir is not None and nominal["success"]:
            args.replay_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_npz(args.replay_dir / "trace.npz", trace=np.asarray(robot_trace))
            _atomic_write_json(args.replay_dir / "result.json", dict(goal=data[0], physics=nominal))
        _atomic_write_json(l1_path, dict(inputs=provenance, plan=data[0], nominal=nominal))
        _atomic_write_npz(args.out / "l1_trace.npz", payload=np.asarray(trace))
        report = report_l1(data[0], nominal)
    else:
        if not l1_path.exists():
            parser.error("run l1 first")
        l1 = read_json(l1_path)
        if l1["inputs"] != provenance:
            parser.error("L2 plan and frozen case must match L1")
        groups = {}
        for name, settings in perturbations(args.seed, args.trials).items():
            groups[name] = [simulate(data, setting)[0] for setting in settings]
            print(f"{name}: {sum(row['success'] for row in groups[name])}/{args.trials} successful", flush=True)
        _atomic_write_json(args.out / "l2.json", dict(inputs=provenance, seed=args.seed, groups=groups))
        report = report_l2(groups, l1["nominal"], args.seed)
    (args.out / f"{args.stage}.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
