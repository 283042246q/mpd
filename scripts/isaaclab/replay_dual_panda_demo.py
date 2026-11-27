"""IsaacLab side of the dual-Panda demo, driven by one simulation clock."""

import argparse
import json
import math
from pathlib import Path
import time
import traceback

from isaaclab.app import AppLauncher

from dual_panda_timeline import Trajectory, write_json


def play_saved(args, app, sim, scene, a, b, delay, impose, dt, camera_view):
    end = max(a.duration, delay + b.duration)
    if args.video is None:
        wall_start = time.monotonic()
        for step in range(math.ceil(end / dt) + 1):
            if not app.is_running():
                return dict(status="closed", replay_until_s=min(step * dt, end))
            instant = min(step * dt, end)
            if not args.headless:
                time.sleep(max(0.0, wall_start + instant - time.monotonic()))
            impose(a(instant), b(instant - delay))
            sim.step(render=not args.headless and (step % 4 == 0 or instant == end))
            scene.update(dt)
        return dict(status="complete", b_start_sim_s=delay, replay_until_s=end)

    import cv2
    import numpy as np
    import torch

    camera = scene["camera"]
    camera.set_world_poses_from_view(
        torch.tensor([camera_view[0]], device=sim.device),
        torch.tensor([camera_view[1]], device=sim.device),
    )
    video = args.video
    video.parent.mkdir(parents=True, exist_ok=True)
    pending = video.with_suffix(".inprogress.mp4")
    total_frames = math.ceil(end * args.fps) + 1
    writer = cv2.VideoWriter(str(pending), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.width, args.height))
    try:
        if not writer.isOpened():
            raise RuntimeError("could not open the MP4 writer")
        try:
            for frame in range(total_frames):
                if not app.is_running():
                    raise RuntimeError("IsaacLab closed before recording finished")
                instant = min(frame / args.fps, end)
                qa, qb = a(instant), b(instant - delay)
                impose(qa, qb)
                sim.step(render=False)
                impose(qa, qb)
                sim.forward()
                scene.update(dt)
                for _ in range(8 if frame == 0 else 1):
                    sim.render()
                try:
                    camera.update(dt, force_recompute=True)
                    rgb = camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
                except (RuntimeError, TypeError, KeyError) as error:
                    raise RuntimeError(
                        "IsaacLab could not read RGB frames. Check that its RTX renderer has a GPU."
                    ) from error
                if rgb.shape != (args.height, args.width, 3):
                    raise RuntimeError(f"unexpected RGB frame dimensions {rgb.shape}")
                rgb = np.clip(rgb, 0, 255).astype(np.uint8, copy=False)
                if frame == 0 and not rgb.any():
                    raise RuntimeError("IsaacLab camera returned a black frame. Check the RTX renderer.")
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                phase_b = "planning / parked" if instant < delay else "executing"
                if instant >= delay + b.duration:
                    phase_b = "finished / holding"
                cv2.rectangle(bgr, (0, 0), (args.width, 60), (24, 24, 24), -1)
                cv2.putText(
                    bgr,
                    f"t = {instant:05.2f} s   |   B: {phase_b}",
                    (16, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (240, 240, 240),
                    2,
                    cv2.LINE_AA,
                )
                writer.write(bgr)
        finally:
            writer.release()
        capture = cv2.VideoCapture(str(pending))
        try:
            written_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            capture.release()
        if written_frames != total_frames:
            raise RuntimeError(f"expected {total_frames} frames, found {written_frames}")
        pending.replace(video)
    finally:
        writer.release()
        pending.unlink(missing_ok=True)
    return dict(
        status="complete", b_start_sim_s=delay, replay_until_s=end, video=str(video), fps=args.fps, frames=total_frames
    )


def play(args, app):
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.utils import configclass
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
    from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG

    output = args.output
    manifest = json.loads((output / "demo.json").read_text())
    camera_view = (
        ((1.55, -2.2, 1.65), (0.55, 0.06, 0.32))
        if "static_scene" in manifest
        else ((1.65, -1.55, 1.25), (0.28, -0.30, 0.34))
    )
    delay = float(manifest["delay_s"])
    a = Trajectory(output / "arm_a.npz")
    wait_steps = math.ceil(delay * 120)
    dt = 1.0 / args.fps if args.video else delay / wait_steps
    saved_b = None
    if args.replay:
        result = json.loads((output / "b_result.json").read_text())
        if not result.get("valid") or result.get("start_s") != delay:
            raise ValueError("saved B trajectory did not pass verification for this timeline")
        saved_b = Trajectory(output / "arm_b.npz")
    panda = FRANKA_PANDA_HIGH_PD_CFG.copy()
    if args.robot_usd:
        panda.spawn.usd_path = args.robot_usd
    else:
        root = Path(__file__).resolve().parents[2]
        urdf = (
            root
            / "mpd/torch_robotics/torch_robotics/data/urdf/robots/franka_description"
            / "robots/panda_arm_hand_fixed_gripper.urdf"
        )
        converter = UrdfConverter(
            UrdfConverterCfg(
                asset_path=str(urdf),
                usd_dir=str(output / "robot_usd"),
                fix_base=True,
                merge_fixed_joints=False,
                joint_drive=None,
            )
        )
        panda.spawn.usd_path = converter.usd_path
        panda.init_state.joint_pos = {
            pattern: value
            for pattern, value in panda.init_state.joint_pos.items()
            if not pattern.startswith("panda_finger")
        }
        panda.actuators.pop("panda_hand")
    panda.spawn.rigid_props.disable_gravity = True
    panda.spawn.articulation_props.enabled_self_collisions = False

    @configclass
    class DemoSceneCfg(InteractiveSceneCfg):
        light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=1800.0))
        arm_a = panda.replace(
            prim_path="{ENV_REGEX_NS}/ArmA",
            init_state=panda.init_state.replace(
                pos=tuple(manifest["origin_a"]), rot=tuple(manifest.get("orientation_a", [1.0, 0.0, 0.0, 0.0]))
            ),
        )
        arm_b = panda.replace(
            prim_path="{ENV_REGEX_NS}/ArmB",
            init_state=panda.init_state.replace(
                pos=tuple(manifest["origin_b"]), rot=tuple(manifest.get("orientation_b", [1.0, 0.0, 0.0, 0.0]))
            ),
        )

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device=args.device))
    scene_cfg = DemoSceneCfg(num_envs=1, env_spacing=2.0)
    if args.video:
        from isaaclab.sensors import CameraCfg

        scene_cfg.camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/ReplayCamera",
            update_period=0.0,
            height=args.height,
            width=args.width,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=20.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.0)
            ),
        )
    scene = InteractiveScene(scene_cfg)
    obstacles = (
        manifest["static_scene"]["obstacles"]
        if "static_scene" in manifest
        else [dict(manifest["table"], type="box", group="fixed", orientation=[1.0, 0.0, 0.0, 0.0])]
    )
    for i, obj in enumerate(obstacles):
        if obj["type"] != "box":
            raise ValueError("dual-Panda replay expects box primitives")
        color = (0.68, 0.32, 0.10) if obj["group"] == "extra" else (0.18, 0.23, 0.32)
        cfg = sim_utils.CuboidCfg(
            size=tuple(obj["size"]),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.85),
        )
        cfg.func(
            f"/World/Warehouse/Box_{i:02d}",
            cfg,
            translation=tuple(obj["position"]),
            orientation=tuple(obj["orientation"]),
        )
    if not args.headless:
        sim.set_camera_view(eye=camera_view[0], target=camera_view[1])
    sim.reset()
    robots = [scene["arm_a"], scene["arm_b"]]
    for arm, robot in zip(("a", "b"), robots):
        if not {"panda_leftfinger", "panda_rightfinger"}.issubset(robot.body_names):
            raise RuntimeError(f"IsaacLab arm {arm.upper()} asset must include both Panda fingers")
        pos = robot.data.root_pos_w[0]
        quat = robot.data.root_quat_w[0]
        target_pos = pos.new_tensor(manifest[f"origin_{arm}"])
        target_quat = quat.new_tensor(manifest.get(f"orientation_{arm}", [1.0, 0.0, 0.0, 0.0]))
        if not torch.allclose(pos, target_pos, atol=1e-4, rtol=0) or (quat @ target_quat).abs() < 0.99999:
            raise RuntimeError(f"IsaacLab arm {arm.upper()} base pose differs from the planning scene")
    joint_ids = [
        robot.find_joints([f"panda_joint{j}" for j in range(1, 8)], preserve_order=True)[0] for robot in robots
    ]
    if any(len(ids) != 7 for ids in joint_ids):
        raise RuntimeError("Isaac asset must expose seven Panda arm joints in order")
    positions = [robot.data.default_joint_pos.clone() for robot in robots]
    velocities = [torch.zeros_like(q) for q in positions]
    for robot, q in zip(robots, positions):
        for i, name in enumerate(robot.joint_names):
            if name.startswith("panda_finger_joint"):
                q[:, i] = 0.04

    def impose(q_a, q_b):
        for robot, ids, q, dq, sample in zip(robots, joint_ids, positions, velocities, (q_a, q_b)):
            q[:, ids] = torch.as_tensor(sample, dtype=q.dtype, device=q.device)
            robot.write_joint_state_to_sim(q, dq)
            robot.set_joint_position_target(q)
        scene.write_data_to_sim()

    parked = manifest["b_request"]["q_pos_start"]
    if saved_b is not None:
        summary = play_saved(args, app, sim, scene, a, saved_b, delay, impose, dt, camera_view)
        write_json(args.status_path, summary)
        return

    impose(a(0.0), parked)
    sim.step(render=not args.headless)
    scene.update(dt)
    if not (output / "worker_ready.json").exists() or (output / "start.json").exists():
        raise RuntimeError("demo requires a ready planner and a fresh start marker")
    wall_start = time.monotonic()
    write_json(output / "start.json", dict(sim_time_s=0.0, wall_monotonic_s=wall_start, b_execute_at_sim_s=delay))
    step, b = 0, None
    end = max(a.duration, delay)
    result_path = output / "b_result.json"
    while app.is_running():
        instant = step * dt
        time.sleep(max(0.0, wall_start + instant - time.monotonic()))
        if step == wait_steps:
            result = json.loads(result_path.read_text()) if result_path.exists() else {}
            reason = None
            if not result:
                reason = "planner_not_ready"
            elif not result.get("valid"):
                reason = "planner_no_valid_result"
            elif result["ready_at_monotonic"] > wall_start + delay:
                reason = "planner_missed_wall_deadline"
            elif result["start_s"] != delay:
                reason = "inconsistent_execution_origin"
            if reason:
                write_json(output / "simulation.json", dict(status=reason, sim_time_s=delay, b_motion_started=False))
                raise RuntimeError(f"B held at the execution deadline ({delay:g}s): {reason}")
            b = Trajectory(output / "arm_b.npz")
            end = max(a.duration, delay + b.duration)
            write_json(
                output / "b_start.json", dict(sim_time_s=delay, actual_wall_elapsed_s=time.monotonic() - wall_start)
            )
        impose(a(instant), parked if b is None else b(instant - delay))
        sim.step(render=not args.headless and step % 4 == 0)
        scene.update(dt)
        if instant >= end:
            write_json(
                output / "simulation.json",
                dict(
                    status="complete",
                    b_motion_started=True,
                    b_start_sim_s=delay,
                    end_sim_s=instant,
                    wall_elapsed_s=time.monotonic() - wall_start,
                ),
            )
            return
        step += 1
    write_json(output / "simulation.json", dict(status="closed", sim_time_s=step * dt, b_motion_started=b is not None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--robot-usd")
    parser.add_argument("--replay", action="store_true", help="play already verified A and B trajectories")
    parser.add_argument("--video", type=Path, help="record saved-trajectory replay to this MP4")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--status-path", type=Path, help=argparse.SUPPRESS)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.output is None:
        parser.error("--output is required")
    if args.video:
        if not args.replay or args.video.suffix.lower() != ".mp4":
            parser.error("--video requires --replay and an .mp4 destination")
        if args.video.exists() or args.video.with_suffix(".inprogress.mp4").exists():
            parser.error("choose an unused video filename")
        if args.fps < 1 or any(n < 2 or n % 2 for n in (args.width, args.height)):
            parser.error("fps must be positive and video dimensions must be positive even numbers")
        args.enable_cameras = True
    if args.status_path is None:
        args.status_path = args.output / ("replay.json" if args.replay else "simulation.json")
    launcher = AppLauncher(args)
    try:
        play(args, launcher.app)
    except Exception:
        error = traceback.format_exc()
        print(error, flush=True)
        if args.replay or not args.status_path.exists():
            write_json(args.status_path, dict(status="error", traceback=error))
        raise
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
