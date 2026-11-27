"""Render successful Warehouse rigid-body throw traces in Isaac Lab."""

# ruff: noqa: E402
# Isaac Sim extensions must be launched before importing camera and USD modules.
import argparse
import json
import os
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--payloads", type=Path)
parser.add_argument("--scene", type=Path)
parser.add_argument("--urdf", type=Path)
parser.add_argument("--output-dir", type=Path)
parser.add_argument("--fps", type=int, default=20)
parser.add_argument("--width", type=int, default=960)
parser.add_argument("--height", type=int, default=540)
parser.add_argument("--only")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
for name in ("payloads", "scene", "urdf", "output_dir"):
    if getattr(args, name) is None:
        parser.error(f"--{name.replace('_', '-')} is required")
args.enable_cameras = True
app = AppLauncher(args).app

import cv2
import numpy as np
import torch
from pxr import Gf, UsdGeom
import omni.usd
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from isaaclab.utils import configclass
from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG

from throw_replay_overlay import (
    FOCAL_LENGTH,
    HORIZONTAL_APERTURE,
    camera_view,
    draw_annotations,
    projection,
    replay_times,
    scoring_event,
)


def read_json(path):
    return json.loads(path.read_text())


def add_cube(path, position, size, color, orientation=(1.0, 0.0, 0.0, 0.0)):
    config = sim_utils.CuboidCfg(size=tuple(size), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))
    config.func(path, config, translation=tuple(position), orientation=tuple(orientation))


def add_sphere(path, position, radius, color, opacity=1.0):
    config = sim_utils.SphereCfg(
        radius=radius,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, opacity=opacity, roughness=0.7),
    )
    config.func(path, config, translation=tuple(position))
    return UsdGeom.Xformable(omni.usd.get_context().get_stage().GetPrimAtPath(path))


def targets(stage, index, media):
    root = UsdGeom.Xform.Define(stage, f"/World/Throw{index}")
    path = str(root.GetPath())
    goal = media["goal"]["target"]
    blue = (0.02, 0.55, 1.0)
    yellow = (1.0, 0.72, 0.04)
    green = (0.05, 1.0, 0.1)
    add_sphere(path + "/Parking", goal["stop_center_xyz"], goal["stop_radius_m"], blue, opacity=0.27)
    x, y = goal["landing_position_xy"]
    dx, dy = goal["landing_half_extents_xy"]
    z = goal["ground_z_m"] + 0.003
    for sign, label in ((-1.0, "Minus"), (1.0, "Plus")):
        add_cube(path + "/Long" + label, (x, y + sign * dy, z), (2 * dx, 0.004, 0.004), yellow)
        add_cube(path + "/Short" + label, (x + sign * dx, y, z), (0.004, 2 * dy, 0.004), yellow)
    px, py, _ = scoring_event(media["physics"])["position_m"]
    add_sphere(path + "/Impact", (px, py, z + 0.0005), 0.005, green)
    object_node = add_sphere(path + "/Sandbag", (0.0, 0.0, 0.0), 0.018, (0.9, 0.22, 0.04))
    prim = object_node.GetPrim()
    from pxr import UsdPhysics

    rigid = UsdPhysics.RigidBodyAPI.Apply(prim)
    rigid.CreateKinematicEnabledAttr(True)
    rigid.CreateRigidBodyEnabledAttr(False)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.055)
    operations = {op.GetOpType(): op for op in object_node.GetOrderedXformOps()}
    root.MakeInvisible()
    return root, operations[UsdGeom.XformOp.TypeTranslate], operations[UsdGeom.XformOp.TypeOrient]


def draw_hud(rgb, label, media, instant, position, project, focal_px):
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    size = args.width / 960
    cv2.rectangle(frame, (0, 0), (args.width, round(83 * size)), (31, 27, 20), -1)
    physics = media["physics"]
    release = physics["actual_release"]["time_s"]
    impact = physics["first_environment_contact"]["time_s"]
    score_time = scoring_event(physics)["time_s"]
    basket = physics.get("basket_crossing") is not None
    event = "carrying" if instant < release else "flight"
    if instant >= impact:
        event = "landed"
    elif basket and instant >= score_time:
        event = "through rim"
    frame = draw_annotations(frame, media, instant, position, project, focal_px)

    def text(value, row, color=(235, 235, 235), scale=0.52):
        cv2.putText(
            frame,
            value,
            (round(14 * size), round(row * size)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale * size,
            color,
            max(1, round(size)),
            cv2.LINE_AA,
        )

    text(label.replace("__", "  |  "), 24, scale=0.68)
    timing = f"rim crossing {score_time:.3f} s" if basket else f"first contact {impact:.3f} s"
    text(f"t = {instant:.2f} s  |  {event.upper()}  |  release {release:.3f} s  |  {timing}", 47)
    target_label = "open rim" if basket else "landing box"
    marker_label = "rim crossing" if basket else "first contact"
    text(
        f"Yellow: {target_label}   Blue: parking sphere   Orange: sandbag   Green: {marker_label}", 70, (150, 224, 255)
    )
    text(
        f"Landing error {physics['landing_error_mm']:.1f} mm  |  parking error {physics['stop_position_error_mm']:.1f} mm",
        (args.height - 15) / size,
        (255, 255, 255),
    )
    return frame


def render():
    args.output_dir.mkdir(parents=True, exist_ok=True)
    entries = sorted(args.payloads.glob("*/result.json"))
    if args.only:
        entries = [p for p in entries if args.only in p.parent.name]
    if not entries:
        raise ValueError("no matching replay traces")
    converter = UrdfConverter(
        UrdfConverterCfg(
            asset_path=str(args.urdf.resolve()),
            usd_dir=str((args.output_dir / "robot_usd").resolve()),
            fix_base=True,
            merge_fixed_joints=False,
            joint_drive=None,
        )
    )
    panda = FRANKA_PANDA_HIGH_PD_CFG.copy()
    panda.spawn.usd_path = converter.usd_path
    panda.spawn.rigid_props.disable_gravity = True
    panda.spawn.articulation_props.enabled_self_collisions = False

    @configclass
    class ReplayScene(InteractiveSceneCfg):
        dome = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=1200.0))
        camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Camera",
            update_period=0.0,
            height=args.height,
            width=args.width,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=FOCAL_LENGTH, horizontal_aperture=HORIZONTAL_APERTURE),
        )
        robot = panda.replace(prim_path="{ENV_REGEX_NS}/Robot")

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 240.0, device=args.device))
    scene = InteractiveScene(ReplayScene(num_envs=1, env_spacing=2.5))
    static = read_json(args.scene)
    for index, box in enumerate(static["obstacles"]):
        if box["type"] != "box":
            raise ValueError("expected Warehouse static boxes")
        add_cube(f"/World/Static/Object{index}", box["position"], box["size"], (0.19, 0.22, 0.28), box["orientation"])
    media_by_path = {entry: read_json(entry) for entry in entries}
    uses_lower_floor = any(
        value["physics"].get("basket_crossing") is not None or value["goal"]["target"]["ground_z_m"] < -0.1
        for value in media_by_path.values()
    )
    if uses_lower_floor:
        add_cube("/World/Static/LowerFloor", (0.90, 0.0, -0.808), (3.60, 2.60, 0.01), (0.36, 0.39, 0.41))
    elif any(value["goal"]["target"]["landing_position_xy"][0] > 0.90 for value in media_by_path.values()):
        add_cube("/World/Static/AisleFloor", (1.26, 0.0, -0.008), (0.72, 1.48, 0.01), (0.36, 0.39, 0.41))
    stage = omni.usd.get_context().get_stage()
    overlays = {p: targets(stage, i, media_by_path[p]) for i, p in enumerate(entries)}
    sim.reset()
    robot, camera = scene["robot"], scene["camera"]
    joints, _ = robot.find_joints(
        [*[f"panda_joint{i}" for i in range(1, 8)], "panda_finger_joint1", "panda_finger_joint2"],
        preserve_order=True,
    )
    if len(joints) != 9:
        raise RuntimeError("seven Panda joints and two fingers are required")
    zero_velocity = torch.zeros_like(robot.data.default_joint_vel)
    pose = robot.data.default_joint_pos.clone()
    for path in entries:
        label = path.parent.name
        video = args.output_dir / (label + ".mp4")
        stats = args.output_dir / (label + ".json")
        if video.exists() and stats.exists() and video.stat().st_size == read_json(stats)["bytes"]:
            continue
        media = media_by_path[path]
        if not media["physics"]["success"]:
            raise ValueError(f"{label} has no validated physical replay")
        target = media["goal"]["target"]
        eye, focus = camera_view(target)
        camera.set_world_poses_from_view(
            torch.tensor([eye], device=sim.device),
            torch.tensor([focus], device=sim.device),
        )
        overlay, translate, rotate = overlays[path]
        overlay.MakeVisible()
        with np.load(path.with_name("trace.npz"), allow_pickle=False) as record:
            trace = record["trace"]
        end = trace[-1, 0]
        release = media["physics"]["actual_release"]["time_s"]
        impact = media["physics"]["first_environment_contact"]["time_s"]
        score_time = scoring_event(media["physics"])["time_s"]
        times = replay_times(end, release, impact, args.fps)
        states = np.column_stack([np.interp(times, trace[:, 0], column) for column in trace[:, 1:].T])
        temporary = video.with_suffix(".partial.mp4")
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.width, args.height))
        if not writer.isOpened():
            raise RuntimeError(f"cannot encode {video}")
        preview = None
        project, focal_px = projection(target, args.width, args.height)
        try:
            for index, (instant, state) in enumerate(zip(times, states, strict=True)):
                pose[:, joints] = torch.as_tensor(state[:9], device=sim.device, dtype=pose.dtype)
                robot.write_joint_position_to_sim(position=pose)
                robot.write_joint_velocity_to_sim(velocity=zero_velocity)
                robot.set_joint_position_target(target=pose)
                translate.Set(Gf.Vec3d(*map(float, state[9:12])))
                x, y, z, w = state[12:16] / np.linalg.norm(state[12:16])
                rotation = Gf.Quatd if rotate.GetPrecision() == UsdGeom.XformOp.PrecisionDouble else Gf.Quatf
                vector = Gf.Vec3d if rotation == Gf.Quatd else Gf.Vec3f
                rotate.Set(rotation(float(w), vector(float(x), float(y), float(z))))
                scene.write_data_to_sim()
                sim.step(render=False)
                robot.write_joint_position_to_sim(position=pose)
                robot.write_joint_velocity_to_sim(velocity=zero_velocity)
                sim.forward()
                scene.update(sim.get_physics_dt())
                for _ in range(8 if index == 0 else 1):
                    sim.render()
                camera.update(1.0 / args.fps, force_recompute=True)
                rgb = camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
                frame = draw_hud(rgb, label, media, instant, state[9:12], project, focal_px)
                writer.write(frame)
                if abs(instant - score_time) < 0.025:
                    preview = frame.copy()
        finally:
            writer.release()
            overlay.MakeInvisible()
        capture = cv2.VideoCapture(str(temporary))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
        if frames != len(times):
            raise RuntimeError(f"incomplete video {label}: {frames}/{len(times)}")
        temporary.replace(video)
        if preview is not None:
            cv2.imwrite(str(video.with_suffix(".png")), preview)
        stats.write_text(json.dumps({"frames": frames, "bytes": video.stat().st_size}) + "\n")
        print(f"{label}: {frames} frames", flush=True)


if __name__ == "__main__":
    try:
        render()
    except Exception:
        traceback.print_exc()
        os._exit(1)
    # Isaac Sim can stall in its shutdown hooks after all writers have closed.
    os._exit(0)
