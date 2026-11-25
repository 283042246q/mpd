"""Plan a throw from a frozen oracle case."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from scripts.runtime.infer_once import (
    NoValidTrajectoryError,
    _atomic_write_json,
    _atomic_write_npz,
)


def build_throw_engine(checkpoint, scene_id, candidates, device, config_path, *, top_k=None):
    from scripts.benchmarks.oracle_single_plan import scene_collision
    from scripts.runtime.jointdual_runtime_engine import DEFAULT_CONFIG
    from scripts.runtime.routeb_sweep_runtime import RouteBSweepRuntimeEngine
    import yaml

    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    config.update(
        scene_id=scene_id,
        candidates=candidates,
        collision_margin=0.0,
        ee_position_tolerance=0.03,
        ee_orientation_tolerance_deg=5.0,
        boundary_tolerance=5e-5,
        gradient_backend="active_static_sdf",
    )
    if top_k is not None:
        config["top_k"] = top_k
    collision = scene_collision(scene_id, device, config["collision_margin"])
    config_path.write_text(yaml.safe_dump(config))
    return RouteBSweepRuntimeEngine(
        ablation_identity=dict(preset="routeb_baseline"),
        joint_checkpoint=checkpoint,
        config_path=config_path,
        device_text=device,
        collision_backend=collision,
        allow_static_scene_transfer=True,
    )


def load_throw_world(engine, case_dir):
    from mpd.inference.prescribed_world import PrescribedDynamicWorld

    world = PrescribedDynamicWorld(
        engine.config["max_dynamic_objects"],
        trajectory_duration_s=14.0,
        tensor_args=engine.tensor_args,
        fused_reduction_enabled=True,
        shape_grouping_enabled=True,
    )
    with np.load(case_dir / "world.npz", allow_pickle=False) as arrays:
        world.load_forecast(**{key: arrays[key] for key in ("times", "positions", "shapes", "sizes")})
    return world


def run_throw(engine, request, world, output):
    _atomic_write_json(output / "request.json", request)
    try:
        artifacts = engine.plan(request, oracle_world=world)
    except NoValidTrajectoryError as exc:
        result = dict(status="no_valid_trajectory", reason=str(exc), **engine.last_plan_diagnostics)
    else:
        result = artifacts.result_payload
        _atomic_write_npz(output / "trajectory.npz", compressed=True, **artifacts.trajectory_arrays)
    _atomic_write_json(output / "result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-checkpoint", required=True, type=Path)
    parser.add_argument("--case-dir", required=True, type=Path, help="oracle case with request.json and world.npz")
    parser.add_argument(
        "--throw", required=True, type=Path, help="JSON with a release target, landing target, or throwing regions"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--candidates", type=int, help="default: 100 for throwing, 32 otherwise")
    parser.add_argument(
        "--compare", action="store_true", help="repeat with zero throw objective weight and the same seed"
    )
    args = parser.parse_args(argv)
    if args.candidates is not None and args.candidates < 1:
        parser.error("--candidates must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("--output-dir must be empty")

    from mpd.inference.jointdual_throw import ThrowGoal

    request = json.loads((args.case_dir / "request.json").read_text())
    throw = json.loads(args.throw.read_text())
    goal_spec = ThrowGoal.from_request(throw)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    engine = build_throw_engine(
        args.joint_checkpoint,
        request["scene_id"],
        args.candidates or (100 if goal_spec.mode == "throwing" else 32),
        args.device,
        args.output_dir / "config.yaml",
    )
    world = load_throw_world(engine, args.case_dir)
    runs = {"guided": throw}
    if args.compare:
        if goal_spec.mode in ("landing", "throwing"):
            runs["without_landing_cost"] = dict(throw, landing_weight=0.0)
        else:
            runs["without_release_cost"] = dict(throw, position_weight=0.0, velocity_weight=0.0)
    outcomes = {}
    for name, goal in runs.items():
        output = args.output_dir / name
        output.mkdir()
        trial = dict(request, throw=goal)
        result = run_throw(engine, trial, world, output)
        outcomes[name] = dict(status=result["status"], **result.get("throw", {}))
    _atomic_write_json(args.output_dir / "summary.json", outcomes)
    print(json.dumps(outcomes, indent=2))
    return 0 if outcomes["guided"]["status"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
