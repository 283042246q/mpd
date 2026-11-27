"""Paired endpoint-reaching benchmark on families held out of both Warehouse priors."""
import argparse
from collections import defaultdict
import json
from math import ceil
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from dotmap import DotMap

from mpd.datasets.normalization import LimitsNormalizer
from mpd.datasets.warehouse_event_dataset import WarehouseEventDataset
from mpd.inference.cost_guides import CostGuideManagerParametricTrajectory
from mpd.inference.dense_trajectory_validator import DenseTrajectoryValidator
from mpd.joint_training.warehouse_event import dataset_identity
from mpd.models.diffusion_models.jointdual_residual import load_prior
from mpd.models.diffusion_models.warehouse_event import build_event_spatial
from mpd.parametric_trajectory.trajectory_bspline import ParametricTrajectoryBspline
from torch_robotics.environments.env_warehouse import EnvWarehouse
from torch_robotics.robots.robot_panda import RobotPanda
from torch_robotics.tasks.tasks import PlanningTask


CONFIG = Path("scripts/inference/cfgs/config_EnvWarehouse-RobotPanda-config_file_v01_00.yaml")


def shared_test_rows(data, split_dir):
    val = np.asarray(torch.load(split_dir / "val_subset_indices.pt", map_location="cpu"))
    train = np.asarray(torch.load(split_dir / "train_subset_indices.pt", map_location="cpu"))
    rows = np.intersect1d(data.indices, val)
    rows = rows[np.isin(rows ^ 1, rows) & ~np.isin(rows // 2, train // 2)]
    if not len(rows):
        raise ValueError("no mutually held-out trajectory families")
    return rows


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["model"], row["mode"]].append(row)
    report = {}
    for (model, mode), rows in groups.items():
        by_task = defaultdict(list)
        for r in rows:
            by_task[r["source_row"]].append(r)
        report[f"{model}/{mode}"] = dict(
            tasks=len(by_task), candidates=len(rows),
            successful_tasks=sum(any(r["success"] for r in batch) for batch in by_task.values()),
            successful_candidates=sum(r["success"] for r in rows),
            median_sampling_s=float(np.median([batch[0]["batch_sampling_s"] for batch in by_task.values()])),
            pose_pass=sum(r["pose_ok"] for r in rows), valid_path=sum(r["valid_path"] for r in rows),
            collision_free=sum(r["collision_free"] for r in rows),
            median_position_cm=float(np.median([r["position_cm"] for r in rows])),
            median_rotation_deg=float(np.median([r["rotation_deg"] for r in rows])))
    return report


def evaluate(task, validator, physical, target, n_dense):
    dense = validator.validate(control_points=physical, num_points=n_dense)
    pose = task.robot.get_EE_pose(dense.q_position[:, -1])
    pos = (pose[:, :3, 3] - target[:3, 3]).norm(dim=-1) * 100
    trace = (pose[:, :3, :3] * target[:3, :3]).sum(dim=(-2, -1))
    angle = torch.rad2deg(torch.acos(((trace - 1) / 2).clamp(-1, 1)))
    pose_ok = (pos <= 1.5) & (angle <= 1.5)
    valid = dense.trajectory_valid_mask
    clear = ~(dense.environment_collision_mask | dense.self_collision_mask).any(-1)
    values = dict(position_cm=pos, rotation_deg=angle, pose_ok=pose_ok, valid_path=valid,
                  collision_free=clear, success=valid & pose_ok,
                  env_clearance_m=dense.minimum_environment_clearance,
                  self_clearance_m=dense.minimum_self_clearance)
    columns = {name: value.tolist() for name, value in values.items()}
    return [dict((k, col[i]) for k, col in columns.items()) for i in range(len(pos))]


@torch.no_grad()
def run(args):
    config = yaml.safe_load(CONFIG.read_text())
    data = WarehouseEventDataset(args.dataset, "static", "test")
    rows = np.random.default_rng(args.seed).permutation(shared_test_rows(data, Path(config["model_dir_ddpm_bspline"])))
    if args.tasks:
        rows = rows[:args.tasks]
    ema = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if (ema["version"] != "warehouse_event_static_v1" or ema["step"] != 850000 or
            ema["dataset_identity"] != dataset_identity("static", data.manifest)):
        raise ValueError("expected the matching 850k static-event checkpoint")
    new = build_event_spatial()
    new.load_state_dict(ema["ema"])
    bundle, digest = load_prior(args.legacy, data.manifest["prior_sha256"])
    old = bundle["model"]
    if not torch.equal(old.alphas_cumprod, new.alphas_cumprod):
        raise ValueError("diffusion schedules differ")
    models = {name: model.to(args.device).eval() for name, model in (("original", old), ("event850k", new))}
    ta = dict(device=args.device, dtype=torch.float32)
    def normalizer(key):
        stats = bundle["normalization"][key]
        center, scale = [torch.tensor(stats[k], **ta) for k in ("mean", "std")]
        return LimitsNormalizer(torch.stack((center - scale, center + scale)))
    qs, ee, cps = map(normalizer, ("qs", "ee_goal_position", "control_points"))
    coordinates = SimpleNamespace(context_ee_goal_pose=True, unnormalize_control_points=cps.unnormalize,
                                  grad_unnormalized_wrt_control_points_normalized=cps.grad_x_wrt_x_normalized)
    env = EnvWarehouse(precompute_sdf_obj_fixed=False, precompute_sdf_obj_extra=False, tensor_args=ta)
    robot = RobotPanda(tensor_args=ta)
    traj = ParametricTrajectoryBspline(n_control_points=21, remove_outer_control_points=True,
                                       keep_last_control_point=True, num_T_pts=config["num_T_pts"],
                                       trajectory_duration=config["trajectory_duration"], tensor_args=ta)
    source_config = yaml.safe_load(Path(data.manifest["static"]["hdf5"]).with_name("args.yaml").read_text())
    margin = source_config["min_distance_robot_env"]
    task = PlanningTask(parametric_trajectory=traj, robot=robot, env=env,
                        min_distance_robot_env=margin, obstacle_cutoff_margin=margin + config["obstacle_cutoff_margin_extra"],
                        tensor_args=ta)
    validator = DenseTrajectoryValidator(task, dict(chunking=dict(enabled=True)))
    ddim = dict(config["ddim"])
    ddim["t_start_guide"] = ceil(ddim.pop("t_start_guide_steps_fraction") * ddim["ddim_sampling_timesteps"])
    records = []
    for i, row in enumerate(rows):
        item = data[np.searchsorted(data.indices, row)]
        start = item["q_start"].to(**ta)
        target = robot.get_EE_pose(item["p"][-1].to(**ta))[0]
        # EE-goal mode predicts the last joint control; supply no demonstrated goal joints.
        task.set_q_pos_start_goal(start, start)
        task.set_ee_pose_goal(target)
        def repeat(x):
            return x.reshape(1, -1).repeat(args.candidates, 1)
        q = repeat(qs.normalize(start))
        pos, rot = repeat(ee.normalize(target[:3, 3])), repeat(target[:3, :3])
        conditions = dict(original=dict(qs_normalized=q, ee_goal_position_normalized=pos,
                                        ee_goal_orientation_normalized=rot),
                          event850k=dict(q_start=q, event_position=pos, event_rotation=rot,
                                         event_phase=torch.ones_like(q[:, :1])))
        for name, model in models.items():
            for mode in args.modes:
                guide = None
                if mode == "guided":
                    guide = CostGuideManagerParametricTrajectory(task, coordinates, DotMap(config), tensor_args=ta)
                torch.manual_seed(args.seed + int(row))
                if torch.device(args.device).type == "cuda":
                    torch.cuda.synchronize(args.device)
                before = perf_counter()
                p, = model.ddim_sample_loop((args.candidates, 16, 7), {}, context_d=conditions[name],
                                            guide=guide, **ddim)
                if torch.device(args.device).type == "cuda":
                    torch.cuda.synchronize(args.device)
                elapsed = perf_counter() - before
                metrics = evaluate(task, validator, cps.unnormalize(p), target, args.dense_points)
                for j, result in enumerate(metrics):
                    records.append(dict(model=name, mode=mode, source_row=int(row), family=int(row)//2,
                                        candidate=j, batch_sampling_s=elapsed, **result))
        print(f"{i+1}/{len(rows)} row={row}", flush=True)
    report = dict(settings={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                  legacy_sha256=digest, event_step=ema["step"], source_rows=rows.tolist(),
                  summary=summarize(records), candidates=records)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("logs/warehouse-event-static/old/850000step.pt"))
    parser.add_argument("--legacy", type=Path, default=Path("data_trained_models/jointdual_frozen_spatial_prior.pt"))
    parser.add_argument("--dataset", type=Path, default=Path("logs/warehouse-event-data/v1"))
    parser.add_argument("--output", type=Path, default=Path("benchmark_results/warehouse_static_850k/results.json"))
    parser.add_argument("--tasks", type=int, help="limit directed tasks (default: entire mutually held-out set)")
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--dense-points", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--modes", choices=("prior", "guided"), nargs="+", default=["prior", "guided"])
    args = parser.parse_args()
    if (args.tasks is not None and args.tasks < 1) or min(args.candidates, args.threads) <= 0 or args.dense_points < 2:
        parser.error("counts must be positive and dense-points at least two")
    torch.set_num_threads(args.threads)
    run(args)


if __name__ == "__main__":
    main()
