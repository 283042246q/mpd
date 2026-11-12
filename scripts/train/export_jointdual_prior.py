"""Export a trusted legacy MPD model and its actual dataset normalization.

Loads data/model on CPU; never calls a denoiser, planner, or training loop.
"""
import argparse
import hashlib
from pathlib import Path

import torch
import yaml

from mpd.datasets.normalization import LimitsNormalizer
from mpd.datasets.spacetime_schema import load_panda_robot_bundle
from mpd.models.diffusion_models.jointdual_residual import PRIOR_VERSION, validate_prior
from mpd.timing_training.trainer import _atomic_torch_save
from mpd.utils.loaders import get_planning_task_and_dataset


def export_prior(model_dir, checkpoint, output):
    model_dir, checkpoint, output = map(Path, (model_dir, checkpoint, output))
    if output.exists():
        raise FileExistsError(output)
    args = yaml.safe_load((model_dir / "args.yaml").read_text())
    if (not args.get("context_qs") or not args.get("context_ee_goal_pose") or
            args.get("bspline_degree", 5) != 5 or
            not args.get("bspline_zero_vel_at_start_and_goal", True) or
            not args.get("bspline_zero_acc_at_start_and_goal", True)):
        raise ValueError("Route B requires Panda EE-goal, degree-5 rest-to-rest prior")
    # This must be the full serialized module, not a *_state_dict.pth file.
    model = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(model, torch.nn.Module):
        raise ValueError("supply the full legacy model .pth, not a state_dict")
    model = model.cpu().eval().requires_grad_(False)
    # Saved DataParallel device_ids do not follow .to(cpu)/.to(cuda:N).
    # Preserve the underlying denoiser/context, without stale device routing.
    if isinstance(model.model, torch.nn.DataParallel):
        model.model = model.model.module
    if isinstance(model.context_model, torch.nn.DataParallel):
        model.context_model = model.context_model.module
    options = dict(args, model_dir=str(model_dir), tensor_args=dict(device="cpu", dtype=torch.float32),
                   save_indices=False, load_indices=False, preload_data_to_device=False,
                   dataloader_num_workers=0)
    task, train, _, _, _ = get_planning_task_and_dataset(**options)
    if task.robot.__class__.__name__ != "RobotPanda":
        raise ValueError("Route B v1 supports RobotPanda only")
    dataset = train.dataset
    layout = dict(free_points=int(dataset.dataset_shape[1]), full_points=int(task.parametric_trajectory.bspline.n_pts),
                  degree=int(task.parametric_trajectory.bspline.d), dof=int(dataset.dataset_shape[2]))
    normalization = {}
    for key in ("control_points", "qs", "ee_goal_position"):
        normalizer = dataset.normalizer.normalizers[key]
        if not isinstance(normalizer, LimitsNormalizer):
            raise ValueError("Route B exporter requires legacy affine limits normalization")
        normalization[key] = dict(mean=((normalizer.mins+normalizer.maxs)/2).tolist(),
                                  std=((normalizer.maxs-normalizer.mins)/2).tolist())
    bundle = dict(robot_hashes=load_panda_robot_bundle(Path(__file__).resolve().parents[2]).hashes,
                  version=PRIOR_VERSION, model=model, normalization=normalization, layout=layout,
                  source_checkpoint=str(checkpoint.resolve()),
                  source_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  source_args=args,
                  alpha_sha256=hashlib.sha256(model.alphas_cumprod.cpu().numpy().tobytes()).hexdigest())
    validate_prior(bundle)
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_torch_save(bundle, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(export_prior(args.model_dir, args.checkpoint, args.output))


if __name__ == "__main__":
    main()
