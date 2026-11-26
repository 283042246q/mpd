"""Prepare read-only Warehouse via-point training data and inspect real batches."""

import argparse
import json
from pathlib import Path
import tempfile
import shutil

import h5py
import numpy as np
import torch

from mpd.datasets.spacetime_schema import load_panda_robot_bundle
from mpd.datasets.utils import CPU_Unpickler
from mpd.datasets.warehouse_event_dataset import REPO, SPLITS, VERSION, TIMED_VERSION, TIME_FRACTION, make_event_loader
from mpd.datasets.warehouse_joint_cache import cache_contract, _read_manifest
from mpd.datasets.warehouse_joint_dataset import atomic_json, identity, load_snapshot
from mpd.models.diffusion_models.jointdual_residual import load_prior


STATIC = REPO / "data_trajectories/EnvWarehouse-RobotPanda-config_file_v01-joint_joint-one-RRTConnect"
STATIC_H5 = STATIC / "dataset_merged_doubled.hdf5"
STATIC_CACHE = (
    STATIC / "dataset_merged_doubled_reload-ntasks_-1--bspline-degree_5-n_pts_21-zero_vel_True-zero_acc_True.pickle"
)
MULTIWORLD = REPO / "data_trajectories_spacetime/jointdual-multiworld-snapshot.json"
PRIOR = REPO / "data_trained_models/jointdual_frozen_spatial_prior.pt"


def _stamp(path):
    stat = path.stat()
    return dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def _static_source(hdf5_path, cache_path, snapshot, staging):
    with h5py.File(hdf5_path, "r") as source:
        count, points, dof = source["sol_path"].shape
        task_ids = source["task_id"][:]
    if count < 2 or count % 2 or dof != 7 or points < 3 or task_ids.shape != (count,):
        raise ValueError("expected the doubled Warehouse Panda source HDF5")
    stat = _stamp(hdf5_path)
    namespace = identity(dict(source_size=stat["size"], source_mtime_ns=stat["mtime_ns"], source_group_size=2))
    with cache_path.open("rb") as handle:
        cached = CPU_Unpickler(handle).load()
    mapping, fields = cached["map_control_points_id_to_task_id"], cached["fields"]
    if len(mapping) != count or any(mapping.get(i) != task_id for i, task_id in enumerate(task_ids)):
        raise ValueError("static MPD cache does not align to all original HDF5 rows")
    p, q_start, q_goal = (np.asarray(fields[key], dtype=np.float32) for key in ("control_points", "q_start", "q_goal"))
    if p.shape != (count, 16, 7) or q_start.shape != (count, 7) or q_goal.shape != (count, 7):
        raise ValueError("static cache must contain P16/P21 Panda motions and boundary states")
    if not all(np.isfinite(array).all() for array in (p, q_start, q_goal)) or not np.allclose(p[:, -1], q_goal):
        raise ValueError("invalid static controls or final joint position")

    # Same hashing and buckets as the Multiworld generator, including families
    # without a successful dynamic world in the current snapshot.
    buckets = np.fromiter((int(identity(family)[:8], 16) % 100 for family in range(count // 2)), np.uint8)
    splits = np.where(buckets < 80, 0, np.where(buckets < 90, 1, 2)).astype(np.uint8)
    for entry in snapshot["entries"]:
        prefix, index = entry["family"].rsplit(":", 1)
        family = int(index)
        if prefix != namespace or not 0 <= family < len(splits) or SPLITS[splits[family]] != entry["split"]:
            raise ValueError("static source identity or family split differs from the Multiworld snapshot")

    motion = np.lib.format.open_memmap(staging / "static_motion.npy", mode="w+", dtype=np.float32, shape=(count, 17, 7))
    motion[:, 0] = q_start
    motion[:, 1:] = p
    motion.flush()
    np.save(staging / "static_family_split.npy", splits, allow_pickle=False)
    return dict(
        hdf5=str(hdf5_path),
        legacy_cache=str(cache_path),
        namespace=namespace,
        count=count,
        split_counts={split: int(2 * (splits == i).sum()) for i, split in enumerate(SPLITS)},
    )


def prepare(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    paths = {key: getattr(args, key).resolve() for key in ("static_hdf5", "static_cache", "snapshot", "prior")}
    if any(p.parent == output or p.parent in output.parents for p in paths.values()):
        raise ValueError("choose an output directory outside the source dataset and prior directories")
    stamps = {key: _stamp(path) for key, path in paths.items()}
    snapshot = load_snapshot(paths["snapshot"])
    prior, prior_sha256 = load_prior(paths["prior"])
    robot = load_panda_robot_bundle(REPO)
    if robot.hashes != snapshot["robot_hashes"] or robot.hashes != prior["robot_hashes"]:
        raise ValueError("snapshot, spatial prior and current Panda assets disagree")

    tensor_cache = (
        args.tensor_cache.resolve()
        if args.tensor_cache is not None
        else (paths["snapshot"].parent / ".jointdual_tensor_cache" / identity(cache_contract(snapshot)))
    )
    if tensor_cache.is_dir() or args.tensor_cache is not None:
        _read_manifest(tensor_cache, snapshot)
    else:
        tensor_cache = None

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".warehouse-events-", dir=output.parent) as tmp:
        staging = Path(tmp) / "dataset"
        staging.mkdir()
        static = _static_source(paths["static_hdf5"], paths["static_cache"], snapshot, staging)
        if any(_stamp(path) != stamps[key] for key, path in paths.items()):
            raise ValueError("an input changed during data preparation")
        multiworld = dict(
            snapshot=str(paths["snapshot"]),
            snapshot_identity=snapshot["identity"],
            tensor_cache=str(tensor_cache) if tensor_cache is not None else None,
            split_counts=snapshot["split_counts"],
        )
        manifest = dict(
            version=VERSION,
            frame=robot.base_link,
            reference_link=robot.ee_link,
            robot_hashes=robot.hashes,
            layout=prior["layout"],
            prior_normalization=prior["normalization"],
            prior_sha256=prior_sha256,
            z_normalization=snapshot["normalization"]["tau_r"],
            static=static,
            multiworld=multiworld,
        )
        manifest["identity"] = identity(manifest)
        atomic_json(staging / "manifest.json", manifest)
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    print(
        json.dumps(
            dict(
                path=str(output),
                static=static["split_counts"],
                multiworld=multiworld["split_counts"],
                multiworld_tensor_cache=multiworld["tensor_cache"],
            ),
            indent=2,
        )
    )


def relabel_time(args):
    """Fit the timed JD condition on a reproducible full family-balanced training epoch."""
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    loader = make_event_loader(args.dataset, "multiworld", "train", batch_size=128, seed=args.seed)
    manifest = dict(loader.dataset.manifest)
    if manifest["version"] != VERSION:
        raise ValueError("relabel-time expects the original v1 event dataset")
    count = interior_count = 0
    time_sum = time_square = linear_square = angular_square = 0.
    for batch in loader:
        interior = ~batch["spatial_condition"]["event_is_terminal"].flatten()
        twist = batch["labels"]["event_twist"][interior].double()
        times = batch["labels"]["event_time_s"].double().log1p()
        count += times.numel()
        interior_count += len(twist)
        linear_square += twist[:, :3].square().sum().item()
        angular_square += twist[:, 3:].square().sum().item()
        time_sum += times.sum().item()
        time_square += times.square().sum().item()
    mean = time_sum / count
    stats = dict(linear_rms=float(np.sqrt(linear_square / (3 * interior_count))),
                 angular_rms=float(np.sqrt(angular_square / (3 * interior_count))),
                 log_time_mean=mean, log_time_std=float(np.sqrt(time_square / count - mean**2)))
    if not all(np.isfinite(list(stats.values()))) or min(stats[k] for k in
            ("linear_rms", "angular_rms", "log_time_std")) <= 0:
        raise ValueError("invalid Multiworld training normalization")
    manifest.update(version=TIMED_VERSION, event_normalization=stats, time_fraction=TIME_FRACTION,
                    calibration=dict(split="train", seed=args.seed, events=count, interior=interior_count))
    manifest["identity"] = identity(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "dataset"
        staging.mkdir()
        for name in ("static_motion.npy", "static_family_split.npy"):
            shutil.copyfile(args.dataset / name, staging / name)
        atomic_json(staging / "manifest.json", manifest)
        staging.rename(output)
    print(json.dumps(dict(output=str(output), normalization=stats, **manifest["calibration"]), indent=2))


def inspect(args):
    summaries = {}
    for source in ("static", "multiworld"):
        loader = make_event_loader(
            args.dataset, source, args.split, batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed
        )
        count = terminal = timed_count = 0
        shapes = None
        for step, batch in enumerate(loader):
            c = batch["spatial_condition"]
            labels = batch["labels"]
            n = len(batch["p"])
            is_terminal = c["event_is_terminal"][:, 0]
            if not torch.allclose(labels["q_event"][is_terminal], labels["q_end"][is_terminal], atol=1e-6):
                raise ValueError("terminal event does not equal the generated endpoint")
            if source == "multiworld":
                event_time, duration = labels["event_time_s"], labels["duration_s"]
                if not ((event_time > 0) & (event_time <= duration)).all():
                    raise ValueError("event times are outside the decoded physical trajectory")
                joint = batch["joint_condition"]
                if "has_time" in joint:
                    given = joint["has_time"].bool()
                    timed_count += int(given.sum())
                    if joint["event_time"][~given].count_nonzero():
                        raise ValueError("masked event time must be zero")
                if labels["event_twist"][is_terminal].count_nonzero():
                    raise ValueError("terminal events must have zero physical twist")
            if not all(torch.isfinite(value).all() for value in labels.values()):
                raise ValueError("nonfinite Warehouse event label")
            count += n
            terminal += is_terminal.sum().item()
            shapes = dict(p=list(batch["p"].shape), event_pose=list(labels["event_pose"].shape))
            if "z" in batch:
                shapes.update(z=list(batch["z"].shape), event_twist=list(labels["event_twist"].shape))
            if step + 1 == args.batches:
                break
        if not count:
            raise ValueError(f"no samples in {source}/{args.split}")
        summaries[source] = dict(samples=count, terminal=terminal, interior=count - terminal, batch_shapes=shapes)
        if source == "multiworld" and loader.dataset.timed:
            summaries[source].update(time_given=timed_count, time_free=count - timed_count)
    print(json.dumps(summaries, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    build = commands.add_parser("prepare", help="publish an independent event dataset directory")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--static-hdf5", type=Path, default=STATIC_H5)
    build.add_argument("--static-cache", type=Path, default=STATIC_CACHE)
    build.add_argument("--snapshot", type=Path, default=MULTIWORLD)
    build.add_argument("--prior", type=Path, default=PRIOR)
    build.add_argument("--tensor-cache", type=Path)
    build.set_defaults(run=prepare)
    timed = commands.add_parser("relabel-time", help="prepare the v2 Multiworld timed-event view from v1")
    timed.add_argument("--dataset", type=Path, required=True)
    timed.add_argument("--output", type=Path, required=True)
    timed.add_argument("--seed", type=int, default=42)
    timed.set_defaults(run=relabel_time)
    check = commands.add_parser("inspect", help="extract and check events from real batches")
    check.add_argument("--dataset", type=Path, required=True)
    check.add_argument("--split", choices=SPLITS, default="train")
    check.add_argument("--batch-size", type=int, default=16)
    check.add_argument("--batches", type=int, default=2)
    check.add_argument("--num-workers", type=int, default=0)
    check.add_argument("--seed", type=int, default=0)
    check.set_defaults(run=inspect)
    args = parser.parse_args(argv)
    if args.run is inspect and args.batches < 1:
        parser.error("--batches must be positive")
    args.run(args)


if __name__ == "__main__":
    main()
