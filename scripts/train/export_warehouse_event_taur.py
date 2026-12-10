"""Refit 10/16-D tau_r targets for Warehouse viapoint data and mixed banks."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

from mpd.datasets.spacetime_schema import load_panda_robot_bundle, sha256_file
from mpd.datasets.warehouse_event_bank import WarehouseEventBank
from mpd.datasets.warehouse_event_dataset import (
    SPLITS, TIMED_VERSION, WarehouseEventCollator, WarehouseEventDataset, read_event_manifest,
)
from mpd.datasets.warehouse_joint_dataset import atomic_json, identity
from mpd.models.diffusion_models.warehouse_event import joint_event_task
from mpd.parametric_trajectory.joint_timing_codec import CODEC_CONTRACT, JointTimingCodec
from mpd.parametric_trajectory.normalized_timing import NormalizedTimingSplineNumpy
from mpd.parametric_trajectory.tau_r_dimension import refinement_matrix, tau_r_knots
from scripts.spacetime_data.build_warehouse_event_bank import (
    EVENT_META, MIN_MOVING_SPEED, RANDOM, SPEED_HIGH, SPEED_LOW, BankBuilder,
)


REPO = Path(__file__).resolve().parents[2]
DURATION_MAX = CODEC_CONTRACT["duration_max"]
LOGIT_CLIP = 1e-3


def batches(count, size):
    for start in range(0, count, size):
        yield slice(start, min(count, start + size))


def dense_reference(entries, phase_grid):
    """Read the pre-tau_r 2049-point clock, in the exact frozen split order."""
    previous_file = None
    with ExitStack() as files:
        for entry in entries:
            if entry["file"] != previous_file:
                files.close()
                previous_file = entry["file"]
                shard = files.enter_context(h5py.File(previous_file, "r"))
            group = shard[entry["group"]]
            if "timing/reference_time" not in group or "timing/reference_phase" not in group:
                yield None
                continue
            phase = group["timing/reference_phase"][:]
            time = group["timing/reference_time"][:]
            if (phase.ndim != 1 or time.shape != phase.shape or len(phase) < 2
                    or phase[0] != 0 or phase[-1] != 1 or not np.all(np.diff(phase) > 0)
                    or not np.isfinite(time).all() or not np.all(np.diff(time) > 0)):
                raise ValueError(f"invalid dense clock in {previous_file}:{entry['group']}")
            yield time if np.array_equal(phase, phase_grid) else np.interp(phase_grid, phase, time)


def minimum_duration(codec, spatial, raw):
    return codec.prepare(spatial["p"], raw, spatial=spatial)["tmin"]


def fit_batch(codec, timing, spatial, reference, legacy):
    """Use dense-clock fits wherever available and retain feasible source clocks."""
    targets = legacy.clone()
    minima = legacy.new_empty(len(legacy))
    available = [i for i, curve in enumerate(reference) if curve is not None]
    missing = [i for i, curve in enumerate(reference) if curve is None]
    if missing:
        selected = {key: value[missing] for key, value in spatial.items()}
        minima[missing] = minimum_duration(codec, selected, legacy[missing])
    clipped_count = adjusted_count = 0
    if available:
        curves = np.stack([reference[i] for i in available])
        requested = targets.new_tensor(curves[:, -1] - curves[:, 0])
        source = legacy[available]
        selected = {key: value[available] for key, value in spatial.items()}
        fit = source.clone()
        fit[:, 1:] = fit.new_tensor(timing.fit_shape_batch(curves))
        candidate = fit
        fit_minima = minimum_duration(codec, selected, candidate)
        infeasible = ~torch.isfinite(fit_minima) | (fit_minima >= DURATION_MAX - 1e-8)
        adjusted_count = int(infeasible.sum())
        # Rare fits with no legal duration are backed off toward the feasible
        # source shape, using the largest tested share of the dense fit.
        for weight in (.5, .25, .125, .0625, 0.):
            if not infeasible.any():
                break
            candidate = candidate.clone()
            candidate[infeasible] = torch.lerp(source[infeasible], fit[infeasible], weight)
            retry = {key: value[infeasible] for key, value in selected.items()}
            fit_minima[infeasible] = minimum_duration(codec, retry, candidate[infeasible])
            infeasible = ~torch.isfinite(fit_minima) | (fit_minima >= DURATION_MAX - 1e-8)
        if infeasible.any():
            raise ValueError("source path has no feasible duration in [2, 14] seconds")
        fraction = (requested - fit_minima) / (DURATION_MAX - fit_minima)
        bounded = fraction.clamp(LOGIT_CLIP, 1. - LOGIT_CLIP)
        clipped_count = int((fraction != bounded).sum())
        candidate[:, 0] = torch.logit(bounded)
        targets[available], minima[available] = candidate, fit_minima
    if not torch.isfinite(targets).all() or not torch.all(minima < DURATION_MAX):
        raise ValueError("invalid refitted timing target or empty duration interval")
    counts = np.array([len(available), len(missing), adjusted_count, clipped_count])
    return targets.cpu().numpy(), minima.cpu().numpy(), counts


def export_split(dataset, staging, split, codec, timing, legacy_norm, matrix, batch_size):
    count, dim = len(dataset), matrix.shape[0]
    raw = np.lib.format.open_memmap(staging / f".{split}_raw.npy", mode="w+", dtype=np.float64, shape=(count, dim))
    minima = np.lib.format.open_memmap(staging / f"{split}_tmin.npy", mode="w+", dtype=np.float64, shape=(count,))
    totals = np.zeros(4, dtype=np.int64)
    with ExitStack() as stack:
        curves = dense_reference(dataset._dynamic.entries, timing.phase)
        stack.callback(curves.close)
        for part in batches(count, batch_size):
            rows = [dataset._dynamic[i] for i in range(part.start, part.stop)]
            p = torch.stack([row["p"] for row in rows]).to(codec.phase)
            q0 = torch.stack([row["task"][:7] for row in rows]).to(codec.phase)
            z = np.stack([row["z"].numpy() for row in rows]).astype(np.float64)
            original = z * legacy_norm["std"] + legacy_norm["mean"]
            path = codec.full_path(p, q0 * codec.q_std + codec.q_mean)
            reference = [next(curves) for _ in rows]
            values, tmin, counts = fit_batch(codec, timing, codec.prepare_spatial(path), reference,
                                             codec.phase.new_tensor(original @ matrix.T))
            raw[part], minima[part] = values, tmin
            totals += counts
    raw.flush()
    minima.flush()
    names = ("dense_refit", "without_reference_nested", "horizon_backoff", "duration_logit_clipped")
    report = dict(zip(names, map(int, totals)))
    print(f"tau_r{dim} {split}: {report}", flush=True)
    return raw, report


def export_mixed(bank, train, staging, raw_norm, batch_size, matrix):
    events = np.load(bank.root / "events.npy", mmap_mode="r", allow_pickle=False)
    shape = (bank.banks, bank.families)
    if (events.shape != shape or events.dtype != EVENT_META
            or (bank.root / "events.npy").stat().st_size != bank.metadata["files"]["events.npy"]["size"]):
        raise ValueError("invalid mixed event metadata")
    base_z = np.load(bank.root / "z.npy", mmap_mode="r", allow_pickle=False)
    base_task = np.load(bank.root / "task.npy", mmap_mode="r", allow_pickle=False)
    train_z = np.load(staging / "train.npy", mmap_mode="c", allow_pickle=False)
    minima = np.load(staging / "train_tmin.npy", mmap_mode="c", allow_pickle=False)
    norm = bank.manifest["z_normalization"]
    output = np.lib.format.open_memmap(staging / "mixed.npy", mode="w+", dtype=np.float32,
                                       shape=(*shape, matrix.shape[0]))
    task = np.lib.format.open_memmap(staging / "mixed_task.npy", mode="w+", dtype=np.float32,
                                     shape=base_task.shape)
    labeler = WarehouseEventCollator(train)
    labeler.dynamic_normalization = dict(labeler.dynamic_normalization, tau_r=raw_norm)
    original_rows = retimed_rows = pool_changes = 0
    for slot in range(bank.banks):
        task[slot] = base_task[slot]
        original = events[slot]["variant"] < 0
        old = ~original
        old_raw = np.asarray(base_z[slot, old], dtype=np.float64) * norm["std"] + norm["mean"]
        output[slot, old] = (old_raw @ matrix.T - raw_norm["mean"]) / raw_norm["std"]
        original_indices = np.flatnonzero(original)
        retimed_rows += int(old.sum())
        original_rows += len(original_indices)
        for part in batches(len(original_indices), batch_size):
            rows = original_indices[part]
            records = events[slot, rows]
            indices = records["sample"]
            if np.any(indices < 0) or np.any(indices >= len(train)):
                raise ValueError("mixed event refers to an invalid train sample")
            z = train_z[indices]
            output[slot, rows] = z
            samples = [
                dict(train[int(index), float(phase), bool(has_time)],
                     z=torch.from_numpy(target), timing_minimum_duration=torch.tensor(minima[index]))
                for index, phase, has_time, target in zip(indices, records["phase"], task[slot, rows, 27], z)
            ]
            batch = labeler(samples)
            packed = joint_event_task(batch["joint_condition"]).numpy()
            # Position, orientation, phase, mask and speed-pool assignments
            # stay fixed. Recompute velocity and time on the new timing curve.
            task[slot, rows, 20:27] = packed[:, 20:27]
            speed = BankBuilder.ball_speed(batch)
            pool = records["pool"]
            pool_changes += int(((speed < SPEED_LOW[pool]) | (speed >= SPEED_HIGH[pool])
                                 | ((pool == RANDOM) & (speed <= MIN_MOVING_SPEED))).sum())
    output.flush()
    task.flush()
    return dict(original_rows=original_rows, retimed_rows_nested=retimed_rows, changed_speed_band=pool_changes)


@torch.no_grad()
def export(dataset_root, bank_root, output, dim, batch_size, device):
    if output.exists():
        raise FileExistsError(output)
    source = read_event_manifest(dataset_root)
    if source["version"] != TIMED_VERSION or "tcp" in source or len(source["z_normalization"]["mean"]) != 6:
        raise ValueError("expected the original v2 panda_hand event dataset")
    bank = WarehouseEventBank(bank_root, source)
    datasets = {split: WarehouseEventDataset(dataset_root, "multiworld", split, use_event_cache=False)
                for split in SPLITS}
    normalization = dict(datasets["train"]._dynamic.normalization, tau_r=dict(mean=[0.] * dim, std=[1.] * dim))
    bundle = load_panda_robot_bundle(REPO)
    if bundle.hashes != source["robot_hashes"]:
        raise ValueError("Panda assets differ from the event dataset")
    codec = JointTimingCodec(normalization, "tau_r", bundle.dq_max, bundle.ddq_max).to(device)
    timing = NormalizedTimingSplineNumpy(num_control_points=dim + 2,
                                         num_phase_points=CODEC_CONTRACT["codec_grid_size"])
    matrix = refinement_matrix(dim)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".warehouse-taur-", dir=output.parent) as temporary:
        staging = Path(temporary) / "timing"
        staging.mkdir()
        stats, raw_norm = {}, None
        for split in SPLITS:
            dataset = datasets[split]
            raw, stats[split] = export_split(dataset, staging, split, codec, timing, source["z_normalization"],
                                             matrix, batch_size)
            if split == "train":
                raw_norm = dict(mean=raw.mean(axis=0).tolist(), std=np.maximum(raw.std(axis=0), 1e-6).tolist())
            normalized = np.lib.format.open_memmap(staging / f"{split}.npy", mode="w+", dtype=np.float32,
                                                   shape=raw.shape)
            for part in batches(len(dataset), batch_size):
                normalized[part] = (raw[part] - raw_norm["mean"]) / raw_norm["std"]
            normalized.flush()
            del raw
            (staging / f".{split}_raw.npy").unlink()
        stats["mixed"] = export_mixed(bank, datasets["train"], staging, raw_norm, batch_size, matrix)
        for dataset in datasets.values():
            dataset._dynamic.close()
        metadata = dict(version="warehouse_event_taur_v2", timing_dim=dim, knots=tau_r_knots(dim).tolist(),
                        normalization=raw_norm, source_event_identity=identity(source), source_bank_identity=bank.identity,
                        statistics=stats, files={p.name: dict(size=p.stat().st_size, sha256=sha256_file(p))
                                                 for p in staging.glob("*.npy")})
        atomic_json(staging / "manifest.json", dict(metadata, identity=identity(metadata)))
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    print(f"{output}: {stats['mixed']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("logs/warehouse-event-data")
    parser.add_argument("--dataset", type=Path, default=root / "v2")
    parser.add_argument("--mixed-bank", type=Path, default=root / "v2-mixed-v1")
    parser.add_argument("--output-root", type=Path, default=root)
    parser.add_argument("--timing-dim", type=int, nargs="+", choices=(10, 16), default=[10, 16])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cpu", help="device for computing duration bounds")
    args = parser.parse_args()
    if args.batch_size < 1 or len(set(args.timing_dim)) != len(args.timing_dim):
        parser.error("batch-size must be positive and dimensions distinct")
    torch.set_num_threads(4)
    for dim in args.timing_dim:
        export(args.dataset, args.mixed_bank, args.output_root / f"{args.dataset.name}-taur{dim}",
               dim, args.batch_size, args.device)


if __name__ == "__main__":
    main()
