"""Build a separate Warehouse Multiworld dataset of accepted local retiming events."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, closing
import fcntl
from inspect import getfile
import json
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from mpd.datasets.spacetime_schema import load_panda_robot_bundle, sha256_file
from mpd.datasets.warehouse_event_dataset import SPLITS, TIMED_VERSION, WarehouseEventDataset
from mpd.datasets.warehouse_joint_dataset import atomic_json, identity
from mpd.parametric_trajectory.joint_timing_codec import CODEC_CONTRACT
from scripts.spacetime_data import audit_warehouse_event_retiming as retiming
from scripts.spacetime_data.refit_warehouse_eegoal import read_forecast
from scripts.spacetime_data.warehouse_world import WarehouseCollision


SCHEMA = "warehouse_event_local_retiming_v1"
FACTORS = (1.25, 1.5, 2., 2.5)
WIDTHS = (.08, .15, .20, .30, .40, .50)
EVENT_FIELDS = (
    "phase", "width", "factor", "achieved_factor", "original_speed_m_s", "speed_m_s",
    "measured_lo", "measured_hi", "measured_width", "outside_speedup_fraction",
    "duration_s", "event_time_s", "time_after_event_s", "velocity_ratio", "acceleration_ratio",
)
EVENT_DTYPE = np.dtype([
    ("source_row", "<i4"), *[(name, "<f8") for name in EVENT_FIELDS],
    ("z_tau_r", "<f4", (6,)), ("clearance_m", "<f8", (3,)),
])
SOURCE_ARRAYS = {"p": (16, 7), "q_start": (7,), "source_goal": (12,), "z": (6,)}
COMBINATIONS = len(retiming.DEFAULT_PHASES) * len(FACTORS) * len(WIDTHS)


def check_assets(snapshot, robot_hashes):
    if snapshot["robot_hashes"] != robot_hashes:
        raise ValueError("snapshot robot differs from the installed Panda")
    for name, digest in snapshot["static_geometry_hashes"].items():
        path = retiming.REPO / "mpd/torch_robotics/torch_robotics/environments" / name
        if sha256_file(path) != digest:
            raise ValueError(f"static Warehouse geometry differs from snapshot: {name}")


def make_plan(args, dataset, robot_hashes):
    dynamic = dataset._dynamic
    spec = dataset.manifest["multiworld"]
    protected = [dataset.root, Path(spec["snapshot"]),
                 *[Path(entry["root"]) for entry in dynamic.snapshot["sources"]]]
    if spec["tensor_cache"]:
        protected.append(Path(spec["tensor_cache"]))
    output = args.output
    for path in protected:
        path = path.resolve()
        if output == path or output in path.parents or path in output.parents:
            raise ValueError(f"output must be a separate dataset directory, away from {path}")
    # The newly generated shards contain a normalized copy of each accepted
    # source path. Source world forecasts still use the immutable snapshot.
    recipe = {
        "phases": list(retiming.DEFAULT_PHASES), "factors": list(FACTORS), "widths": list(WIDTHS),
        "speed_band_m_s": None if args.all_speeds else list(args.speed_band),
        "joint_ratio_limit": args.limit_ratio, "collision_margin_m": args.margin,
        "max_collision_dt_s": .01, "measure_factor": 1.05, "tool_offset_m": [0., 0., .06],
        "min_pre_time_s": args.min_pre_time, "min_post_time_s": args.min_post_time,
        "require_original_obstacle_interaction": True, "collision_device_type": torch.device(args.device).type,
    }
    return dict(schema=SCHEMA, recipe=recipe, codec=CODEC_CONTRACT, robot_hashes=robot_hashes,
                source_event_root=str(dataset.root), source_event_identity=identity(dataset.manifest),
                source_snapshot=str(Path(spec["snapshot"]).resolve()), source_snapshot_identity=dynamic.snapshot["identity"],
                split_source_counts=spec["split_counts"], normalization=dynamic.normalization,
                prior_normalization=dataset.manifest["prior_normalization"],
                event_normalization=dataset.manifest["event_normalization"],
                paths_per_shard=args.paths_per_shard,
                clearance_channels=["static", "self", "dynamic"],
                code_sha256={path.name: sha256_file(path) for path in (
                    Path(__file__), Path(retiming.__file__),
                    Path(getfile(retiming.JointTimingCodec)), Path(getfile(WarehouseCollision)),
                )})


def create_audit(args, normalization, bundle):
    settings = SimpleNamespace(
        phases=retiming.DEFAULT_PHASES, factors=FACTORS, widths=WIDTHS, methods=("local",),
        speed_band=(0., np.inf) if args.all_speeds else tuple(args.speed_band),
        device=args.device, collision_chunk=args.collision_chunk, margin=args.margin,
        ball_offset=.06, measure_factor=1.05, limit_ratio=args.limit_ratio, collision_dt=.01,
        min_pre_time=args.min_pre_time, min_post_time=args.min_post_time, allow_noninteracting_worlds=False,
    )
    return retiming.RetimingAudit(settings, normalization, bundle)


def inspect_shard(path, plan_id, split, begin, end):
    with h5py.File(path, "r") as file:
        if (file.attrs["plan_id"], file.attrs["split"], file.attrs["begin"], file.attrs["end"]) != (
            plan_id, split, begin, end
        ):
            raise ValueError(f"shard does not match this build: {path}")
        statuses = json.loads(file.attrs["statuses"])
        counts = json.loads(file.attrs["accepted_by_phase"])
        sources, events = len(file["sources/sample_index"]), len(file["events"])
        if (file["events"].dtype != EVENT_DTYPE or statuses.get("accepted", 0) != events
                or sum(statuses.values()) != (end - begin) * COMBINATIONS
                or sum(counts.values()) != events
                or not 0 <= sources <= min(end - begin, events)):
            raise ValueError(f"invalid shard counts or dtype: {path}")
    return dict(file=f"{split}/{path.name}", source_range=[begin, end], accepted_sources=sources,
                events=events, statuses=statuses, accepted_by_phase=counts)


def store_shard(path, plan_id, split, begin, end, dataset, audit):
    sources, events = [], []
    statuses, phases = Counter(), Counter()
    source_path = None
    with ExitStack() as stack:
        for index in range(begin, end):
            entry = dataset._dynamic.entries[index]
            if entry["file"] != source_path:
                stack.close()
                source_path = entry["file"]
                source = stack.enter_context(h5py.File(source_path, "r"))
            forecast = read_forecast(source[entry["group"]])
            row = dataset[index]
            trials = audit.run_path(row, forecast)
            statuses.update(trial["status"] for trial in trials)
            accepted = [trial for trial in trials if trial["status"] == "accepted"]
            if not accepted:
                continue
            source_row = len(sources)
            sources.append((index, entry, len(forecast.shape), {key: row[key].numpy() for key in SOURCE_ARRAYS}))
            for trial in accepted:
                phases[str(trial["phase"])] += 1
                clearance = [float("inf") if value is None else value for value in trial["clearance_m"]]
                events.append((source_row, *(trial[key] for key in EVENT_FIELDS), trial["z_tau_r"], clearance))

    if sum(statuses.values()) != (end - begin) * COMBINATIONS:
        raise ValueError("incomplete local-retiming sweep in shard")
    # A committed shard always contains its own range and counts. A stopped
    # build can discard and recompute only the unpublished temporary shard.
    temporary = path.with_suffix(".h5.inprogress")
    if temporary.is_symlink():
        raise ValueError(f"temporary shard must not be a symlink: {temporary}")
    with h5py.File(temporary, "w") as file:
        file.attrs.update(plan_id=plan_id, split=split, begin=begin, end=end,
                          statuses=json.dumps(statuses), accepted_by_phase=json.dumps(phases))
        source_group = file.create_group("sources")
        source_group.create_dataset("sample_index", data=np.asarray([item[0] for item in sources], dtype=np.int64))
        source_group.create_dataset("obstacle_count", data=np.asarray([item[2] for item in sources], dtype=np.int16))
        for name in ("family", "sample_key"):
            values = np.asarray([item[1][name] for item in sources], dtype=h5py.string_dtype())
            source_group.create_dataset(name, data=values)
        compression = dict(compression="gzip", compression_opts=4, shuffle=True, fletcher32=True)
        for name, shape in SOURCE_ARRAYS.items():
            values = np.asarray([item[3][name] for item in sources], dtype=np.float32).reshape(-1, *shape)
            source_group.create_dataset(name, data=values, **(compression if len(values) else {}))
        file.create_dataset("events", data=np.asarray(events, dtype=EVENT_DTYPE),
                            **(compression if events else {}))
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return inspect_shard(path, plan_id, split, begin, end)


def summarize(shards):
    statuses, phases = Counter(), Counter()
    for shard in shards:
        statuses.update(shard["statuses"])
        phases.update(shard["accepted_by_phase"])
    return dict(processed_sources=sum(s["source_range"][1] - s["source_range"][0] for s in shards),
                accepted_sources=sum(s["accepted_sources"] for s in shards), events=sum(s["events"] for s in shards),
                statuses=dict(statuses), accepted_by_phase=dict(phases))


def build(args, datasets, plan, bundle):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan_id = identity(plan)
    manifest = dict(plan, identity=plan_id)
    for name in (".lock", "manifest.json", "manifest.json.tmp", "index.json", "index.json.tmp", *SPLITS):
        if (output / name).is_symlink():
            raise ValueError(f"output entry must not be a symlink: {output / name}")
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_file = output / "manifest.json"
        if manifest_file.exists():
            if json.loads(manifest_file.read_text()) != manifest:
                raise ValueError("destination belongs to a different build; choose a new directory")
        else:
            if any(path.name not in {".lock", "manifest.json.tmp"} for path in output.iterdir()):
                raise ValueError("choose a new empty dataset directory")
            atomic_json(manifest_file, manifest)
        all_shards = {}
        audit = None
        for split, dataset in datasets.items():
            split_dir = output / split
            split_dir.mkdir(exist_ok=True)
            shards = []
            accepted_events = 0
            for begin in range(0, len(dataset), args.paths_per_shard):
                end = min(begin + args.paths_per_shard, len(dataset))
                path = split_dir / f"shard-{begin:06d}-{end:06d}.h5"
                if path.exists():
                    shard = inspect_shard(path, plan_id, split, begin, end)
                else:
                    if audit is None:
                        audit = create_audit(args, dataset._dynamic.normalization, bundle)
                    shard = store_shard(path, plan_id, split, begin, end, dataset, audit)
                    print(f"{split} {end}/{len(dataset)} source paths; "
                          f"{accepted_events + shard['events']} accepted events", flush=True)
                shards.append(shard)
                accepted_events += shard["events"]
            all_shards[split] = shards
        atomic_json(output / "index.json", dict(schema=SCHEMA, manifest_identity=plan_id, splits=all_shards,
                                                summary={split: summarize(shards) for split, shards in all_shards.items()}))
    print(output / "index.json", flush=True)


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("logs/warehouse-event-data/v2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="collision device, e.g. cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--paths-per-shard", type=int, default=256)
    parser.add_argument("--collision-chunk", type=int, default=512)
    speed = parser.add_mutually_exclusive_group()
    speed.add_argument("--speed-band", type=float, nargs=2, default=(1., 2.), metavar=("LOW", "HIGH"))
    speed.add_argument("--all-speeds", action="store_true", help="keep valid variants outside the high-speed band too")
    parser.add_argument("--limit-ratio", type=float, default=.90)
    parser.add_argument("--margin", type=float, default=.005)
    parser.add_argument("--min-pre-time", type=float, default=0.)
    parser.add_argument("--min-post-time", type=float, default=0.)
    parser.add_argument("--plan-only", action="store_true", help="show full sweep size without opening a collision device")
    args = parser.parse_args()
    if min(args.cpu_threads, args.paths_per_shard, args.collision_chunk) < 1:
        parser.error("thread, shard and chunk counts must be positive")
    floats = (*args.speed_band, args.limit_ratio, args.margin, args.min_pre_time, args.min_post_time)
    if not np.isfinite(floats).all() or not 0 <= args.speed_band[0] < args.speed_band[1]:
        parser.error("use finite settings and a nonnegative increasing speed band")
    if not 0 < args.limit_ratio <= 1 or min(args.margin, args.min_pre_time, args.min_post_time) < 0:
        parser.error("use limits in (0, 1] and nonnegative clearance and time margins")
    args.output = args.output.resolve()
    return args


def main():
    args = get_args()
    torch.set_num_threads(args.cpu_threads)
    bundle = load_panda_robot_bundle(retiming.REPO)
    robot_hashes = bundle.hashes
    with ExitStack() as stack:
        datasets = {}
        for split in SPLITS:
            dataset = WarehouseEventDataset(args.dataset, "multiworld", split, use_event_cache=False)
            stack.enter_context(closing(dataset._dynamic))
            if dataset.manifest["version"] != TIMED_VERSION or dataset.manifest["robot_hashes"] != robot_hashes:
                raise ValueError("expected Warehouse Event v2 with matching Panda assets")
            datasets[split] = dataset
        train = datasets["train"]
        check_assets(train._dynamic.snapshot, robot_hashes)
        plan = make_plan(args, train, robot_hashes)
        source_counts = {split: len(dataset) for split, dataset in datasets.items()}
        print(json.dumps(dict(output=str(args.output), sources=source_counts, combinations_per_source=COMBINATIONS,
                              total_combinations=sum(source_counts.values()) * COMBINATIONS)), flush=True)
        if not args.plan_only:
            build(args, datasets, plan, bundle)


if __name__ == "__main__":
    main()
