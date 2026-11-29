"""Build the reusable Multiworld training and validation event cache."""
import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from mpd.datasets.warehouse_event_cache import CACHE_DIR, TIMING_FIELDS, event_cache_contract
from mpd.datasets.warehouse_event_dataset import EVAL_PHASES, WarehouseEventCollator, WarehouseEventDataset
from mpd.datasets.warehouse_joint_dataset import atomic_json, collate_joint


def training_arrays(dataset, collator, indices):
    batch = collate_joint([dataset[index] for index in indices])
    codec = collator._codec
    start = batch["q_start"].double() * codec.q_std + codec.q_mean
    context = codec.prepare(codec.full_path(batch["p"].double(), start), batch["z"])
    return {key: context[key] for key in TIMING_FIELDS}


def validation_arrays(dataset, collator, indices):
    keys = ((index // len(EVAL_PHASES), EVAL_PHASES[index % len(EVAL_PHASES)], True) for index in indices)
    batch = collator([dataset[key] for key in keys])
    arrays = {}
    for section, values in batch.items():
        if isinstance(values, dict):
            arrays.update({f"{section}.{key}": value for key, value in values.items()})
        else:
            arrays[section] = values
    return arrays


def write_arrays(dataset, output, batch_size):
    output.mkdir()
    collator = WarehouseEventCollator(dataset)
    collator._prepare()
    training = dataset.split == "train"
    get_arrays = training_arrays if training else validation_arrays
    count = len(dataset) if training else len(dataset) * len(EVAL_PHASES)
    arrays = {}
    for start in range(0, count, batch_size):
        indices = range(start, min(start + batch_size, count))
        for key, tensor in get_arrays(dataset, collator, indices).items():
            values = tensor.numpy()
            if key not in arrays:
                arrays[key] = np.lib.format.open_memmap(output / f"{key}.npy", mode="w+",
                    dtype=values.dtype, shape=(count, *values.shape[1:]))
            arrays[key][start:indices.stop] = values
        if start % (512 * batch_size) == 0:
            print(f"{dataset.split}: {indices.stop}/{count}", flush=True)
    meta = {}
    for key, array in arrays.items():
        array.flush()
        info = (output / f"{key}.npy").stat()
        meta[key] = dict(shape=list(array.shape), dtype=array.dtype.str, size=info.st_size, mtime_ns=info.st_mtime_ns)
    return meta


@torch.no_grad()
def build(root, batch_size):
    output = root / CACHE_DIR
    with (root / f"{CACHE_DIR}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            for split in ("train", "validation"):
                WarehouseEventDataset(root, "multiworld", split)
            return output

        with TemporaryDirectory(prefix=f"{CACHE_DIR}.building-", dir=root) as temporary:
            staging = Path(temporary) / "cache"
            staging.mkdir()
            metadata = {}
            for split in ("train", "validation"):
                dataset = WarehouseEventDataset(root, "multiworld", split, use_event_cache=False)
                contract = event_cache_contract(dataset, EVAL_PHASES)
                metadata[split] = write_arrays(dataset, staging / split, batch_size)
                dataset._dynamic.close()
            atomic_json(staging / "manifest.json", dict(contract=contract, splits=metadata))
            staging.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("logs/warehouse-event-data/v2"))
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    torch.set_num_threads(4)
    print(build(args.dataset, args.batch_size))


if __name__ == "__main__":
    main()
