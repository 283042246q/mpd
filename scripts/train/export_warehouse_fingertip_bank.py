"""Relabel the complete mixed JD bank at the virtual fingertip TCP."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from mpd.datasets.spacetime_schema import sha256_file
from mpd.datasets.warehouse_event_bank import WarehouseEventBank
from mpd.datasets.warehouse_event_dataset import read_event_manifest
from mpd.datasets.warehouse_joint_dataset import atomic_json, identity


def export(source_data, target_data, source_bank, output):
    source = read_event_manifest(source_data)
    target = read_event_manifest(target_data)
    if "tcp" not in target or target["source_event_identity"] != identity(source):
        raise ValueError("the fingertip dataset must have been exported from the bank's source dataset")
    bank = WarehouseEventBank(source_bank, source)
    if output.exists():
        raise FileExistsError(output)
    metadata = json.loads((source_bank / "manifest.json").read_text())
    metadata.pop("identity")
    for name, file in metadata["files"].items():
        if sha256_file(source_bank / name) != file["sha256"]:
            raise ValueError(f"source mixed bank changed: {name}")

    old_position = source["prior_normalization"]["ee_goal_position"]
    new_position = target["prior_normalization"]["ee_goal_position"]
    old_velocity, new_velocity = source["event_normalization"], target["event_normalization"]
    offset = np.asarray(target["tcp"]["offset_m"], dtype=np.float64)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fingertip-bank-", dir=output.parent) as temp:
        staging = Path(temp) / "bank"
        staging.mkdir()
        for name in metadata["files"]:
            if name != "task.npy":
                shutil.copyfile(source_bank / name, staging / name)
        old_task = np.load(source_bank / "task.npy", mmap_mode="r")
        new_task = np.lib.format.open_memmap(staging / "task.npy", mode="w+", dtype=np.float32,
                                            shape=old_task.shape)
        for index in range(bank.banks):
            task = old_task[index].astype(np.float64)
            rotation = task[:, 10:19].reshape(-1, 3, 3)
            delta = rotation @ offset
            position = task[:, 7:10] * old_position["std"] + old_position["mean"] + delta
            velocity = task[:, 20:23] * old_velocity["linear_rms"]
            angular = task[:, 23:26] * old_velocity["angular_rms"]
            task[:, 7:10] = (position - new_position["mean"]) / new_position["std"]
            task[:, 20:23] = (velocity + np.cross(angular, delta)) / new_velocity["linear_rms"]
            task[:, 23:26] = angular / new_velocity["angular_rms"]
            if not np.isfinite(task).all():
                raise ValueError(f"nonfinite fingertip event in mixed bank {index}")
            new_task[index] = task
        new_task.flush()
        metadata.update(source_event_identity=identity(target), parent_bank_identity=bank.identity)
        metadata["files"] = {p.name: dict(size=p.stat().st_size, sha256=sha256_file(p)) for p in staging.glob("*.npy")}
        atomic_json(staging / "manifest.json", dict(metadata, identity=identity(metadata)))
        WarehouseEventBank(staging, target)
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    print(f"{output}: {bank.banks * bank.families:,} fingertip JD examples", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("logs/warehouse-event-data")
    parser.add_argument("--source-data", type=Path, default=root / "v2")
    parser.add_argument("--target-data", type=Path, default=root / "v2-fingertip")
    parser.add_argument("--source-bank", type=Path, default=root / "v2-mixed-v1")
    parser.add_argument("--output", type=Path, default=root / "v2-fingertip-mixed-v1")
    args = parser.parse_args()
    export(args.source_data, args.target_data, args.source_bank, args.output)


if __name__ == "__main__":
    main()
