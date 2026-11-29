"""Memory-mapped exact event labels and phase-independent timing contexts."""
import json
from pathlib import Path

import numpy as np
import torch

from mpd.datasets.spacetime_schema import sha256_file
from mpd.datasets.warehouse_joint_dataset import identity
from mpd.parametric_trajectory.joint_timing_codec import CODEC_CONTRACT

CACHE_DIR = ".multiworld_event_cache_v1"
TIMING_FIELDS = ("p", "coeff", "times", "density_shift", "density_normalizer")


def event_cache_contract(dataset, phases):
    root = Path(__file__).resolve().parents[1]
    readers = (Path(__file__), root / "datasets/warehouse_event_dataset.py",
               root / "parametric_trajectory/joint_timing_codec.py")
    return dict(version=CACHE_DIR, dataset_identity=identity(dataset.manifest), phases=list(phases),
                codec=CODEC_CONTRACT, reader_hashes={p.name: sha256_file(p) for p in readers})


class EventCache:
    def __init__(self, path, dataset, phases):
        self.root = path / dataset.split
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest["contract"] != event_cache_contract(dataset, phases):
            raise ValueError(f"event cache contract mismatch at {path}; use an uncached loader or rebuild")
        self.files = manifest["splits"][dataset.split]
        count = len(dataset) if dataset.split == "train" else len(dataset) * len(phases)
        for key, info in self.files.items():
            stat = (self.root / f"{key}.npy").stat()
            if (info["shape"][0] != count or stat.st_size != info["size"] or
                    stat.st_mtime_ns != info["mtime_ns"]):
                raise ValueError(f"invalid event cache array {self.root / key}")
        self.arrays = {}

    def __getstate__(self):
        return dict(self.__dict__, arrays={})

    def read(self, indices):
        if not self.arrays:
            for key, info in self.files.items():
                array = np.load(self.root / f"{key}.npy", mmap_mode="r", allow_pickle=False)
                if list(array.shape) != info["shape"] or array.dtype.str != info["dtype"]:
                    raise ValueError(f"invalid event cache array header {self.root / key}")
                self.arrays[key] = array
        return {key: torch.from_numpy(array[indices]) for key, array in self.arrays.items()}

    def timing_context(self, indices):
        context = self.read(indices)
        context["duration"] = context["times"][:, -1]
        return context

    def validation_batch(self, indices, time_mask):
        batch = {}
        for key, value in self.read(indices).items():
            section, dot, name = key.partition(".")
            if dot:
                batch.setdefault(section, {})[name] = value
            else:
                batch[section] = value
        joint = batch["joint_condition"]
        if "event_time" in joint:
            # The seed controls which rows expose their known time at this evaluation.
            joint["has_time"] = time_mask.to(joint["event_time"])
            joint["event_time"] = torch.where(time_mask, joint["event_time"], 0.)
        return batch
