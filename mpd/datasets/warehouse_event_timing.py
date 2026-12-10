"""Refitted timing targets indexed by the original split or mixed bank."""
import json
from pathlib import Path

import numpy as np
import torch

from mpd.datasets.warehouse_joint_dataset import identity
from mpd.parametric_trajectory.tau_r_dimension import TAU_R_DIMS, tau_r_knots


class WarehouseTimingData:
    def __init__(self, root, source_manifest):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        data = self.manifest
        self.identity = data.pop("identity")
        self.dim = data["timing_dim"]
        if (data["version"] != "warehouse_event_taur_v2" or identity(data) != self.identity
                or data["source_event_identity"] != identity(source_manifest)
                or self.dim not in TAU_R_DIMS[1:]
                or data["knots"] != tau_r_knots(self.dim).tolist()):
            raise ValueError(f"incompatible timing data: {root}")
        self.normalization = data["normalization"]
        self.arrays = {}

    def __getstate__(self):
        return dict(self.__dict__, arrays={})

    def array(self, key, leading_shape, *, tail=None, dtype=np.float32):
        if key not in self.arrays:
            path = self.root / (key + ".npy")
            array = np.load(path, mmap_mode="c", allow_pickle=False)
            shape = (*leading_shape, *((self.dim,) if tail is None else tail))
            if (array.shape != shape or array.dtype != dtype
                    or path.stat().st_size != self.manifest["files"][path.name]["size"]):
                raise ValueError(f"invalid timing target array: {path}")
            self.arrays[key] = array
        return self.arrays[key]


class RefittedTimingCollator:
    """Draw the usual phases and decode event labels against the refitted clock."""

    def __init__(self, collator, timing_data, split, count, *, use_minimum=True):
        if collator.event_cache is not None or collator._codec is not None:
            raise ValueError("refitted timing requires a fresh collator without the six-dimensional cache")
        collator.dynamic_normalization = dict(collator.dynamic_normalization, tau_r=timing_data.normalization)
        self.collator = collator
        self.timing_data, self.split, self.count = timing_data, split, count
        self.use_minimum = use_minimum
        self.timing_data.array(split, (count,))
        if use_minimum:
            self.timing_data.array(f"{split}_tmin", (count,), tail=(), dtype=np.float64)

    def __call__(self, samples):
        indices = [int(sample["sample_index"]) for sample in samples]
        shape = (self.count,)
        z = torch.from_numpy(self.timing_data.array(self.split, shape)[indices])
        samples = [dict(sample, z=target) for sample, target in zip(samples, z)]
        if self.use_minimum:
            minima = self.timing_data.array(f"{self.split}_tmin", shape, tail=(), dtype=np.float64)
            for sample, minimum in zip(samples, torch.from_numpy(minima[indices])):
                sample["timing_minimum_duration"] = minimum
        return self.collator(samples)
