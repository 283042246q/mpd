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
               root / "parametric_trajectory/joint_timing_codec.py",
               root / "parametric_trajectory/tau_r_dimension.py")
    if "tcp" in dataset.manifest:
        readers += (root / "datasets/warehouse_tcp_dataset.py",)
    return dict(version=CACHE_DIR, dataset_identity=identity(dataset.manifest), phases=list(phases),
                codec=CODEC_CONTRACT, reader_hashes={p.name: sha256_file(p) for p in readers})


class EventCache:
    def __init__(self, path, dataset, phases):
        self.root = path / dataset.split
        manifest = json.loads((path / "manifest.json").read_text())
        expected = event_cache_contract(dataset, phases)
        # Six-dimensional caches built before nested tau_r or virtual TCP
        # support have the same labels as the current six-dimensional loader.
        previous_hashes = dict(expected["reader_hashes"])
        previous_hashes.pop("tau_r_dimension.py")
        previous_hashes.update({
            "warehouse_event_cache.py": "1c4d896763b85a472e3d7aecbae764b732bbf9083be3fce9a6927d85a369b896",
            "warehouse_event_dataset.py": "ba036d488e536e5989107ff85127f4700db487831f93126e45fb0b7610f41dcf",
            "joint_timing_codec.py": "4ac4d49c90141ce774e94dff94d3c597b29f557258c120acb86f7534765a0917",
        })
        previous = dict(expected, reader_hashes=previous_hashes)
        legacy_hashes = dict(previous_hashes, **{
            "warehouse_event_dataset.py": "1efa0b88028edae560e3badc9ab5347ec367e06862bb79026401cb2c85ae03a5",
            "warehouse_event_cache.py": "b1e6674c7003dec516f5672b5b00ce6856c93525ae16b28bf512ad78d6cac086",
        })
        accepted = [expected, previous]
        if "tcp" not in dataset.manifest:
            accepted.append(dict(expected, reader_hashes=legacy_hashes))
        if manifest["contract"] not in accepted:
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
