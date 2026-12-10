"""Read prepared JD examples and shuffle one complete event bank per epoch."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from mpd.datasets.warehouse_joint_dataset import identity

BANK_VERSION = "warehouse_event_jd_bank_v1"
ARRAYS = {"p": (16, 7), "z": (6,), "task": (28,)}


class WarehouseEventBank(Dataset):
    def __init__(self, root, source_manifest, timing_data=None):
        self.root = Path(root)
        self.manifest = source_manifest
        metadata = json.loads((self.root / "manifest.json").read_text())
        self.identity = metadata.pop("identity")
        if (metadata["version"] != BANK_VERSION or self.identity != identity(metadata)
                or metadata["source_event_identity"] != identity(source_manifest)):
            raise ValueError(f"incompatible event bank: {root}")
        self.metadata = metadata
        self.banks, self.families = metadata["banks"], metadata["families"]
        if self.banks < 1 or self.families < 1:
            raise ValueError(f"empty event bank: {root}")
        for name, tail in ARRAYS.items():
            path = self.root / f"{name}.npy"
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if (array.shape != (self.banks, self.families, *tail) or array.dtype != np.float32
                    or path.stat().st_size != metadata["files"][path.name]["size"]):
                raise ValueError(f"invalid event bank array: {path}")
        self.timing_data = timing_data
        if timing_data is not None:
            if timing_data.manifest["source_bank_identity"] != self.identity:
                raise ValueError("refitted timing targets belong to a different mixed bank")
            timing_data.array("mixed", (self.banks, self.families))
            timing_data.array("mixed_task", (self.banks, self.families), tail=ARRAYS["task"])
        self.arrays = {}

    def __getstate__(self):
        return dict(self.__dict__, arrays={})

    def __len__(self):
        return self.families

    def __getitem__(self, key):
        if not self.arrays:
            self.arrays = {name: np.load(self.root / f"{name}.npy", mmap_mode="c", allow_pickle=False)
                           for name in ARRAYS}
        # The full packed layout is shared with the original JD collator.
        if self.timing_data is None:
            z, task = self.arrays["z"], self.arrays["task"]
        else:
            shape = (self.banks, self.families)
            z = self.timing_data.array("mixed", shape)
            task = self.timing_data.array("mixed_task", shape, tail=ARRAYS["task"])
        return dict(p=torch.from_numpy(self.arrays["p"][key]), z=torch.from_numpy(z[key]),
                    task=torch.from_numpy(task[key]))


class WarehouseEventBankSampler(Sampler):
    def __init__(self, dataset, seed):
        self.banks, self.families = dataset.banks, dataset.families
        self.seed = seed
        self.set_epoch(0)

    def set_epoch(self, epoch, offset=0):
        if epoch < 0 or not 0 <= offset <= self.families:
            raise ValueError("invalid event bank epoch or offset")
        self.epoch, self.offset = epoch, offset

    def __len__(self):
        return self.families - self.offset

    def __iter__(self):
        cycle, slot = divmod(self.epoch, self.banks)
        bank_rng = np.random.default_rng(np.random.SeedSequence([self.seed, cycle, 0]))
        row_rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, 1]))
        bank = int(bank_rng.permutation(self.banks)[slot])
        return ((bank, int(row)) for row in row_rng.permutation(self.families)[self.offset:])


def make_event_bank_loader(bank, source_manifest, *, batch_size, num_workers, seed, pin_memory, timing_data=None):
    dataset = WarehouseEventBank(bank, source_manifest, timing_data)
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory,
                      sampler=WarehouseEventBankSampler(dataset, seed),
                      generator=torch.Generator().manual_seed(seed))
