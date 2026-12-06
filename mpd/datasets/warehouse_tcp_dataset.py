"""Portable Multiworld tensors and the virtual Panda fingertip TCP."""
import json
import os

from mpd.datasets.warehouse_joint_cache import CachedWarehouseJointDataset, _read_manifest
from mpd.datasets.warehouse_joint_dataset import SNAPSHOT_VERSION, identity


TCP_LINK = "panda_fingertip_center"
TCP_TENSORS = "multiworld/tensors"
TCP_SNAPSHOT = "multiworld/snapshot.json"


class PortableWarehouseJointDataset(CachedWarehouseJointDataset):
    """Use an exported snapshot and its complete tensor copy without opening source shards."""

    def __init__(self, root, split, include_world=False):
        self.snapshot = json.loads((root / TCP_SNAPSHOT).read_text())
        unsigned = dict(self.snapshot)
        expected = unsigned.pop("identity")
        if unsigned["version"] != SNAPSHOT_VERSION or identity(unsigned) != expected:
            raise ValueError("invalid portable Multiworld snapshot")
        self.cache = root / TCP_TENSORS
        self.manifest = _read_manifest(self.cache, self.snapshot)
        self.indices = [i for i, row in enumerate(self.snapshot["entries"]) if row["split"] == split]
        self.entries = [self.snapshot["entries"][i] for i in self.indices]
        self.normalization = self.snapshot["normalization"]
        self.representation, self.include_world = "tau_r", include_world
        self._arrays, self._pid = {}, os.getpid()


def tcp_pose(hand_pose, offset):
    if offset is None:
        return hand_pose
    pose = hand_pose.clone()
    pose[..., :3, 3] += hand_pose[..., :3, :3] @ hand_pose.new_tensor(offset)
    return pose
