"""Save independent static and Multiworld training data with a virtual fingertip TCP."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
import torch

from mpd.datasets.spacetime_schema import load_panda_robot_bundle, sha256_file
from mpd.datasets.warehouse_event_dataset import REPO, SPLITS, TIMED_VERSION, make_event_loader, read_event_manifest
from mpd.datasets.warehouse_joint_cache import _read_manifest, build_tensor_cache
from mpd.datasets.warehouse_joint_dataset import atomic_json, identity, load_snapshot
from mpd.datasets.warehouse_tcp_dataset import TCP_LINK, TCP_SNAPSHOT, TCP_TENSORS, tcp_pose


def panda_tip_offset():
    robot = load_panda_robot_bundle(REPO)
    urdf = robot.urdf_path.with_name("panda_arm_hand.urdf")
    finger_mesh = urdf.parents[1] / "meshes/collision/finger.stl"
    joints = ElementTree.parse(urdf).getroot()
    origins = [joints.find(f"./joint[@name='panda_finger_joint{i}']/origin").attrib["xyz"] for i in (1, 2)]
    bases = np.array([np.fromstring(origin, sep=" ") for origin in origins])
    if bases.shape != (2, 3) or not np.allclose(bases[0], bases[1]) or np.any(bases[:, :2]):
        raise ValueError("finger base offsets no longer match the symmetric Panda model")
    stl = finger_mesh.read_bytes()
    count = struct.unpack_from("<I", stl, 80)[0]
    triangle = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    if len(stl) != 84 + count * triangle.itemsize or not count:
        raise ValueError("expected the bundled binary Panda finger collision mesh")
    distal_z = float(np.frombuffer(stl, dtype=triangle, offset=84)["vertices"][..., 2].max())
    # Mirrored fingers have the same distal Z and opposing lateral offsets.
    return dict(parent_link=robot.ee_link, offset_m=[0., 0., float(bases[0, 2]) + distal_z],
                definition="midpoint of the mirrored distal collision geometry along the hand centerline",
                hand_urdf_sha256=sha256_file(urdf), finger_mesh_sha256=sha256_file(finger_mesh))


def copy_multiworld(source, target):
    snapshot = load_snapshot(source["snapshot"])
    if snapshot["identity"] != source["snapshot_identity"]:
        raise ValueError("source Multiworld snapshot changed")
    (target / TCP_SNAPSHOT).parent.mkdir()
    shutil.copy2(source["snapshot"], target / TCP_SNAPSHOT)
    if source["tensor_cache"]:
        source_cache = Path(source["tensor_cache"])
        cache_manifest = _read_manifest(source_cache, snapshot)
        dest = target / TCP_TENSORS
        dest.mkdir()
        for filename, meta in cache_manifest["files"].items():
            copied = dest / filename
            shutil.copy2(source_cache / filename, copied)
            if sha256_file(copied) != meta["sha256"]:
                raise ValueError(f"source tensor content changed: {filename}")
        shutil.copy2(source_cache / "manifest.json", dest / "manifest.json")
        _read_manifest(dest, snapshot)
    else:
        build_tensor_cache(source["snapshot"], target / TCP_TENSORS)


def record_terminal_poses(root, manifest, fk, batch_size):
    motion = np.load(root / "static_motion.npy", mmap_mode="r")
    dynamic = np.load(root / TCP_TENSORS / "p.npy", mmap_mode="r")
    snapshot = json.loads((root / TCP_SNAPSHOT).read_text())
    norm = snapshot["normalization"]
    offset = manifest["tcp"]["offset_m"]
    for name, controls, path in (
            ("static", motion, "static_tcp_terminal_pose.npy"),
            ("multiworld", dynamic, "multiworld/tcp_terminal_pose.npy")):
        poses = np.lib.format.open_memmap(root / path, mode="w+", dtype=np.float32, shape=(len(controls), 3, 4))
        for start in range(0, len(controls), batch_size):
            end = min(start + batch_size, len(controls))
            q = torch.tensor(controls[start:end, -1], dtype=torch.float64)
            if name == "multiworld":
                q = q * q.new_tensor(norm["q_std"]) + q.new_tensor(norm["q_mean"])
            pose = tcp_pose(fk(q)[0], offset)[:, :3]
            if not torch.isfinite(pose).all():
                raise ValueError(f"nonfinite terminal TCP pose in {name} rows {start}:{end}")
            poses[start:end] = pose
        poses.flush()
        print(f"Saved {len(controls):,} {name} terminal poses", flush=True)


def save_manifest(root, manifest):
    atomic_json(root / "manifest.json", dict(manifest, identity=identity(manifest)))


def fit_tcp_normalization(root, manifest, seed, batch_size):
    position_min = np.full(3, np.inf)
    position_max = np.full(3, -np.inf)
    linear_energy = angular_energy = 0.
    interior_count = 0
    counts = {}
    for source in ("static", "multiworld"):
        print(f"Fitting TCP statistics for {source}", flush=True)
        loader = make_event_loader(root, source, "train", seed=seed, batch_size=batch_size, use_event_cache=False)
        count = 0
        for batch in loader:
            labels = batch["labels"]
            positions = labels["event_pose"][:, :3, 3].numpy()
            if not np.isfinite(positions).all():
                raise ValueError(f"nonfinite {source} TCP position")
            count += len(positions)
            position_min = np.minimum(position_min, positions.min(axis=0))
            position_max = np.maximum(position_max, positions.max(axis=0))
            if source == "multiworld":
                interior = ~batch["spatial_condition"]["event_is_terminal"].flatten()
                twist = labels["event_twist"][interior].double()
                interior_count += len(twist)
                linear_energy += twist[:, :3].square().sum().item()
                angular_energy += twist[:, 3:].square().sum().item()
        counts[source] = count
    scale = (position_max - position_min) / 2
    rms = np.sqrt(np.array([linear_energy, angular_energy]) / (3 * interior_count))
    if not (np.isfinite(scale).all() and (scale > 0).all() and np.isfinite(rms).all() and (rms > 0).all()):
        raise ValueError("invalid TCP normalization")
    manifest["prior_normalization"]["ee_goal_position"] = dict(
        mean=((position_max + position_min) / 2).tolist(), std=scale.tolist())
    manifest["event_normalization"].update(linear_rms=float(rms[0]), angular_rms=float(rms[1]))
    manifest["tcp_calibration"] = dict(split="train", seed=seed, position_events=counts, interior_twist_events=interior_count)


@torch.no_grad()
def export(args):
    source, output = args.dataset.resolve(), args.output.resolve()
    if output.exists() or source in output.parents:
        raise ValueError("choose a new output directory outside the source dataset")
    manifest = deepcopy(read_event_manifest(source))
    if manifest["version"] != TIMED_VERSION or "tcp" in manifest:
        raise ValueError("expected the original v2 Warehouse event dataset")
    manifest["source_event_identity"] = identity(manifest)
    manifest["tcp"] = panda_tip_offset()
    if args.offset_xyz is not None:
        if not np.isfinite(args.offset_xyz).all():
            raise ValueError("TCP offset must be finite")
        manifest["tcp"].update(offset_m=args.offset_xyz, definition="user-supplied calibrated hand-frame offset")
    manifest["reference_link"] = TCP_LINK
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".warehouse-fingertip-", dir=output.parent) as work:
        root = Path(work) / "dataset"
        root.mkdir()
        for name in ("static_motion.npy", "static_family_split.npy"):
            shutil.copy2(source / name, root / name)
        copy_multiworld(manifest["multiworld"], root)
        manifest["multiworld"].update(snapshot=TCP_SNAPSHOT, tensor_cache=TCP_TENSORS)
        save_manifest(root, manifest)
        loader = make_event_loader(root, "static", batch_size=args.batch_size)
        loader.collate_fn._prepare()
        fk = loader.collate_fn._kinematics[0]
        record_terminal_poses(root, manifest, fk, args.batch_size)
        fit_tcp_normalization(root, manifest, args.seed, args.batch_size)
        save_manifest(root, manifest)
        for kind in ("static", "multiworld"):
            for split in SPLITS:
                loader = make_event_loader(root, kind, split, batch_size=8)
                batch = next(iter(loader))
                if not torch.isfinite(batch["spatial_condition"]["event_position"]).all():
                    raise ValueError(f"nonfinite {kind}/{split} exported positions")
        if output.exists():
            raise FileExistsError(output)
        root.rename(output)
    print(json.dumps(dict(output=str(output), tcp=manifest["tcp"],
                          static=manifest["static"]["split_counts"], multiworld=manifest["multiworld"]["split_counts"]),
                     indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("logs/warehouse-event-data/v2"))
    parser.add_argument("--output", type=Path, default=Path("logs/warehouse-event-data/v2-fingertip"))
    parser.add_argument("--offset-xyz", type=float, nargs=3, metavar=("X", "Y", "Z"), help="calibrated hand-frame offset in metres")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.seed < 0:
        parser.error("use a positive batch size and a nonnegative seed")
    torch.set_num_threads(4)
    export(args)


if __name__ == "__main__":
    main()
