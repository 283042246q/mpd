"""Batched event labels for P21 Warehouse training with no parking condition."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
import torchkin

from mpd.datasets.spacetime_schema import load_panda_robot_bundle
from mpd.datasets.warehouse_event_cache import CACHE_DIR, EventCache
from mpd.datasets.warehouse_joint_cache import CachedWarehouseJointDataset
from mpd.datasets.warehouse_joint_dataset import WarehouseJointDataset, collate_joint, identity
from mpd.parametric_trajectory.joint_timing_codec import JointTimingCodec
from mpd.datasets.warehouse_tcp_dataset import PortableWarehouseJointDataset, TCP_LINK, tcp_pose


VERSION = "warehouse_events_v1"
TIMED_VERSION = "warehouse_events_v2"
TIME_FRACTION = 0.4
SPLITS = ("train", "validation", "test")
DEFAULT_TERMINAL_PROBABILITY = 0.30
INTERIOR_EDGES = (0.0, 0.25, 0.85, 1.0)
INTERIOR_PROBABILITIES = (1 / 7, 5 / 7, 1 / 7)
EVAL_PHASES = (1.0, 0.10, 0.35, 0.55, 0.75, 0.90, 0.95, 0.99)
EVAL_PHASE_INDEX = {phase: index for index, phase in enumerate(EVAL_PHASES)}
REPO = Path(__file__).resolve().parents[2]


def read_event_manifest(root):
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    expected = manifest.pop("identity")
    if manifest.get("version") not in (VERSION, TIMED_VERSION) or identity(manifest) != expected:
        raise ValueError("invalid Warehouse event dataset manifest")
    if "tcp" in manifest:
        offset = np.asarray(manifest["tcp"]["offset_m"])
        if (manifest["reference_link"] != TCP_LINK or offset.shape != (3,) or
                not np.isfinite(offset).all()):
            raise ValueError("invalid virtual fingertip TCP")
    if manifest["version"] == TIMED_VERSION:
        stats = manifest["event_normalization"]
        if (manifest["time_fraction"] != TIME_FRACTION or not np.isfinite(stats["log_time_mean"])
                or any(not np.isfinite(stats[k]) or stats[k] <= 0
                       for k in ("linear_rms", "angular_rms", "log_time_std"))):
            raise ValueError("invalid timed-event normalization or mask fraction")
    return manifest


class WarehouseEventDataset(Dataset):
    """Read one original trajectory at a time. The collator computes its event."""

    def __init__(self, root, source, split="train", include_world=False, use_event_cache=True):
        if source not in ("static", "multiworld") or split not in SPLITS:
            raise ValueError("use static or multiworld with train, validation or test")
        if include_world and source == "static":
            raise ValueError("world features are available only for multiworld")
        self.root = Path(root).resolve()
        self.manifest = read_event_manifest(self.root)
        self.source, self.split = source, split
        self.timed = source == "multiworld" and self.manifest["version"] == TIMED_VERSION
        if source == "static":
            motion_path = self.root / "static_motion.npy"
            shape = (self.manifest["static"]["count"], 17, 7)
            motion = np.load(motion_path, mmap_mode="r", allow_pickle=False)
            families = np.load(self.root / "static_family_split.npy", allow_pickle=False)
            if (
                motion.shape != shape
                or motion.dtype != np.float32
                or families.shape != (len(motion) // 2,)
                or families.dtype != np.uint8
                or (families >= len(SPLITS)).any()
            ):
                raise ValueError("static motion or family split does not match its manifest")
            self.indices = np.flatnonzero(np.repeat(families, 2) == SPLITS.index(split))
            self._motion = motion
            self._dynamic = None
        else:
            config = self.manifest["multiworld"]
            options = dict(split=split, representation="tau_r", include_world=include_world)
            if "tcp" in self.manifest:
                self._dynamic = PortableWarehouseJointDataset(self.root, split, include_world)
            elif config["tensor_cache"]:
                self._dynamic = CachedWarehouseJointDataset(config["snapshot"], config["tensor_cache"], **options)
            else:
                self._dynamic = WarehouseJointDataset(config["snapshot"], **options)
            if self._dynamic.snapshot["identity"] != config["snapshot_identity"]:
                raise ValueError("Multiworld snapshot differs from the prepared event dataset")
            self.family_ids = [int(entry["family"].rsplit(":", 1)[1]) for entry in self._dynamic.entries]
        if len(self) != self.manifest[source]["split_counts"][split]:
            raise ValueError("event split count differs from its manifest")
        self.event_cache = None
        cache_path = self.root / CACHE_DIR
        if (use_event_cache and source == "multiworld" and
                (split == "train" or (split == "validation" and not include_world)) and cache_path.is_dir()):
            self.event_cache = EventCache(cache_path, self, EVAL_PHASES)

    def __len__(self):
        return len(self.indices) if self._dynamic is None else len(self._dynamic)

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key, 1.0)
        index, phase = key[:2]
        if not 0 < phase <= 1:
            raise ValueError("event phase must be in (0, 1]")
        if self._dynamic is None:
            if self._motion is None:
                self._motion = np.load(self.root / "static_motion.npy", mmap_mode="r", allow_pickle=False)
            source_index = self.indices[index]
            motion = torch.from_numpy(self._motion[source_index].copy())
            sample = dict(p=motion[1:], q_start=motion[0])
            family_id = source_index // 2
        else:
            source_index = index
            raw = self._dynamic[index]
            sample = {name: value for name, value in raw.items() if name != "task"}
            sample["q_start"] = raw["task"][:7]
            sample["source_goal"] = raw["task"][7:]
            family_id = self.family_ids[index]
        sample["sample_index"] = torch.tensor(source_index)
        sample["family_id"] = torch.tensor(family_id)
        if self.timed:
            sample["has_time"] = torch.tensor([key[2] if len(key) == 3 else False], dtype=torch.bool)
        sample["event_phase"] = torch.tensor([phase], dtype=torch.float64)
        return sample

    def __getstate__(self):
        state = dict(self.__dict__)
        if self._dynamic is None:
            state["_motion"] = None
        return state


class WarehouseEventSampler(Sampler):
    """Draw one event per motion on train and a fixed phase bank on evaluation."""

    def __init__(self, dataset, seed=0, terminal_probability=DEFAULT_TERMINAL_PROBABILITY):
        if seed < 0 or not 0 <= terminal_probability <= 1:
            raise ValueError("provide a nonnegative seed and a terminal probability in [0, 1]")
        self.count = len(dataset)
        self.training = dataset.split == "train"
        self.timed = getattr(dataset, "timed", False)
        self.seed, self.epoch, self.offset = seed, 0, 0
        self.terminal_probability = terminal_probability
        self.worlds = None
        if self.training and dataset.source == "multiworld":
            groups = defaultdict(list)
            for index, entry in enumerate(dataset._dynamic.entries):
                groups[entry["family"]].append(index)
            self.worlds = list(groups.values())

        self.training_count = len(self.worlds) if self.worlds is not None else self.count

    def set_epoch(self, epoch, offset=0):
        if epoch < 0 or not 0 <= offset <= self.training_count or (offset and not self.training):
            raise ValueError("invalid sampler epoch or training offset")
        self.epoch, self.offset = epoch, offset

    def __len__(self):
        if not self.training:
            return self.count * len(EVAL_PHASES)
        return self.training_count - self.offset

    def __iter__(self):
        if not self.training:
            keys = ((index, phase) for index in range(self.count) for phase in EVAL_PHASES)
            if not self.timed:
                return keys
            rng = np.random.default_rng(self.seed)
            mask = np.zeros(len(self), dtype=bool)
            mask[rng.permutation(len(self))[:round(TIME_FRACTION * len(self))]] = True
            return ((index, phase, bool(m)) for (index, phase), m in zip(keys, mask))
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        order = rng.permutation(self.training_count)
        indices = order if self.worlds is None else [rng.choice(self.worlds[i]) for i in order]
        edges = np.asarray(INTERIOR_EDGES)
        bins = rng.choice(len(edges) - 1, size=len(order), p=INTERIOR_PROBABILITIES)
        phases = rng.uniform(edges[bins], edges[bins + 1])
        # The float32 network input must still distinguish interior events from both endpoints.
        eps = np.finfo(np.float32).eps
        np.clip(phases, eps, 1 - eps, out=phases)
        phases[rng.random(len(order)) < self.terminal_probability] = 1
        keys = zip(indices[self.offset:], phases[self.offset:])
        if not self.timed:
            return ((int(index), float(phase)) for index, phase in keys)
        # Select quotas before slicing for resume so the mask follows each sampled event.
        terminal = np.flatnonzero(phases == 1)
        interior = np.flatnonzero(phases < 1)
        n_terminal = round(TIME_FRACTION * len(terminal))
        n_interior = round(TIME_FRACTION * len(order)) - n_terminal
        mask = np.zeros(len(order), dtype=bool)
        mask[rng.permutation(terminal)[:n_terminal]] = True
        mask[rng.permutation(interior)[:n_interior]] = True
        return ((int(index), float(phase), bool(m)) for (index, phase), m in zip(keys, mask[self.offset:]))


def timed_event_features(twist, time_s, has_time, stats):
    """Encode physical base-frame twist and seconds for both training and inference."""
    scales = twist.new_tensor([stats["linear_rms"]] * 3 + [stats["angular_rms"]] * 3)
    time = (time_s.log1p() - stats["log_time_mean"]) / stats["log_time_std"]
    return dict(event_twist=twist / scales, event_time=torch.where(has_time, time, 0.),
                has_time=has_time.to(time.dtype))


def point_twist(jac, pose, joint_derivative):
    """TorchKin spatial twist expressed at the supplied pose origin in the base frame."""
    twist = (jac @ joint_derivative.unsqueeze(-1)).squeeze(-1)
    angular = twist[:, 3:]
    linear = twist[:, :3] + torch.linalg.cross(angular, pose[:, :3, 3])
    return linear, angular


class WarehouseEventCollator:
    """Decode physical states in a CPU batch and normalize for the legacy MPD prior."""

    def __init__(self, dataset, include_tangent=False):
        if include_tangent and dataset._dynamic is not None:
            raise ValueError("tangent labels require the static event loader")
        self.include_tangent = include_tangent
        self.event_cache = getattr(dataset, "event_cache", None)
        self.cache_training = self.event_cache is not None and dataset.split == "train"
        self.event_normalization = dataset.manifest.get("event_normalization")
        self.prior_normalization = dataset.manifest["prior_normalization"]
        self.dynamic_normalization = None if dataset._dynamic is None else dataset._dynamic.normalization
        self.robot_hashes = dataset.manifest["robot_hashes"]
        self.tcp_offset = dataset.manifest.get("tcp", {}).get("offset_m")
        self._kinematics = None
        self._codec = None

    def __getstate__(self):
        return dict(self.__dict__, _kinematics=None, _codec=None)

    def _prepare(self):
        bundle = load_panda_robot_bundle(REPO)
        if bundle.hashes != self.robot_hashes:
            raise ValueError("Panda robot assets differ from the prepared event dataset")
        robot = torchkin.Robot.from_urdf_file(str(bundle.urdf_path), dtype=torch.float64)
        fk, _, jacobian = torchkin.get_forward_kinematics_fns(robot, [bundle.ee_link])
        self._kinematics = fk, jacobian
        if self.dynamic_normalization is not None:
            self._codec = JointTimingCodec(self.dynamic_normalization, "tau_r", bundle.dq_max, bundle.ddq_max)

    @staticmethod
    def _normalize(value, stats):
        return (value - value.new_tensor(stats["mean"])) / value.new_tensor(stats["std"])

    @torch.no_grad()
    def __call__(self, samples):
        batch = collate_joint(samples)
        phase = batch["event_phase"]
        if self.event_cache is not None and not self.cache_training:
            slots = [EVAL_PHASE_INDEX.get(s) for s in phase.flatten().tolist()]
            if None not in slots:
                indices = batch["sample_index"].numpy() * len(EVAL_PHASES) + np.asarray(slots)
                return self.event_cache.validation_batch(indices, batch.get("has_time"))
        if self._kinematics is None:
            self._prepare()
        fk, jacobian = self._kinematics
        terminal = phase == 1
        p, q_start = batch["p"].double(), batch["q_start"].double()
        labels = {}
        if self._codec is None:
            full = torch.cat((q_start[:, None].expand(-1, 3, -1), p[:, :-1], p[:, -1:].expand(-1, 3, -1)), dim=1)
            basis, derivative, _ = JointTimingCodec.basis(phase, 21, 5)
            q_event = (basis @ full)[:, 0]
            if self.include_tangent:
                jac, poses = jacobian(q_event)
                pose = tcp_pose(poses[0], self.tcp_offset)
                dp_ds, _ = point_twist(jac[0], pose, (derivative @ full)[:, 0])
                norm = dp_ds.norm(dim=-1, keepdim=True)
                # Direction is undefined at a stop. Threshold is in metres per unit phase.
                tangent = torch.where((norm > 1e-6) & ~terminal, dp_ds / norm.clamp_min(1e-6), 0.)
            else:
                pose = tcp_pose(fk(q_event)[0], self.tcp_offset)
            labels["source_goal_pose"] = tcp_pose(fk(p[:, -1])[0], self.tcp_offset).float()
        else:
            codec = self._codec
            if self.cache_training:
                context = self.event_cache.timing_context(batch["sample_index"].numpy())
                full = context["p"]
            else:
                full = codec.full_path(p, q_start * codec.q_std + codec.q_mean)
                context = codec.prepare(full, batch["z"], minimum_duration=batch.get("timing_minimum_duration"))
            event = codec.evaluate(context, phase)
            q_event = event.q[:, 0]
            jac, poses = jacobian(q_event)
            pose = tcp_pose(poses[0], self.tcp_offset)
            linear_velocity, angular_velocity = point_twist(jac[0], pose, event.dq[:, 0])
            twist = torch.cat((linear_velocity, angular_velocity), dim=-1).float()
            twist = torch.where(terminal, 0.0, twist)
            source_goal = batch["source_goal"]
            ee = self.dynamic_normalization["ee"]
            goal = source_goal * source_goal.new_tensor(ee["std"]) + source_goal.new_tensor(ee["mean"])
            labels.update(
                event_twist=twist,
                event_time_s=event.time_from_start.float(),
                duration_s=event.duration[:, None].float(),
                time_after_event_s=(event.duration[:, None] - event.time_from_start).float(),
                source_goal_pose=tcp_pose(torch.cat((goal[:, 3:].reshape(-1, 3, 3), goal[:, :3, None]), dim=-1),
                                          self.tcp_offset),
            )
            p, q_start = codec.q_mean + p * codec.q_std, full[:, 0]

        labels.update(
            q_start=q_start.float(),
            q_end=full[:, -1].float(),
            q_event=q_event.float(),
            event_pose=pose.float(),
            sample_index=batch["sample_index"],
            family_id=batch["family_id"],
        )
        stats = self.prior_normalization
        spatial = dict(
            q_start=self._normalize(q_start, stats["qs"]).float(),
            event_position=self._normalize(pose[:, :3, 3], stats["ee_goal_position"]).float(),
            event_rotation=pose[:, :3, :3].reshape(-1, 9).float(),
            event_phase=phase.float(),
            event_is_terminal=terminal,
            event_pose_mask=torch.ones(len(p), 2, dtype=torch.bool),
        )
        if self.include_tangent:
            spatial["event_tangent"] = tangent.float()
        result = dict(p=self._normalize(p, stats["control_points"]).float(), spatial_condition=spatial, labels=labels)
        if self._codec is not None:
            result["z"] = batch["z"]
            # Route B expresses the start in the same coordinate system as P.
            result["joint_condition"] = dict(
                spatial,
                q_start=self._normalize(q_start, stats["control_points"]).float(),
                event_twist=twist,
                event_twist_mask=torch.ones_like(spatial["event_pose_mask"]),
            )
            if self.event_normalization is not None:
                result["joint_condition"].update(timed_event_features(
                    twist, labels["event_time_s"], batch["has_time"], self.event_normalization))
        for key in ("world_features", "world_mask", "world_state"):
            if key in batch:
                result[key] = batch[key]
        return result


def make_event_loader(
    root,
    source,
    split="train",
    *,
    batch_size=64,
    num_workers=0,
    seed=0,
    terminal_probability=DEFAULT_TERMINAL_PROBABILITY,
    include_world=False,
    pin_memory=False,
    include_tangent=False,
    use_event_cache=True,
):
    """Return training-ready batches. Call loader.sampler.set_epoch(epoch) before each train epoch."""
    dataset = WarehouseEventDataset(root, source, split, include_world=include_world, use_event_cache=use_event_cache)
    sampler = WarehouseEventSampler(dataset, seed=seed, terminal_probability=terminal_probability)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=WarehouseEventCollator(dataset, include_tangent=include_tangent),
        pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(seed),
    )
