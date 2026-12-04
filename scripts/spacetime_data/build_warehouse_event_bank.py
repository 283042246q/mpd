"""Freeze family-balanced Warehouse Event JD training rows and their labels."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.interpolate import BSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow
import torch

from mpd.datasets.spacetime_legacy import open_uniform_knots
from mpd.datasets.spacetime_schema import sha256_file
from mpd.datasets.warehouse_event_bank import ARRAYS, BANK_VERSION
from mpd.datasets.warehouse_event_dataset import (
    INTERIOR_EDGES, INTERIOR_PROBABILITIES, TIMED_VERSION, TIME_FRACTION,
    WarehouseEventCollator, WarehouseEventDataset, point_twist,
)
from mpd.datasets.warehouse_joint_dataset import identity
from mpd.models.diffusion_models.warehouse_event import joint_event_task


MIDDLE_EDGES = np.linspace(.30, .925, 126)       # Five sub-bins per .025 phase box.
MIDDLE_PHASES = (MIDDLE_EDGES[:-1, None] + np.diff(MIDDLE_EDGES)[:, None]
                 * ((np.arange(4) + .5) / 4)).ravel()
END_EDGES = np.linspace(.925, .970, 37)
END_PHASES = (END_EDGES[:-1] + END_EDGES[1:]) / 2
MIDDLE_BINS = len(MIDDLE_EDGES) - 1
FAST, FASTEST, END, TERMINAL, RANDOM = range(MIDDLE_BINS, MIDDLE_BINS + 5)
SPEED_LOW = np.r_[np.ones(MIDDLE_BINS), 1.5, 1.8, 1., 0., 0.]
SPEED_HIGH = np.r_[np.full(MIDDLE_BINS, 1.5), 1.8, 2., 1.5, np.inf, np.inf]
MIN_MOVING_SPEED = 1e-6
EVENT_META = np.dtype([("sample", "i4"), ("variant", "i4"), ("phase", "f8"), ("pool", "i2"),
                       ("ball_speed", "f4"), ("factor", "f4"), ("width", "f4")])


def apportion(total, weights, rng):
    target = total * np.asarray(weights) / np.sum(weights)
    count = np.floor(target).astype(int)
    order = rng.permutation(len(count))
    count[order[np.argsort(-(target - count)[order], kind="stable")[:total - count.sum()]]] += 1
    return count


class BankBuilder:
    def __init__(self, source, retimed):
        self.dataset = WarehouseEventDataset(source, "multiworld")
        if self.dataset.manifest["version"] != TIMED_VERSION or self.dataset.event_cache is None:
            raise ValueError("build the Warehouse v2 train timing cache before building the bank")
        self.entries = self.dataset._dynamic.entries
        self.names, self.family = np.unique([entry["family"] for entry in self.entries], return_inverse=True)
        self.n = len(self.names)
        self.world_order = np.argsort(self.family, kind="stable")
        self.world_offsets = np.r_[0, np.bincount(self.family).cumsum()]
        self.retimed = Path(retimed)
        self.recipe = json.loads((self.retimed / "manifest.json").read_text())
        self.index = json.loads((self.retimed / "index.json").read_text())
        if (self.index["manifest_identity"] != self.recipe["identity"]
                or self.recipe["source_event_identity"] != identity(self.dataset.manifest)
                or self.recipe["source_snapshot_identity"] != self.dataset._dynamic.snapshot["identity"]
                or self.recipe["recipe"]["tool_offset_m"] != [0., 0., .06]):
            raise ValueError("retimed data does not match the v2 event source")
        self.original_labels = WarehouseEventCollator(self.dataset)
        self.original_labels._prepare()
        self.retimed_labels = WarehouseEventCollator(self.dataset)
        self.retimed_labels.event_cache = None
        self.retimed_labels.cache_training = False
        self.retimed_labels._prepare()
        self.codec = self.original_labels._codec
        self.cache = {name: np.load(self.dataset.event_cache.root / (name + ".npy"), mmap_mode="r")
                      for name in self.dataset.event_cache.files}
        self.p_basis = BSpline(open_uniform_knots(21, 5), np.eye(21), 5)
        self.t_basis = BSpline(open_uniform_knots(8, 3), np.eye(8), 3)
        self.canonical_t_basis = self.codec.z_basis_0.numpy().T.copy()
        self.t_weights = np.ones(2049) / 2048
        self.t_weights[[0, -1]] *= .5

    def spatial_bases(self, phase):
        return self.p_basis(phase), self.p_basis.derivative()(phase)

    def spatial_speed(self, full, spatial_bases):
        p, dp = spatial_bases
        q, qs = p @ full, dp @ full
        jacobian = self.original_labels._kinematics[1]
        q, qs = (torch.from_numpy(np.ascontiguousarray(v.reshape(-1, 7))) for v in (q, qs))
        jac, poses = jacobian(q)
        v, w = point_twist(jac[0], poses[0], qs)
        return (v + torch.linalg.cross(w, .06 * poses[0][:, :3, 2])).norm(dim=-1).numpy().reshape(len(full), -1)

    def scan(self):
        shards = self.index["splits"]["train"]
        total = self.index["summary"]["train"]["events"]
        middle = np.zeros((self.n, MIDDLE_BINS), bool)
        fast = np.zeros((self.n, 2), bool)
        packed = np.empty((total, (len(MIDDLE_PHASES) + 7) // 8), dtype=np.uint8)
        source = np.empty(total, dtype=np.int32)
        z = np.empty((total, 6), dtype=np.float32)
        factor, width = np.empty(total, np.float32), np.empty(total, np.float32)
        flags = np.full(total, -1, dtype=np.int16)
        anchors = np.empty(total, dtype=np.float64)
        cursor = original_end = 0
        tag_phases = np.asarray(self.recipe["recipe"]["phases"])
        phase = np.r_[MIDDLE_PHASES, tag_phases]
        p_bases = self.spatial_bases(phase)
        t_basis = self.t_basis(phase).T.copy()
        error = 0.
        for shard_i, shard in enumerate(shards, 1):
            begin, end = shard["source_range"]
            if begin != original_end:
                raise ValueError("nonconsecutive retiming shards")
            original_end = end
            with h5py.File(self.retimed / shard["file"], "r") as h:
                events = h["events"][:]
                src = h["sources/sample_index"][:]
                families = h["sources/family"].asstr()[:]
                keys = h["sources/sample_key"].asstr()[:]
            if (len(events) != shard["events"] or np.any((src < begin) | (src >= end))
                    or not np.array_equal(families, self.names[self.family[src]])
                    or list(keys) != [self.entries[i]["sample_key"] for i in src]):
                raise ValueError(f"retimed rows differ from source at {shard['file']}")
            if not len(events):
                continue
            spatial = np.concatenate([self.spatial_speed(self.cache["p"][rows], p_bases)
                                      for rows in np.array_split(src, (len(src) + 63) // 64)])
            event_rows = events["source_row"]
            samples = src[event_rows]
            family = self.family[samples]
            raw = self.codec.raw(torch.from_numpy(events["z_tau_r"].copy()).double()).numpy()
            coeff = np.c_[np.zeros((len(events), 2)), raw[:, 1:], raw[:, -1]]
            exp = coeff @ self.canonical_t_basis
            shift = exp.max(axis=1, keepdims=True)
            np.exp(exp - shift, out=exp)
            normalizer = (exp @ self.t_weights)[:, None]
            density = .001 + .999 * np.exp(coeff @ t_basis - shift) / normalizer
            speed = spatial[event_rows] / (events["duration_s"][:, None] * density)
            tag = events["phase"]
            tag_idx = np.searchsorted(tag_phases, tag)
            saved_speed = events["speed_m_s"]
            error = max(error, abs(speed[np.arange(len(events)), len(MIDDLE_PHASES) + tag_idx] - saved_speed).max())
            row = slice(cursor, cursor + len(events))
            source[row], z[row], factor[row], width[row], anchors[row] = (
                samples, events["z_tau_r"], events["factor"], events["width"], tag)
            hits = (speed[:, :len(MIDDLE_PHASES)] >= 1.) & (speed[:, :len(MIDDLE_PHASES)] < 1.5)
            packed[row] = np.packbits(hits, axis=1, bitorder="little")
            i, j = np.nonzero(hits.reshape(len(events), MIDDLE_BINS, 4).any(axis=-1))
            middle[family[i], j] = True
            for pool in (FAST, FASTEST):
                ok = ((tag >= .3) & (tag <= .8) & (saved_speed >= SPEED_LOW[pool])
                      & (saved_speed < SPEED_HIGH[pool]))
                flags[cursor + np.flatnonzero(ok)] = pool
                fast[family[ok], pool - FAST] = True
            cursor += len(events)
            if shard_i % 200 == 0:
                print(f"Scanned {shard_i}/{len(shards)} retiming shards ({cursor:,} variants)", flush=True)
        if cursor != total or original_end != len(self.entries) or error > 3e-6:
            raise ValueError(f"retiming coverage/anchor parity failed: {cursor}, {original_end}, {error}")
        self.packed, self.source, self.z = packed, source, z
        self.factor, self.width, self.anchors, self.flags = factor, width, anchors, flags
        variant_family = self.family[source]
        self.variant_order = np.argsort(variant_family, kind="stable")
        self.variant_offsets = np.r_[0, np.bincount(variant_family, minlength=self.n).cumsum()]
        self.end = self.scan_original_end()
        end_family = np.zeros(self.n, bool)
        end_family[self.family[self.end.any(axis=1)]] = True
        self.eligibility = np.column_stack((middle, fast, end_family))
        print(f"Scanned {total:,} variants, max anchor speed error {error:.3g} m/s", flush=True)

    def scan_original_end(self):
        p_bases = self.spatial_bases(END_PHASES)
        t_basis = self.t_basis(END_PHASES).T.copy()
        result = np.empty((len(self.entries), len(END_PHASES)), bool)
        for start in range(0, len(result), 512):
            batch = slice(start, min(start + 512, len(result)))
            speed_ds = self.spatial_speed(self.cache["p"][batch], p_bases)
            density = (.001 + .999
                       * np.exp(self.cache["coeff"][batch] @ t_basis - self.cache["density_shift"][batch])
                       / self.cache["density_normalizer"][batch])
            speed = speed_ds / (self.cache["times"][batch, -1, None] * density)
            result[batch] = (speed >= 1.) & (speed < 1.5)
        return result

    def assign(self, rng):
        terminal, random, middle, end, fast, fastest = apportion(self.n, (30, 30, 30, 5, 4, 1), rng)
        quota = np.r_[apportion(middle, np.ones(MIDDLE_BINS), rng), fast, fastest, end]
        order = rng.permutation(self.n)
        family, pool = np.nonzero(self.eligibility[order])
        family_node = len(quota) + 1 + np.arange(self.n)
        sink = family_node[-1] + 1
        rows = np.r_[np.zeros(len(quota), int), pool + 1, family_node]
        cols = np.r_[1 + np.arange(len(quota)), family_node[family], np.full(self.n, sink)]
        capacities = np.r_[quota, np.ones(len(family) + self.n, int)]
        graph = coo_matrix((capacities, (rows, cols)), shape=(sink + 1, sink + 1)).tocsr()
        flow = maximum_flow(graph, 0, sink)
        if flow.flow_value != quota.sum():
            filled = flow.flow[0, 1:1+len(quota)].toarray().ravel()
            raise ValueError(f"unique-family quotas infeasible: {np.flatnonzero(filled < quota).tolist()}")
        pool, family = flow.flow[1:1+len(quota), family_node[0]:sink].nonzero()
        assigned = np.full(self.n, -1, dtype=np.int16)
        assigned[order[family]] = pool
        free = rng.permutation(np.flatnonzero(assigned < 0))
        assigned[free[:terminal]], assigned[free[terminal:]] = TERMINAL, RANDOM
        assert len(free) == terminal + random
        return assigned

    @staticmethod
    def original_phase(rng, n):
        i = rng.choice(len(INTERIOR_PROBABILITIES), size=n, p=INTERIOR_PROBABILITIES)
        edges = np.asarray(INTERIOR_EDGES)
        eps = np.finfo(np.float32).eps
        return np.clip(rng.uniform(edges[i], edges[i+1]), eps, 1-eps)

    def choose(self, rng, assigned):
        result = np.zeros(self.n, dtype=EVENT_META)
        result["pool"] = assigned
        result["variant"] = -1
        half_step = np.zeros(self.n)
        for family, pool in enumerate(assigned):
            worlds = self.world_order[self.world_offsets[family]:self.world_offsets[family+1]]
            if pool >= END:
                if pool == END:
                    available = self.end[worlds]
                    point = rng.choice(np.flatnonzero(available.any(axis=0)))
                    result["sample"][family] = rng.choice(worlds[available[:, point]])
                    result["phase"][family] = END_PHASES[point]
                    half_step[family] = (END_EDGES[1] - END_EDGES[0]) / 2
                else:
                    result["sample"][family] = rng.choice(worlds)
                    result["phase"][family] = 1.
                continue
            options = self.variant_order[self.variant_offsets[family]:self.variant_offsets[family+1]]
            if pool < MIDDLE_BINS:
                points = pool * 4 + np.arange(4)
                available = ((self.packed[options[:, None], points // 8] >> (points % 8)) & 1).astype(bool)
                point = rng.choice(np.flatnonzero(available.any(axis=0)))
                options = options[available[:, point]]
                result["phase"][family] = MIDDLE_PHASES[points[point]]
                half_step[family] = (MIDDLE_PHASES[1] - MIDDLE_PHASES[0]) / 2
            else:
                options = options[self.flags[options] == pool]
            sample = rng.choice(np.unique(self.source[options]))
            variant = rng.choice(options[self.source[options] == sample])
            if pool in (FAST, FASTEST):
                result["phase"][family] = self.anchors[variant]
            result["sample"][family], result["variant"][family] = sample, variant
            result["factor"][family], result["width"][family] = self.factor[variant], self.width[variant]
        random = assigned == RANDOM
        result["phase"][random] = self.original_phase(rng, random.sum())
        delta = rng.uniform(-half_step, half_step)
        # Stratify the fixed 40% time mask for the bank while keeping its global count exact.
        strata = [np.flatnonzero(assigned == pool) for pool in (TERMINAL, RANDOM, END, FAST, FASTEST)]
        strata.append(np.flatnonzero(assigned < MIDDLE_BINS))
        mask = np.zeros(self.n, bool)
        for rows, count in zip(strata, apportion(round(TIME_FRACTION*self.n), [len(x) for x in strata], rng)):
            mask[rng.choice(rows, count, replace=False)] = True
        return result, delta, mask

    @staticmethod
    def ball_speed(batch):
        labels = batch["labels"]
        twist = labels["event_twist"]
        offset = .06 * labels["event_pose"][:, :3, 2]
        return (twist[:, :3] + torch.linalg.cross(twist[:, 3:], offset)).norm(dim=-1).numpy()

    def label(self, rng, result, delta, mask, arrays):
        assigned = result["pool"]
        for retimed, labeler in ((False, self.original_labels), (True, self.retimed_labels)):
            eligible = np.flatnonzero((result["variant"] >= 0) == retimed)
            eligible = eligible[np.argsort(result["sample"][eligible], kind="stable")]
            for rows in np.array_split(eligible, (len(eligible)+127)//128):
                phase = result["phase"][rows] + delta[rows]
                low, high = SPEED_LOW[assigned[rows]], SPEED_HIGH[assigned[rows]]
                samples = []
                for row, s in zip(rows, phase):
                    item = self.dataset[int(result["sample"][row]), float(s), bool(mask[row])]
                    if retimed:
                        item["z"] = torch.from_numpy(self.z[result["variant"][row]])
                    samples.append(item)
                for attempt in range(16):
                    batch = labeler(samples)
                    speed = self.ball_speed(batch)
                    random = assigned[rows] == RANDOM
                    bad = (speed < low) | (speed >= high) | (random & (speed <= MIN_MOVING_SPEED))
                    if not bad.any():
                        break
                    bad_random = random & bad
                    adjust = bad & (delta[rows] != 0)
                    delta[rows[adjust]] /= 2
                    phase[adjust] = result["phase"][rows[adjust]] + delta[rows[adjust]]
                    phase[bad_random] = self.original_phase(rng, bad_random.sum())
                    for j in np.flatnonzero(adjust | bad_random):
                        samples[j]["event_phase"].fill_(phase[j])
                else:
                    raise ValueError(f"failed exact speed check for {rows[bad].tolist()}")
                result["phase"][rows], result["ball_speed"][rows] = phase, speed
                arrays["p"][rows] = batch["p"].numpy()
                arrays["z"][rows] = batch["z"].numpy()
                arrays["task"][rows] = joint_event_task(batch["joint_condition"]).numpy()
        if (not np.array_equal(self.family[result["sample"]], np.arange(self.n))
                or not np.array_equal(result["phase"] == 1., assigned == TERMINAL)
                or not np.array_equal(result["ball_speed"] == 0., assigned == TERMINAL)
                or not np.all((result["phase"][assigned < MIDDLE_BINS] > .30)
                              & (result["phase"][assigned < MIDDLE_BINS] < .925))):
            raise ValueError("bank failed family, phase, or stop audit")


@torch.no_grad()
def build(args):
    torch.set_num_threads(args.threads)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    builder = BankBuilder(args.dataset, args.retimed)
    builder.scan()
    with TemporaryDirectory(prefix=".warehouse-bank-", dir=args.output.parent) as temporary:
        root = Path(temporary) / "bank"
        root.mkdir()
        shape = (args.banks, builder.n)
        def array(name, dtype, tail=()):
            return np.lib.format.open_memmap(root / (name + ".npy"), mode="w+", dtype=dtype, shape=shape+tail)
        arrays = {name: array(name, np.float32, tail) for name, tail in ARRAYS.items()}
        trace = array("events", EVENT_META)
        audit = []
        for bank, seed in enumerate(np.random.SeedSequence(args.seed).spawn(args.banks)):
            rng = np.random.default_rng(seed)
            assigned = builder.assign(rng)
            result, delta, mask = builder.choose(rng, assigned)
            builder.label(rng, result, delta, mask, {k: v[bank] for k, v in arrays.items()})
            trace[bank] = result
            audit.append(dict(pool_counts=np.bincount(assigned, minlength=RANDOM+1).tolist(),
                              has_time=int(mask.sum()), speed_at_least_1=int((result["ball_speed"] >= 1).sum()),
                              speed_at_least_15=int((result["ball_speed"] >= 1.5).sum())))
            print(f"Bank {bank+1}/{args.banks} verified ({builder.n:,} unique train families)", flush=True)
        for output in [*arrays.values(), trace]:
            output.flush()
        metadata = dict(version=BANK_VERSION, source_event_identity=identity(builder.dataset.manifest),
                        retimed_identity=builder.recipe["identity"], banks=args.banks, families=builder.n,
                        seed=args.seed, mid_edges=MIDDLE_EDGES.tolist(), high_phase=[.3, .8],
                        end_phase=[.925, .97], moving_threshold_m_s=MIN_MOVING_SPEED,
                        pool_ids=dict(fast=FAST, fastest=FASTEST, end=END, terminal=TERMINAL, random=RANDOM),
                        allocation_margins=dict(eligible_families=builder.eligibility.sum(axis=0).tolist()),
                        audit=audit, files={p.name: dict(size=p.stat().st_size, sha256=sha256_file(p))
                                            for p in root.glob("*.npy")})
        metadata["identity"] = identity(metadata)
        (root / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if args.output.exists():
            raise FileExistsError(args.output)
        root.rename(args.output)
    print(f"{args.output}: {args.banks*builder.n:,} frozen JD examples", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("logs/warehouse-event-data/v2"))
    parser.add_argument("--retimed", type=Path,
                        default=Path("data_trajectories_spacetime/Warehouse-Event-v2-LocalRetiming-v1"))
    parser.add_argument("--output", type=Path, default=Path("logs/warehouse-event-data/v2-mixed-v1"))
    parser.add_argument("--banks", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.banks, args.threads) < 1 or args.seed < 0:
        parser.error("banks and threads must be positive and seed nonnegative")
    build(args)


if __name__ == "__main__":
    main()
