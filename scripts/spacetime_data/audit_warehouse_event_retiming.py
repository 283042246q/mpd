"""Measure speed coverage from fixed-path Warehouse Event tau_r retiming.

Run as a module. Reads source trajectories and forecasts without modifying them.
Each trial uses the same original path, world, and event phase for all methods.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import fcntl
import json
from pathlib import Path
import sqlite3

import h5py
import numpy as np
from scipy.interpolate import BSpline
import torch
import torchkin

from mpd.datasets.spacetime_legacy import open_uniform_knots
from mpd.datasets.spacetime_schema import load_panda_robot_bundle, sha256_file
from mpd.datasets.warehouse_event_dataset import TIMED_VERSION, WarehouseEventDataset, point_twist
from mpd.datasets.warehouse_joint_dataset import atomic_json, identity
from mpd.parametric_trajectory.joint_timing_codec import CODEC_CONTRACT, JointTimingCodec
from mpd.parametric_trajectory.normalized_timing import (
    NormalizedTimingSplineNumpy, decode_shape_latent, duration_to_logit,
)
from scripts.spacetime_data.refit_warehouse_eegoal import read_forecast
from scripts.spacetime_data.warehouse_world import WarehouseCollision, interaction_audit


REPO = Path(__file__).resolve().parents[2]
DEFAULT_PHASES = (0.025, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.975)
WIDTH_EDGES = (0., .025, .05, .10, .20, .40, .60, .80, 1.)
FACTOR_EDGES = (1., 1.25, 1.5, 2., 3., 4., 5.)


def select_paths(dataset, count, seed):
    by_family = {}
    for index, row in enumerate(dataset._dynamic.entries):
        by_family.setdefault(row["family"], []).append(index)
    families = sorted(by_family)
    if count > len(families):
        raise ValueError(f"need {count} independent families, found {len(families)}")
    rng = np.random.default_rng(seed)
    selected = rng.choice(families, size=count, replace=False)
    return sorted(int(rng.choice(by_family[family])) for family in selected)


def local_fit(grid, basis, event_basis, phase, width):
    """Fit a centered cosine bump in log(dt/ds), anchored at the event."""
    x = np.abs(grid - phase) / (width / 2)
    bump = (1 + np.cos(np.pi * x.clip(max=1))) / 2
    # T will set log speedup at the event, so remove that row's intercept.
    weight = np.where(x < 1, 1., 2.)
    design = (basis - event_basis) * weight[:, None]
    target = (1 - bump) * weight
    # Positive log-density change away from the event gives a relative speedup at it.
    delta, *_ = np.linalg.lstsq(design, target, rcond=None)
    return delta


def measured_support(grid, factors, event_phase, threshold):
    """Length of the connected phase interval containing the event above threshold."""
    index = int(np.searchsorted(grid, event_phase))
    if factors[index] < threshold:
        return 0., event_phase, event_phase
    left = np.flatnonzero(factors[:index] < threshold)
    right = np.flatnonzero(factors[index + 1:] < threshold)
    lo, hi = float(grid[0]), float(grid[-1])
    if left.size:
        i = left[-1]
        lo = np.interp(threshold, factors[i:i + 2], grid[i:i + 2])
    if right.size:
        i = index + right[0]
        hi = np.interp(threshold, factors[i:i + 2][::-1], grid[i:i + 2][::-1])
    return float(hi - lo), float(lo), float(hi)


class RetimingAudit:
    def __init__(self, args, normalization, bundle):
        self.args, self.bundle = args, bundle
        self.codec = JointTimingCodec(normalization, "tau_r", bundle.dq_max, bundle.ddq_max).double()
        self.timing = NormalizedTimingSplineNumpy(num_phase_points=CODEC_CONTRACT["codec_grid_size"])
        self.grid = self.timing.phase
        self.phases = np.asarray(args.phases)
        self.timing_knots = open_uniform_knots(8, 3)
        self.space_knots = open_uniform_knots(21, 5)
        self.knots = np.unique(np.r_[self.timing_knots, self.space_knots])
        self.basis = BSpline(self.timing_knots, np.eye(8), 3)
        self.event_basis = self.basis(self.phases)
        expansion = decode_shape_latent(np.eye(5)).T
        self.local_deltas = {
            (i, width): local_fit(self.grid, self.timing.basis @ expansion, event_row @ expansion, phase, width)
            for i, (phase, event_row) in enumerate(zip(self.phases, self.event_basis))
            for width in args.widths
        } if "local" in args.methods else {}
        robot = torchkin.Robot.from_urdf_file(str(bundle.urdf_path), dtype=torch.float64)
        _, _, self.jacobian = torchkin.get_forward_kinematics_fns(robot, [bundle.ee_link])
        self.collision = WarehouseCollision(args.device, margin=args.margin, chunk_size=args.collision_chunk)
        self.static_grid = None
        self.centers = None
        self.world_loaded = False

    def normalized_density(self, shape, timing, basis):
        g = basis @ decode_shape_latent(shape)
        shift = timing.log_density.max()
        normalizer = np.trapz(np.exp(timing.log_density - shift), self.grid)
        return .001 + .999 * np.exp(g - shift) / normalizer

    def position_valid(self, q):
        return np.isfinite(q).all() and (q >= self.bundle.q_min - 1e-6).all() and (
            q <= self.bundle.q_max + 1e-6).all()

    def ratios(self, qs, qss, u, us):
        dq = qs / u[:, None]
        ddq = qss / u[:, None]**2 - dq * (us / u**2)[:, None]
        return float(np.max(np.abs(dq) / self.bundle.dq_max)), float(np.max(np.abs(ddq) / self.bundle.ddq_max))

    def collision_failure(self, distances, count):
        # +inf is expected for an empty dynamic world only.
        active = distances if count else distances[:2]
        if not np.isfinite(active).all():
            return "invalid_clearance"
        for value, reason in zip(active, ("static_collision", "self_collision", "dynamic_collision")):
            if value <= self.args.margin:
                return reason
        return None

    def collision_check(self, forecast, q_grid, times, q_extra, extra_times):
        count = len(forecast.shape)
        if self.static_grid is None:
            self.static_grid = self.collision.clearances(q_grid).amin(dim=0).cpu().numpy()
        minima = self.static_grid.copy()
        reason = self.collision_failure(minima, 0)
        if reason:
            return minima, reason
        if count:
            if not self.world_loaded:
                self.collision.set_worlds([forecast])
                self.world_loaded = True
            if self.centers is None:
                self.centers = self.collision.centers(q_grid)
            t = torch.as_tensor(times, **self.collision.tensor_args)
            radii = self.collision.robot.link_collision_spheres_radii
            distances = []
            for start in range(0, len(t), self.collision.chunk_size):
                end = start + self.collision.chunk_size
                part = t[start:end]
                query = torch.zeros_like(part, dtype=torch.long)
                distances.append(self.collision.worlds.clearance(self.centers[start:end], radii, part, query).amin())
            minima[2] = torch.stack(distances).amin().item()
            reason = self.collision_failure(minima, count)
            if reason:
                return minima, reason
        dynamic = dict(times=extra_times, query_ids=np.zeros(len(q_extra), dtype=np.int64)) if count else {}
        minima = np.minimum(minima, self.collision.clearances(q_extra, **dynamic).amin(dim=0).cpu().numpy())
        return minima, self.collision_failure(minima, count)

    def record_support(self, trial, base_density, density, full_base, full_new):
        phase = trial["phase"]
        grid = np.unique(np.r_[self.grid, phase])
        factor = full_base / full_new
        width, lo, hi = measured_support(grid, factor, phase, self.args.measure_factor)
        trial.update(achieved_factor=float(base_density / density), measured_width=width,
                     measured_lo=lo, measured_hi=hi)
        if trial["method"] == "local":
            outside = np.abs(grid - phase) > trial["width"] / 2
            trial["outside_speedup_fraction"] = float(np.trapz(
                (outside & (factor >= self.args.measure_factor)).astype(float), grid))

    def check_candidate(self, trial, shape, duration, phase_id, data, forecast):
        """Validate the proposed timing, then recheck what the saved float32 z decodes to."""
        phase = trial["phase"]
        if not np.isfinite(duration) or duration <= 0:
            return "nonfinite_timing"
        timing = self.timing.evaluate(shape)
        rho = timing.density
        rhos = timing.density_s
        event_rho = self.normalized_density(shape, timing, self.event_basis[phase_id])
        base_u = data["event_u"][phase_id]
        support_grid = np.unique(np.r_[self.grid, phase])
        event_index = np.searchsorted(support_grid, phase)

        def on_support(grid_u, event_u):
            values = np.interp(support_grid, self.grid, grid_u)
            values[event_index] = event_u
            return values

        support_base = on_support(data["baseline_u"], base_u)
        event_u = duration * event_rho
        self.record_support(trial, base_u, event_u, support_base, on_support(duration * rho, event_u))
        trial["duration_s"] = float(duration)
        v_unit, a_unit = self.ratios(data["qs"], data["qss"], rho, rhos)
        if not np.isfinite([v_unit, a_unit]).all():
            return "nonfinite_timing"
        v_ratio, a_ratio = v_unit / duration, a_unit / duration**2
        trial.update(velocity_ratio=float(v_ratio), acceleration_ratio=float(a_ratio))
        if duration > forecast.horizon or duration > CODEC_CONTRACT["duration_max"]:
            return "horizon"
        if duration < CODEC_CONTRACT["duration_min"]:
            return "duration_floor"
        if v_ratio > self.args.limit_ratio or a_ratio > self.args.limit_ratio:
            return "velocity_limit" if v_ratio > self.args.limit_ratio else "acceleration_limit"
        tmin = max(CODEC_CONTRACT["duration_min"], v_unit, np.sqrt(a_unit))
        tau, _, clipped = duration_to_logit(duration, tmin, CODEC_CONTRACT["duration_max"])
        if clipped or not np.isfinite(tau):
            return "tau_not_encodable"
        raw_timing = torch.tensor(np.r_[tau, shape], dtype=torch.float64)
        z = ((raw_timing - self.codec.target_mean) / self.codec.target_std).float()
        if not torch.isfinite(z).all():
            return "tau_not_encodable"
        context = self.codec.prepare(data["full"], z[None, :], spatial=data["spatial"])
        times = context["times"][0].numpy()
        if not np.isfinite(times).all() or not (np.diff(times) > 0).all():
            return "nonfinite_timing"
        trial["duration_s"] = float(times[-1])
        if abs(times[-1] - duration) > 1e-4:
            return "codec_duration_mismatch"
        if times[-1] > forecast.horizon + 1e-8:
            return "horizon"
        event = self.codec.evaluate(context, [phase])
        event_u = event.u.item()
        self.record_support(trial, base_u, event_u, support_base, on_support(context["u"][0].numpy(), event_u))
        speed = trial["original_speed_m_s"] * trial["achieved_factor"]
        t_event = event.time_from_start.item()
        t_post = float(times[-1] - t_event)
        trial.update(speed_m_s=float(speed), event_time_s=t_event, time_after_event_s=t_post,
                     timing_decoded=True)
        if not self.args.speed_band[0] <= speed < self.args.speed_band[1]:
            return "decoded_speed_outside_band"
        if t_event < self.args.min_pre_time or t_post < self.args.min_post_time:
            return "event_time_margin"
        if not self.args.allow_noninteracting_worlds and not interaction_audit(
            forecast, times[-1]
        )["all_objects_interact_during_execution"]:
            return "interaction_outside_execution"
        # Check knots and the event in addition to the canonical phase grid and a
        # physical-time grid against the original world clock.
        forecast_times = forecast.times[(forecast.times > 0) & (forecast.times < times[-1])]
        dt = min(self.args.collision_dt, 0.02 / max(.1, v_ratio * self.bundle.dq_max.max()))
        uniform_times = np.linspace(0., times[-1], int(np.ceil(times[-1] / dt)) + 1)
        extra_phase = np.unique(np.r_[phase, self.knots, np.interp(
            np.r_[uniform_times, forecast_times], times, self.grid)])
        # Reuse exact SciPy spline bases; the codec still decodes the timing.
        q, qs, qss = [spline(extra_phase) for spline in data["splines"]]
        shape = self.codec.raw(z.double())[1:].numpy()
        timing = self.timing.evaluate(shape)
        b = self.basis(extra_phase)
        density = self.normalized_density(shape, timing, b)
        gs = self.basis.derivative()(extra_phase) @ decode_shape_latent(shape)
        u = times[-1] * density
        us = times[-1] * (density - .001) * gs
        v1, a1 = self.ratios(data["qs"], data["qss"], context["u"][0].numpy(), context["us"][0].numpy())
        v2, a2 = self.ratios(qs, qss, u, us)
        trial.update(velocity_ratio=max(v1, v2), acceleration_ratio=max(a1, a2))
        if not self.position_valid(data["q"]) or not self.position_valid(q):
            return "position_limit"
        if not np.isfinite([v1, v2, a1, a2]).all():
            return "nonfinite_timing"
        if trial["velocity_ratio"] > self.args.limit_ratio:
            return "velocity_limit"
        if trial["acceleration_ratio"] > self.args.limit_ratio:
            return "acceleration_limit"
        minima, reason = self.collision_check(forecast, data["q"], times, q, np.interp(extra_phase, self.grid, times))
        trial["clearance_m"] = [float(v) if np.isfinite(v) else None for v in minima]
        if reason:
            return reason
        trial["z_tau_r"] = z.tolist()
        return "accepted"

    @torch.no_grad()
    def run_path(self, row, forecast):
        self.static_grid, self.centers, self.world_loaded = None, None, False
        codec = self.codec
        q_start = row["q_start"].double() * codec.q_std + codec.q_mean
        full = codec.full_path(row["p"][None].double(), q_start[None])
        spatial = codec.prepare_spatial(full)
        context = codec.prepare(full, row["z"][None], spatial=spatial)
        shape = codec.raw(row["z"].double())[1:].numpy()
        original_duration = context["duration"].item()
        event = codec.evaluate(context, self.phases)
        jac, poses = self.jacobian(event.q[0])
        hand, angular = point_twist(jac[0], poses[0], event.dq[0])
        offset = poses[0][:, :3, 2] * self.args.ball_offset
        original_speed = (hand + torch.linalg.cross(angular, offset)).norm(dim=-1).numpy()
        event_u = event.u[0].numpy()
        spatial_spline = BSpline(self.space_knots, full[0].numpy(), 5)
        data = dict(full=full, spatial=spatial, baseline_u=context["u"][0].numpy(), event_u=event_u,
                    splines=(spatial_spline, spatial_spline.derivative(), spatial_spline.derivative(2)),
                    **{key: spatial[key][0].numpy() for key in ("q", "qs", "qss")})

        trials = []
        for i, (phase, speed) in enumerate(zip(self.phases, original_speed)):
            for method in self.args.methods:
                widths = (1.,) if method == "global" else self.args.widths
                for width in widths:
                    for factor in self.args.factors:
                        target = float(speed * factor)
                        trial = dict(phase=float(phase), method=method, width=width, factor=factor,
                                     original_speed_m_s=float(speed), target_speed_m_s=target)
                        if not self.args.speed_band[0] <= target < self.args.speed_band[1]:
                            trial["status"] = "target_speed_outside_band"
                        else:
                            if method == "global":
                                candidate_shape, duration = shape, original_duration / factor
                            else:
                                candidate_shape = shape + np.log(factor) * self.local_deltas[i, width]
                                timing = self.timing.evaluate(candidate_shape)
                                rho_event = self.normalized_density(candidate_shape, timing, self.event_basis[i])
                                duration = float(event_u[i] / (factor * rho_event))
                            trial["status"] = self.check_candidate(trial, candidate_shape, duration, i, data, forecast)
                        trials.append(trial)
        return trials


class Counts:
    """Denominators for both the full sweep and candidates in the target band."""
    def __init__(self):
        self.status = Counter()
        self.families = set()
        self.accepted_families = set()
        self.new_families = set()
        self.original_high_families = set()
        self.new_attempts = self.new_in_band = self.new_accepted = 0
        self.width_sum = self.outside_sum = 0.
        self.measured = self.outside_measured = 0

    def add(self, index, trial, speed_band):
        status = trial["status"]
        self.status[status] += 1
        self.families.add(index)
        original_speed = trial["original_speed_m_s"]
        if speed_band[0] <= original_speed < speed_band[1]:
            self.original_high_families.add(index)
        if status == "accepted":
            self.accepted_families.add(index)
        if original_speed < speed_band[0]:
            self.new_attempts += 1
            self.new_in_band += status != "target_speed_outside_band"
            if status == "accepted":
                self.new_accepted += 1
                self.new_families.add(index)
        if "measured_width" in trial:
            self.measured += 1
            self.width_sum += trial["measured_width"]
        if "outside_speedup_fraction" in trial:
            self.outside_measured += 1
            self.outside_sum += trial["outside_speedup_fraction"]

    def result(self):
        total = sum(self.status.values())
        in_band = total - self.status["target_speed_outside_band"]
        accepted = self.status["accepted"]
        return dict(attempts=total, target_in_band=in_band, accepted=accepted,
                    pass_rate=accepted / total if total else None,
                    pass_rate_given_target_in_band=accepted / in_band if in_band else None,
                    families=len(self.families), accepted_families=len(self.accepted_families),
                    original_in_band_families=len(self.original_high_families),
                    new_attempts=self.new_attempts, new_target_in_band=self.new_in_band,
                    new_accepted=self.new_accepted, new_accepted_families=len(self.new_families),
                    mean_measured_width=self.width_sum / self.measured if self.measured else None,
                    mean_outside_speedup_fraction=(self.outside_sum / self.outside_measured
                                                   if self.outside_measured else None),
                    statuses=dict(sorted(self.status.items())))


def bin_label(value, edges, *, tolerance=0.):
    closest = min(edges, key=lambda edge: abs(value - edge))
    if abs(value - closest) <= tolerance:
        value = closest
    i = int(np.searchsorted(edges, value, side="right")) - 1
    if i < 0:
        return f"<{edges[0]:g}"
    if i >= len(edges) - 1:
        return f">={edges[-1]:g}"
    return f"[{edges[i]:g},{edges[i+1]:g})"


def write_table(output, name, fields, groups):
    rows = [dict(zip(fields, key), **counts.result()) for key, counts in sorted(groups.items())]
    reasons = sorted({reason for row in rows for reason in row["statuses"]})
    count_fields = [key for key in Counts().result() if key != "statuses"]
    with (output / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*fields, *count_fields, *[f"n_{r}" for r in reasons]])
        writer.writeheader()
        for row in rows:
            statuses = row.pop("statuses")
            writer.writerow(dict(row, **{f"n_{r}": statuses.get(r, 0) for r in reasons}))


def export_results(output, db, speed_band):
    requested, by_phase, measured, by_obstacles = {}, {}, {}, {}
    overall = Counts()
    with (output / "accepted_events.jsonl").open("w") as accepted:
        for sample_index, family, sample_key, obstacles, results in db.execute(
            "SELECT sample_index, family, sample_key, obstacles, results FROM paths ORDER BY sample_index"
        ):
            for trial in json.loads(results):
                method, phase, width, factor = (trial[k] for k in ("method", "phase", "width", "factor"))
                groups = [
                    (requested, (method, phase, width, factor)),
                    (by_phase, (phase,)),
                    (by_obstacles, (method, obstacles, width, factor)),
                ]
                if "measured_width" in trial:
                    groups.append((measured, (method, phase, bin_label(trial["measured_width"], WIDTH_EDGES),
                                              bin_label(trial["achieved_factor"], FACTOR_EDGES, tolerance=1e-5))))
                overall.add(sample_index, trial, speed_band)
                for table, key in groups:
                    if key not in table:
                        table[key] = Counts()
                    table[key].add(sample_index, trial, speed_band)
                if trial["status"] == "accepted":
                    json.dump(dict(trial, sample_index=sample_index, family=family, sample_key=sample_key,
                                   obstacle_count=obstacles), accepted, allow_nan=False, separators=(",", ":"))
                    accepted.write("\n")
    write_table(output, "by_requested.csv", ("method", "phase", "requested_width", "requested_factor"), requested)
    write_table(output, "by_measured.csv", ("method", "phase", "width_bin", "factor_bin"), measured)
    write_table(output, "by_obstacles.csv", ("method", "obstacle_count", "requested_width", "requested_factor"),
                by_obstacles)
    write_table(output, "phase_coverage.csv", ("phase",), by_phase)
    atomic_json(output / "summary.json", overall.result())


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("logs/warehouse-event-data/v2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=6000, help="one trajectory per randomly selected train family")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", help="collision device, e.g. cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--collision-chunk", type=int, default=512)
    parser.add_argument("--methods", choices=("global", "local"), nargs="+", default=("global", "local"))
    parser.add_argument("--phases", type=float, nargs="+", default=DEFAULT_PHASES)
    parser.add_argument("--widths", type=float, nargs="+", default=(.08, .20, .40),
                        help="local cosine-window full widths in normalized phase")
    parser.add_argument("--factors", type=float, nargs="+", default=(1.25, 1.5, 2., 3., 4.))
    parser.add_argument("--speed-band", type=float, nargs=2, default=(1., 2.), metavar=("LOW", "HIGH"))
    parser.add_argument("--ball-offset", type=float, default=.06, help="offset in metres along the hand +z axis")
    parser.add_argument("--measure-factor", type=float, default=1.05,
                        help="minimum speed ratio when measuring the accelerated phase interval")
    parser.add_argument("--limit-ratio", type=float, default=.90, help="maximum fraction of configured dq/ddq limits")
    parser.add_argument("--margin", type=float, default=.005, help="minimum collision clearance in metres")
    parser.add_argument("--collision-dt", type=float, default=.01, help="maximum collision sampling step in seconds")
    parser.add_argument("--min-pre-time", type=float, default=0.)
    parser.add_argument("--min-post-time", type=float, default=0.)
    parser.add_argument("--allow-noninteracting-worlds", action="store_true",
                        help="skip the source's obstacle-interaction-time filter while still checking collisions")
    parser.add_argument("--progress-every", type=int, default=50)
    args = parser.parse_args()
    floats = [*args.phases, *args.widths, *args.factors, *args.speed_band, args.ball_offset, args.measure_factor,
              args.limit_ratio, args.margin, args.collision_dt, args.min_pre_time, args.min_post_time]
    if not np.isfinite(floats).all():
        parser.error("all numeric settings must be finite")
    if min(args.samples, args.cpu_threads, args.collision_chunk, args.progress_every) < 1 or args.seed < 0:
        parser.error("counts must be positive and seed must be nonnegative")
    for name in ("methods", "phases", "widths", "factors", "speed_band"):
        values = getattr(args, name)
        if len(set(values)) != len(values):
            parser.error(f"{name} must be unique")
        setattr(args, name, list(values))
    if not all(0 < x < 1 for x in args.phases) or not all(0 < x <= 1 for x in args.widths):
        parser.error("event phases must be interior and widths must be in (0, 1]")
    if not all(1 < x <= 20 for x in args.factors) or args.measure_factor <= 1:
        parser.error("factors must be in (1, 20] and measure-factor must be greater than 1")
    if not 0 < args.speed_band[0] < args.speed_band[1] or not 0 < args.limit_ratio <= 1:
        parser.error("use a positive increasing speed band and a limit ratio in (0, 1]")
    if not 1e-4 <= args.collision_dt <= .01 or min(args.margin, args.min_pre_time, args.min_post_time) < 0:
        parser.error("collision-dt must be in [0.0001, 0.01] and margins/time windows nonnegative")
    return args


def run(args, dataset, bundle, output):
    source = dataset._dynamic
    for name, digest in source.snapshot["static_geometry_hashes"].items():
        path = REPO / "mpd/torch_robotics/torch_robotics/environments" / name
        if sha256_file(path) != digest:
            raise ValueError(f"static Warehouse geometry differs from snapshot: {name}")
    selected = select_paths(dataset, args.samples, args.seed)
    settings = {k: v for k, v in vars(args).items() if k not in ("output", "dataset", "progress_every")}
    plan = dict(schema="warehouse_event_retiming_audit_v1", settings=settings, codec=CODEC_CONTRACT,
                script_sha256=sha256_file(Path(__file__)), split="train",
                dataset_identity=identity(dataset.manifest), snapshot_identity=source.snapshot["identity"],
                selected_sample_indices=selected)
    manifest = output / "manifest.json"
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists():
            if json.loads(manifest.read_text()) != plan:
                raise ValueError("output belongs to a different audit; use the original arguments or a new directory")
        else:
            if any(p.name != ".lock" for p in output.iterdir()):
                raise ValueError("choose an empty output directory")
            atomic_json(manifest, plan)

        with sqlite3.connect(output / "trials.sqlite") as db:
            db.execute("""CREATE TABLE IF NOT EXISTS paths (
                sample_index INTEGER PRIMARY KEY, family TEXT, sample_key TEXT, obstacles INTEGER, results TEXT)""")
            done = {index for (index,) in db.execute("SELECT sample_index FROM paths")}
            pending = [index for index in selected if index not in done]
            if pending:
                audit = RetimingAudit(args, source.normalization, bundle)
                shard = None
                shard_path = None
                try:
                    for completed, index in enumerate(pending, len(done) + 1):
                        entry = source.entries[index]
                        if entry["file"] != shard_path:
                            if shard is not None:
                                shard.close()
                            shard_path = entry["file"]
                            shard = h5py.File(shard_path, "r")
                        forecast = read_forecast(shard[entry["group"]])
                        trials = audit.run_path(dataset[index], forecast)
                        db.execute("INSERT INTO paths VALUES (?, ?, ?, ?, ?)",
                                   (index, entry["family"], entry["sample_key"], len(forecast.shape),
                                    json.dumps(trials, allow_nan=False, separators=(",", ":"))))
                        if completed % 20 == 0:
                            db.commit()
                        if completed % args.progress_every == 0 or completed == len(selected):
                            print(f"{completed}/{len(selected)} families audited", flush=True)
                finally:
                    if shard is not None:
                        shard.close()
            db.commit()
            export_results(output, db, args.speed_band)
    print(f"Report: {output / 'summary.json'}", flush=True)


def main():
    args = get_args()
    torch.set_num_threads(args.cpu_threads)
    bundle = load_panda_robot_bundle(REPO)
    dataset = WarehouseEventDataset(args.dataset, "multiworld", "train", use_event_cache=False)
    try:
        if dataset.manifest["version"] != TIMED_VERSION or dataset.manifest["robot_hashes"] != bundle.hashes:
            raise ValueError("expected Warehouse Event v2 with matching Panda assets")
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)
        run(args, dataset, bundle, output)
    finally:
        dataset._dynamic.close()


if __name__ == "__main__":
    main()
