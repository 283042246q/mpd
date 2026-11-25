"""Shared trajectory and file format for planning and IsaacLab playback."""

import json
import os
from pathlib import Path

import numpy as np
from scipy.interpolate import BPoly


def write_json(path, data):
    temp = path.with_suffix(".inprogress")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def save_trajectory(path, times, positions, velocities, accelerations):
    temp = path.with_suffix(".inprogress")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, times=times, q=positions, dq=velocities, ddq=accelerations)
    os.replace(temp, path)


class Trajectory:
    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as arrays:
            self.times = arrays["times"].astype(np.float64)
            states = [arrays[k].astype(np.float64) for k in ("q", "dq", "ddq")]
        t = self.times
        if (
            t.ndim != 1
            or len(t) < 2
            or t[0] != 0
            or not np.isfinite(t).all()
            or not (np.diff(t) > 0).all()
            or any(x.shape != (len(t), 7) or not np.isfinite(x).all() for x in states)
        ):
            raise ValueError("invalid dual-Panda trajectory")
        self.polynomial = BPoly.from_derivatives(t, np.stack(states, axis=1))
        self.duration = float(t[-1])

    def __call__(self, times):
        return self.polynomial(np.clip(times, 0, self.duration))

    def max_joint_speed_bound(self):
        # Bernstein coefficients bound the derivative on each polynomial span.
        return np.abs(self.polynomial.derivative().c).max(axis=(0, 1))
