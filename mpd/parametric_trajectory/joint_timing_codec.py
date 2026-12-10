"""Differentiable canonical-grid codecs; query resolution never changes T."""

import numpy as np
from scipy.interpolate import BSpline
import torch
from torch import nn
import torch.nn.functional as F

from mpd.datasets.spacetime_legacy import open_uniform_knots
from mpd.parametric_trajectory.timing_spline import TimingSplineEvaluation
from mpd.parametric_trajectory.tau_r_dimension import tau_r_knots

CODEC_CONTRACT = dict(
    version="joint_timing_v1",
    codec_grid_size=2049,
    spatial_points=21,
    spatial_degree=5,
    timing_points=8,
    timing_degree=3,
    duration_min=2.0,
    duration_max=14.0,
    u_min=0.05,
    density_floor=0.001,
    integration="trapezoid_linear_cumulative",
)


class JointTimingCodec(nn.Module):
    def __init__(self, normalization, representation, velocity_limits, acceleration_limits):
        super().__init__()
        if representation not in ("c", "tau_r"):
            raise ValueError("representation must be c or tau_r")
        self.representation = representation
        dim = len(normalization[representation]["mean"])
        if len(normalization[representation]["std"]) != dim or (representation == "c" and dim != 6):
            raise ValueError("invalid timing normalization dimension")
        timing_knots = tau_r_knots(dim)
        for name, value in dict(
            q_mean=normalization["q_mean"],
            q_std=normalization["q_std"],
            target_mean=normalization[representation]["mean"],
            target_std=normalization[representation]["std"],
            velocity_limits=velocity_limits,
            acceleration_limits=acceleration_limits,
        ).items():
            value = torch.as_tensor(value, dtype=torch.float64)
            if not torch.isfinite(value).all() or (name.endswith(("std", "limits")) and (value <= 0).any()):
                raise ValueError("invalid codec normalization or limits")
            self.register_buffer(name, value)
        phase = np.linspace(0, 1, 2049)
        self.register_buffer("phase", torch.tensor(phase))
        self.register_buffer("timing_knots", torch.tensor(timing_knots))
        for name, count, degree in (("p", 21, 5), ("z", dim + 2, 3)):
            knots = timing_knots if name == "z" else open_uniform_knots(count, degree)
            basis = BSpline(knots, np.eye(count), degree)
            for order in range(3 if name == "p" else 2):
                self.register_buffer(f"{name}_basis_{order}", torch.tensor(basis.derivative(order)(phase)))

    def raw(self, z):
        return z * self.target_std.to(z) + self.target_mean.to(z)

    def full_path(self, p, q_start):
        p = p * self.q_std.to(p) + self.q_mean.to(p)
        qs = q_start.to(p).reshape(-1, 1, 7).expand(len(p), 3, 7)
        return torch.cat((qs, p[:, :-1], p[:, -1:].expand(-1, 3, -1)), dim=1)

    def prepare_spatial(self, full_path):
        """Canonical geometry, reusable while the spatial controls are unchanged."""
        p = full_path.double()
        q, qs, qss = [torch.einsum("sh,bhd->bsd", getattr(self, f"p_basis_{i}").to(p), p) for i in range(3)]
        return dict(p=p, q=q, qs=qs, qss=qss)

    def prepare(self, full_path, z, *, spatial=None, minimum_duration=None):
        # The fixed-path training cache can supply Tmin without re-evaluating
        # spatial derivatives on the canonical grid for every event.
        p = full_path.double()
        raw = self.raw(z.double())
        phase = self.phase.to(p)
        if self.representation == "c":
            coeff = raw[:, [0, 0, 1, 2, 3, 4, 5, 5]]
        else:
            zero = raw[:, :1] * 0
            coeff = torch.cat((zero, zero, raw[:, 1:], raw[:, -1:]), -1)
        g, gs = [coeff @ getattr(self, f"z_basis_{i}").to(p).T for i in range(2)]
        tmin = None
        density = {}
        if self.representation == "c":
            u, us = 0.05 + F.softplus(g), g.sigmoid() * gs
        else:
            shift = g.amax(-1, keepdim=True)
            expg = torch.exp(g - shift)
            normalizer = torch.trapezoid(expg, phase, dim=-1)[:, None]
            unit = expg / normalizer
            density = dict(density_shift=shift, density_normalizer=normalizer)
            rho, rhos = 0.001 + 0.999 * unit, 0.999 * unit * gs
            if minimum_duration is None:
                spatial = self.prepare_spatial(p) if spatial is None else spatial
                qs, qss = spatial["qs"], spatial["qss"]
                vel = qs / rho[..., None]
                acc = qss / rho[..., None] ** 2 - qs * rhos[..., None] / rho[..., None] ** 3
                tv = (vel.abs() / self.velocity_limits.to(p)).flatten(1).amax(-1)
                ta = (acc.abs() / self.acceleration_limits.to(p)).flatten(1).amax(-1).clamp_min(1e-12).sqrt()
                tmin = torch.maximum(tv, ta).clamp_min(2.0)
            else:
                tmin = minimum_duration.to(p)
            duration = tmin + (14.0 - tmin).clamp_min(0) * raw[:, 0].sigmoid()
            u, us = duration[:, None] * rho, duration[:, None] * rhos
        increments = 0.5 * (u[:, :-1] + u[:, 1:]) * torch.diff(phase)
        times = torch.cat((u[:, :1] * 0, increments.cumsum(-1)), -1)
        if spatial is None:
            spatial = self.prepare_spatial(p) if minimum_duration is None else {"p": p}
        return dict(spatial, coeff=coeff, u=u, us=us, times=times, tmin=tmin,
                    duration=times[:, -1], **density)

    @staticmethod
    def interpolate(x, grid, values):
        upper = torch.searchsorted(grid.contiguous(), x.contiguous(), right=True).clamp(1, grid.shape[-1] - 1)
        lower = upper - 1
        lo, hi = torch.gather(grid, -1, lower), torch.gather(grid, -1, upper)
        weight = (x - lo) / (hi - lo).clamp_min(torch.finfo(x.dtype).eps)
        return torch.gather(values, -1, lower) * (1 - weight) + torch.gather(values, -1, upper) * weight

    @staticmethod
    def basis(s, count, degree, *, knots=None):
        """Cox-de Boor and analytic derivatives on arbitrary batched phase grids."""
        knots = torch.as_tensor(open_uniform_knots(count, degree) if knots is None else knots,
                                dtype=s.dtype, device=s.device)
        # At s=1 use the left limit, then explicitly set the endpoint basis.
        x = s.clamp(0, 1 - torch.finfo(s.dtype).eps)[..., None]
        levels = [((x >= knots[:-1]) & (x < knots[1:])).to(s.dtype)]
        for d in range(1, degree + 1):
            n = len(knots) - d - 1
            left = knots[d : d + n] - knots[:n]
            right = knots[d + 1 : d + 1 + n] - knots[1 : 1 + n]
            a = torch.where(left > 0, (x - knots[:n]) / left.clamp_min(1e-30), 0)
            b = torch.where(right > 0, (knots[d + 1 : d + 1 + n] - x) / right.clamp_min(1e-30), 0)
            levels.append(a * levels[-1][..., :n] + b * levels[-1][..., 1 : n + 1])
        # Build only the derivative levels needed below. A nested recursive
        # function would capture itself and keep knots/levels (and their GPU
        # autograd graphs) alive until Python's cyclic garbage collector runs.
        max_order = 2 if degree == 5 else 1
        result = [levels[degree]]
        derivatives = levels
        for order in range(1, max_order + 1):
            next_derivatives = {}
            for d in range(degree - max_order + order, degree + 1):
                n = len(knots) - d - 1
                left = knots[d : d + n] - knots[:n]
                right = knots[d + 1 : d + 1 + n] - knots[1 : 1 + n]
                prev = derivatives[d - 1]
                next_derivatives[d] = (
                    torch.where(left > 0, d / left.clamp_min(1e-30), 0) * prev[..., :n]
                    - torch.where(right > 0, d / right.clamp_min(1e-30), 0) * prev[..., 1 : n + 1]
                )
            derivatives = next_derivatives
            result.append(derivatives[degree])
        endpoint = torch.zeros_like(result[0])
        endpoint[..., -1] = 1
        result[0] = torch.where((s == 1)[..., None], endpoint, result[0])
        return result

    def evaluate(self, context, phase, *, basis=None, spatial=None):
        p = context["p"]
        s = torch.as_tensor(phase, device=p.device, dtype=p.dtype)
        if s.ndim == 1:
            s = s[None].expand(len(p), -1)
        pb, zb = (self.basis(s, 21, 5), self.basis(s, len(self.timing_knots) - 4, 3, knots=self.timing_knots)) if basis is None else basis
        q, qs, qss = [torch.einsum("bsh,bhd->bsd", b, p) for b in pb] if spatial is None else spatial
        g, gs = [torch.einsum("bsh,bh->bs", b, context["coeff"]) for b in zb]
        if self.representation == "c":
            u, us = 0.05 + F.softplus(g), g.sigmoid() * gs
        else:
            shift = context["density_shift"]
            normalizer = context["density_normalizer"]
            unit = torch.exp(g - shift) / normalizer
            u = context["duration"][:, None] * (0.001 + 0.999 * unit)
            us = context["duration"][:, None] * 0.999 * unit * gs
        times = self.interpolate(s, self.phase.to(p).expand(len(p), -1), context["times"])
        dq = qs / u[..., None]
        ddq = qss / u[..., None] ** 2 - qs * us[..., None] / u[..., None] ** 3
        return TimingSplineEvaluation(s, g, u, us, times, context["duration"], q, dq, ddq)

    def phase_at_times(self, context, times):
        t = torch.as_tensor(times, dtype=context["p"].dtype, device=context["p"].device)
        if t.ndim == 1:
            t = t[None].expand(len(context["p"]), -1)
        return self.interpolate(t, context["times"], self.phase.to(t).expand(len(t), -1))

    def export(self, z):
        raw = self.raw(z)
        result = dict(timing_latents=raw)
        if self.representation == "c":
            result["timing_control_points"] = raw[:, [0, 0, 1, 2, 3, 4, 5, 5]]
        else:
            result.update(timing_tau=raw[:, 0], timing_shape_control_points=raw[:, 1:])
        return result
