"""Request-local moving Panda geometry for the dual-Panda demo."""

import numpy as np
import torch

from mpd.inference.prescribed_world import PrescribedDynamicWorld


class DualPandaForecast:
    """Expose the minimum A surface distance per B sphere.

    Guide queries use the same conservative parent-bound geometry as Marvin's
    broad phase, followed by a tiled reduction. Validation queries use all
    fine spheres and can sample the original joint trajectory directly.
    """

    fused_reduction_enabled = True

    def __init__(self, collision, sample_a, offset, start_s, horizon_s, cutoff, *, exact_fk=False, rotation=None):
        self.collision = collision
        self.sample_a = sample_a
        self.offset = torch.as_tensor(offset, **collision.tensor_args)
        self.rotation = None if rotation is None else torch.as_tensor(rotation, **collision.tensor_args)
        self.start_s, self.cutoff, self.exact_fk = start_s, cutoff, exact_fk
        self.horizon_s = horizon_s
        robot = collision.robot
        self.radii = robot.link_collision_spheres_radii.flatten()
        self.times = torch.linspace(0, horizon_s, int(np.ceil(horizon_s * 120)) + 1, **collision.tensor_args)
        self.shapes = torch.zeros_like(self.radii, dtype=torch.long)
        self.sizes = torch.stack((self.radii, self.radii * 0, self.radii * 0), -1)
        local = robot.collision_sphere_local_positions
        bounds = robot.collision_parent_bound_local_centers
        bound_radii = robot.collision_parent_bound_radii
        same_parent = robot.collision_sphere_parent_indices[:, None] == robot.collision_parent_bound_parent_indices
        fits = (
            torch.linalg.vector_norm(local[:, None] - bounds, dim=-1) + self.radii[:, None] <= bound_radii + 4e-6
        ) & same_parent
        if not fits.any(-1).all():
            raise ValueError("missing conservative parent bound for a collision sphere")
        assignment = fits.to(torch.long).argmax(-1)
        groups = [torch.where(assignment == i)[0] for i in range(len(bounds))]
        retained = [i for i, group in enumerate(groups) if len(group)]
        groups = [groups[i] for i in retained]
        # B's runtime interface supplies fine sphere positions. A group centroid
        # transforms rigidly with its parent, so no extra B FK is needed.
        b_radius = [((local[g] - local[g].mean(0)).norm(dim=-1) + self.radii[g]).max() for g in groups]
        self.bound_radii_b = torch.stack(b_radius)
        self.bound_radii_a = bound_radii[retained] + 4e-6
        width = max(map(len, groups))
        self.group_indices = torch.stack([torch.nn.functional.pad(g, (0, width - len(g))) for g in groups])
        counts = self.group_indices.new_tensor(list(map(len, groups)))
        self.group_mask = torch.arange(width, device=local.device)[None] < counts[:, None]
        self.group_counts = counts
        q = self._a_joints(self.times)
        with torch.no_grad():
            self.positions = self._in_b_frame(collision.centers(q))
            self.bound_positions = self._in_b_frame(robot.fk_collision_parent_bounds(q)[:, retained])

    def _in_b_frame(self, points):
        if self.rotation is not None:
            points = points @ self.rotation.T
        return points + self.offset

    def _a_joints(self, times):
        return torch.as_tensor(
            self.sample_a(times.detach().cpu().double().numpy() + self.start_s), **self.collision.tensor_args
        )

    def features(self):
        # This demo uses KIN, whose denoiser ignores world tokens.
        return np.zeros((1, 13), np.float32), np.zeros(1, bool), 2

    def centers(self, times):
        return PrescribedDynamicWorld.centers(self, times)

    def _queries(self, points, trajectory_times, validate_times):
        if trajectory_times is None or trajectory_times.shape != points.shape[:2]:
            raise ValueError("moving arm requires candidate-specific physical times")
        times = trajectory_times.to(points)
        if validate_times and (
            not torch.isfinite(times).all() or (times < -1e-6).any() or (times > self.times[-1] + 1e-6).any()
        ):
            raise ValueError("moving arm query outside forecast coverage")
        if points.shape[-2:] != (len(self.radii), 3):
            raise ValueError("moving arm world requires the production Panda sphere ordering")
        return points.flatten(0, 1), times.flatten().clamp(0, self.horizon_s)

    @torch.no_grad()
    def _exact(self, points, times):
        pieces = []
        for p, t in zip(points.split(256), times.split(256)):
            a = self._in_b_frame(self.collision.centers(self._a_joints(t))) if self.exact_fk else self.centers(t)
            pieces.append((torch.linalg.vector_norm(p[:, :, None] - a[:, None], dim=-1) - self.radii).amin(-1))
        return torch.cat(pieces)

    @torch.no_grad()
    def _nearest_within_buffer(self, p, a, bounds_a):
        n, n_spheres = p.shape[:2]
        ids, mask = self.group_indices, self.group_mask
        bounds_b = (p[:, ids] * mask[None, :, :, None]).sum(-2) / self.group_counts[None, :, None]
        separation = (bounds_b[:, :, None] - bounds_a[:, None]).norm(dim=-1)
        active = (separation <= self.bound_radii_b[:, None] + self.bound_radii_a + self.cutoff + 1e-5).nonzero()
        best = p.new_full((n * n_spheres,), torch.inf)
        winner = ids.new_full(best.shape, n_spheres)
        # At most 1024 group pairs per tile. Reduce each fine pair directly to
        # its B sphere slot, preserving the distance/argmin across tiles.
        for row, bg, ag in (tile.T for tile in active.split(1024)):
            bi, ai = ids[bg], ids[ag]
            bv, av = mask[bg], mask[ag]
            distances = (p[row[:, None], bi][:, :, None] - a[row[:, None], ai][:, None]).norm(dim=-1)
            distances -= self.radii[ai][:, None]
            valid = bv[:, :, None] & av[:, None, :]
            dst = (row[:, None, None] * n_spheres + bi[:, :, None]).expand_as(distances).flatten()
            src = ai[:, None].expand_as(distances).flatten()
            distances = distances.masked_fill(~valid, torch.inf).flatten()
            updated = best.scatter_reduce(0, dst, distances, reduce="amin")
            winner = torch.where(updated < best, n_spheres, winner)
            src = torch.where(valid.flatten() & (distances == updated[dst]), src, n_spheres)
            winner.scatter_reduce_(0, dst, src, reduce="amin")
            best = updated
        return winner.view(n, n_spheres)

    def minimum_signed_distance(self, points, trajectory_times=None, *, validate_times=True):
        p, t = self._queries(points, trajectory_times, validate_times)
        if not torch.is_grad_enabled() or not (p.requires_grad or t.requires_grad):
            return self._exact(p, t).reshape(points.shape[:-1])
        chunks = []
        for p_part, time_part in zip(p.split(2048), t.split(2048)):
            grid = self.times.to(time_part)
            hi = torch.searchsorted(grid, time_part.contiguous(), right=True).clamp(1, len(grid) - 1)
            lo = hi - 1
            fraction = (time_part - grid[lo]) / (grid[hi] - grid[lo])
            with torch.no_grad():
                f = fraction[:, None, None]
                centers = torch.lerp(self.positions[lo], self.positions[hi], f)
                bounds = torch.lerp(self.bound_positions[lo], self.bound_positions[hi], f)
                winner = self._nearest_within_buffer(p_part, centers, bounds)
            index = winner.clamp_max(len(self.radii) - 1)
            a = torch.lerp(
                self.positions[lo[:, None], index], self.positions[hi[:, None], index], fraction[:, None, None]
            )
            distance = (p_part - a).norm(dim=-1) - self.radii[index]
            chunks.append(torch.where(winner < len(self.radii), distance, self.radii + self.cutoff))
        return torch.cat(chunks).reshape(points.shape[:-1])

    def signed_distances(self, points, trajectory_times=None, **kwargs):
        # Exact min over A spheres is sufficient for the validator's reduction.
        return self.minimum_signed_distance(points, trajectory_times, **kwargs).unsqueeze(-2)
