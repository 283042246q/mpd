"""Nested cubic tau_r bases and an exact map from the original six latents."""
import numpy as np
from scipy.interpolate import BSpline

from mpd.datasets.spacetime_legacy import open_uniform_knots


TAU_R_DIMS = (6, 10, 16)


def tau_r_knots(dim):
    if dim not in TAU_R_DIMS:
        raise ValueError(f"tau_r dimension must be one of {TAU_R_DIMS}, got {dim}")
    original = open_uniform_knots(8, 3)
    if dim == 6:
        return original
    if dim == 10:
        # Split the two spans on each side, leaving the central span intact.
        extra = [.1, .3, .7, .9]
    else:
        extra = [i / 15 for i in range(1, 15) if i % 3]
    return np.sort(np.r_[original, extra])


def shape_basis(dim):
    points = dim + 2
    expansion = np.zeros((points, dim - 1))
    expansion[2:-1] = np.eye(dim - 1)
    expansion[-1, -1] = 1.
    return BSpline(tau_r_knots(dim), expansion, 3)


def refinement_matrix(dim):
    """Map raw [tau, r5] to raw [tau, r] in a nested spline space."""
    old, new = shape_basis(6), shape_basis(dim)
    phases = np.linspace(0, 1, 2049)
    shape, *_ = np.linalg.lstsq(new(phases), old(phases), rcond=None)
    for derivative in (0, 1, 2):
        if not np.allclose(new(phases, nu=derivative) @ shape, old(phases, nu=derivative), rtol=1e-9, atol=1e-9):
            raise ValueError("the new spline basis does not reproduce the original")
    matrix = np.zeros((dim, 6))
    matrix[0, 0], matrix[1:, 1:] = 1., shape
    return matrix
