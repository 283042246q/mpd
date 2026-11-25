"""JointDual static collision penalty and its active-point gradient."""

import torch
from torch.autograd.function import once_differentiable


BACKENDS = ("autograd", "active_static_sdf")


def validate_backend(name):
    if name not in BACKENDS:
        raise ValueError(f"unknown JointDual gradient backend {name!r}; expected one of {BACKENDS}")
    return name


class _ActiveStaticHinge(torch.autograd.Function):
    """Exact pointwise hinge VJP. Only penetrating spheres need a local SDF graph."""

    @staticmethod
    def forward(ctx, positions, margins, field):
        nearest = field.object_signed_distances(positions).amin(-2)
        penetration = margins - nearest
        # Match ReLU at zero. Include NaNs to preserve its nonfinite behavior.
        active_ids = torch.nonzero(~(penetration <= 0).reshape(-1)).flatten()
        ctx.field = field
        ctx.shape = positions.shape
        active_points = positions.reshape(-1, 3).index_select(0, active_ids)
        ctx.save_for_backward(active_ids, active_points)
        return torch.relu(penetration).sum(-1).mean(-1)

    @staticmethod
    @once_differentiable
    def backward(ctx, weight):
        ids, active_points = ctx.saved_tensors
        batch, horizon, spheres, _ = ctx.shape
        gradient = active_points.new_zeros(batch * horizon * spheres, 3)
        if ids.numel():
            # Use the scene's own primitives, min tie rules, and transforms.
            # Each closest-distance query is independent of the other spheres.
            with torch.enable_grad():
                points = active_points.detach().requires_grad_()
                distance = ctx.field.object_signed_distances(points[None]).amin(-2).reshape(-1)
                upstream = -weight[ids // (horizon * spheres)] / horizon
                (point_gradient,) = torch.autograd.grad(distance, points, grad_outputs=upstream)
            gradient.index_copy_(0, ids, point_gradient)
        return gradient.view(ctx.shape), None, None


def active_static_penalty(positions, margins, field):
    if torch.is_grad_enabled() and positions.requires_grad and not margins.requires_grad:
        return _ActiveStaticHinge.apply(positions, margins, field)
    nearest = field.object_signed_distances(positions).amin(-2)
    return torch.relu(margins - nearest).sum(-1).mean(-1)
