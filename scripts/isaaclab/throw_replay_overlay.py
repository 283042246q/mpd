"""Camera-aligned annotations for Warehouse throw videos."""

import cv2
import numpy as np


FOCAL_LENGTH = 19.0
HORIZONTAL_APERTURE = 20.955


def camera_view(goal):
    x, y = goal["landing_position_xy"]
    z = goal["ground_z_m"]
    if z < -0.1:
        return (x + 1.37, y - 1.79, 1.85), (0.48, 0.065, -0.25)
    if x > 0.90:
        return (x + 1.37, y - 1.79, 1.85), (0.55, 0.05 + 0.35 * y, 0.38)
    if y < -0.45:
        return (x + 1.25, y - 1.65, z + 1.35), (0.41, -0.13, 0.40)
    return (
        (x + 1.37, y - 1.79, z + (1.70 if z == 0 else 0.92)),
        (0.41, 0.16, 0.45 if z == 0 else z + 0.02),
    )


def projection(goal, width, height):
    eye, target = (np.asarray(point) for point in camera_view(goal))
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward], axis=-1)
    focal_px = width * FOCAL_LENGTH / HORIZONTAL_APERTURE

    def project(points):
        local = (np.asarray(points) - eye) @ rotation
        pixels = local[..., :2] * focal_px / local[..., 2:] + [width / 2, height / 2]
        return np.rint(pixels).astype(np.int32), local[..., 2]

    return project, focal_px


def replay_times(end, release, impact, fps):
    split = [0.0, max(0.0, release - 0.15), min(end, impact + 0.18), end]
    times = np.unique(
        np.concatenate(
            [
                np.linspace(a, b, max(2, round((b - a) * fps * scale) + 1))
                for a, b, scale in zip(split[:-1], split[1:], (1.0, 2.4, 1.0), strict=True)
            ]
        )
    )
    return np.r_[times, np.repeat(end, fps // 2)]


def scoring_event(physics):
    return physics.get("basket_crossing") or physics["first_environment_contact"]


def draw_annotations(frame, media, instant, position, project, focal_px):
    goal = media["goal"]["target"]
    physics = media["physics"]
    x, y = goal["landing_position_xy"]
    dx, dy = goal["landing_half_extents_xy"]
    z = goal["ground_z_m"] + 0.004
    corners, depth = project([(x - dx, y - dy, z), (x - dx, y + dy, z), (x + dx, y + dy, z), (x + dx, y - dy, z)])
    if (depth > 0).all():
        cv2.polylines(frame, [corners], True, (13, 220, 255), 2, cv2.LINE_AA)
    center, depth = project(goal["stop_center_xyz"])
    if depth > 0:
        radius = max(4, round(focal_px * goal["stop_radius_m"] / depth))
        fill = frame.copy()
        cv2.circle(fill, tuple(center), radius, (255, 207, 40), -1, cv2.LINE_AA)
        frame = cv2.addWeighted(frame, 0.81, fill, 0.19, 0)
        cv2.circle(frame, tuple(center), radius, (255, 207, 40), 2, cv2.LINE_AA)
    center, depth = project(position)
    if depth > 0:
        radius = max(4, round(focal_px * 0.018 / depth))
        cv2.circle(frame, tuple(center), radius, (0, 100, 255), 2, cv2.LINE_AA)
    contact = scoring_event(physics)
    if instant >= contact["time_s"]:
        px, py, _ = contact["position_m"]
        center, depth = project([px, py, z])
        if depth > 0:
            cv2.drawMarker(frame, tuple(center), (45, 255, 52), cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
    return frame
