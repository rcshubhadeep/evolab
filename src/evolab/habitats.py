"""Geometry and rules shared by the simulator, snapshot checks and viewer."""

import math
from typing import Literal

import numpy as np

Environment = Literal["pond", "archipelago", "seasonal", "tidal", "veil", "arena"]
FoodKind = Literal["algae", "spores", "poison"]
WIDTH, HEIGHT = 840, 600
SIGHT, RADIUS = 125, 11
CAP = 96

# Circular banks leave channels wider than one swimmer, even with the densest layout.
ROCKS = (
    (195, 170, 70),
    (443, 310, 83),
    (646, 445, 66),
    (238, 438, 56),
    (665, 164, 55),
    (402, 102, 43),
    (348, 494, 32),
    (561, 215, 31),
    (110, 342, 38),
    (750, 315, 36),
    (292, 282, 33),
    (486, 510, 42),
)


def reef(environment: Environment, count: int):
    return ROCKS[:count] if environment in ("archipelago", "arena") else ()


def input_count(environment: Environment):
    return {"pond": 6, "archipelago": 12, "seasonal": 9, "tidal": 9, "veil": 6, "arena": 12}[
        environment
    ]


def clear(point, rocks, margin):
    return all(math.dist(point, (x, y)) >= r + margin for x, y, r in rocks)


def bounce(point, heading, rocks, margin=RADIUS):
    """Resolve contact against the bank normal, preserving tangential movement."""
    x, y = point
    for cx, cy, r in rocks:
        dx, dy = x - cx, y - cy
        d = math.hypot(dx, dy)
        if d < r + margin:
            # One step is much shorter than the smallest rock radius.
            nx, ny = dx / d, dy / d
            x, y = cx + nx * (r + margin + 1e-8), cy + ny * (r + margin + 1e-8)
            heading = 2 * math.atan2(ny, nx) + math.pi - heading
            break
    return (x, y), heading


def reef_signals(positions, headings, delta, distances, rocks, ranges, bearings):
    """Block food behind rocks and sense banks with three directional rays."""
    centers = np.asarray(rocks)[:, :2]
    radii = np.asarray(rocks)[:, 2]
    vectors = centers[None, :, :] - positions[:, None, :]
    squared = np.sum(vectors**2, axis=2) - radii**2

    # Only test segments short enough to see. Projection is onto the finite
    # segment from the swimmer to its food, so rocks behind food do not hide it.
    rows, cols = np.nonzero((distances > 0) & (distances < ranges[:, None]))
    lengths = distances[rows, cols, None]
    directions = delta[rows, cols] / lengths
    projection = np.einsum("nki,ni->nk", vectors[rows], directions)
    blocked = (projection > 0) & (projection < lengths) & (projection**2 > squared[rows])
    distances[rows[blocked.any(axis=1)], cols[blocked.any(axis=1)]] = np.inf

    bearings = headings[:, None] + bearings
    rays = np.stack((np.cos(bearings), np.sin(bearings)), axis=-1)
    along = np.einsum("nki,nri->nrk", vectors, rays)
    discriminant = along**2 - squared[:, None, :]
    hit = np.where(
        (along > 0) & (discriminant >= 0), along - np.sqrt(np.maximum(discriminant, 0)), np.inf
    )
    return np.maximum(0, 1 - hit.min(axis=2) / ranges[:, None])


def current(y, strength):
    """A fast central stream with slower water near both banks."""
    return strength * np.sin(y * (math.pi / HEIGHT)) ** 2


def line_of_sight(a: tuple[float, float], b: tuple[float, float], rocks) -> bool:
    """True when the finite segment a -> b is unobstructed by every circular rock."""
    if not rocks:
        return True
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    seg_sq = dx * dx + dy * dy
    if seg_sq < 1e-9:
        return True
    for cx, cy, r in rocks:
        vx, vy = cx - ax, cy - ay
        proj = vx * dx + vy * dy
        if 0.0 < proj < seg_sq:
            perp_sq = vx * vx + vy * vy - (proj * proj) / seg_sq
            if perp_sq < r * r:
                return False
    return True


def directional_signals(positions, headings, targets, rocks, ranges, bearings, delta):
    """Rock-occluded 3-lobe directional sensing toward arbitrary target points."""
    n = len(positions)
    if len(targets) == 0:
        return [np.zeros(n, dtype=float) for _ in range(3)]
    dist = np.linalg.norm(delta, axis=-1)
    if rocks:
        centers = np.asarray(rocks)[:, :2]
        radii = np.asarray(rocks)[:, 2]
        vectors = centers[None, :, :] - positions[:, None, :]
        squared = np.sum(vectors**2, axis=2) - radii**2
        rows, cols = np.nonzero((dist > 0) & (dist < ranges[:, None]))
        if len(rows):
            lengths = dist[rows, cols, None]
            directions = delta[rows, cols] / lengths
            projection = np.einsum("nki,ni->nk", vectors[rows], directions)
            blocked = (projection > 0) & (projection < lengths) & (projection**2 > squared[rows])
            dist[rows[blocked.any(axis=1)], cols[blocked.any(axis=1)]] = np.inf
    angle = np.arctan2(delta[:, :, 1], delta[:, :, 0]) - headings[:, None]
    strength = np.maximum(0.0, 1.0 - dist / ranges[:, None])
    return [
        (strength * np.maximum(0.0, np.cos(angle - a[:, None]))).max(axis=1, initial=0.0)
        for a in bearings.T
    ]
