"""Lidar ray-casting: analytic ray-circle + ray-AABB intersection."""
import numpy as np


def _ray_circle(pos: np.ndarray, d: np.ndarray, c: np.ndarray, r: float):
    """Nearest positive t for ray pos + t*d hitting circle centered at c radius r. None if miss."""
    v = pos - c
    b = float(v @ d)
    disc = b * b - (float(v @ v) - r * r)
    if disc < 0.0:
        return None
    sq = np.sqrt(disc)
    t1 = -b - sq
    if t1 > 0.0:
        return t1
    t2 = -b + sq
    if t2 > 0.0:
        return t2
    return None


def _ray_bounds(pos: np.ndarray, d: np.ndarray,
                xmin: float, xmax: float, ymin: float, ymax: float):
    """Nearest positive t for ray hitting the axis-aligned box bounds."""
    ts = []
    if d[0] > 0.0:
        ts.append((xmax - pos[0]) / d[0])
    elif d[0] < 0.0:
        ts.append((xmin - pos[0]) / d[0])
    if d[1] > 0.0:
        ts.append((ymax - pos[1]) / d[1])
    elif d[1] < 0.0:
        ts.append((ymin - pos[1]) / d[1])
    positives = [t for t in ts if t > 0.0]
    return min(positives) if positives else None


def cast_rays(pos: np.ndarray, angles: np.ndarray, world, max_range: float) -> np.ndarray:
    """Cast N rays from pos at given world-frame angles. Returns hit distances, clipped to max_range.

    angles is passed explicitly (not hard-coded) so a future yaw-aware wrapper
    can add yaw: angles = yaw + [0, pi/2, pi, 3*pi/2].
    """
    ranges = np.full(len(angles), max_range, dtype=np.float32)
    for i, theta in enumerate(angles):
        d = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
        best = max_range
        for obs in world.obstacles:
            t = _ray_circle(pos, d, np.array([obs.x, obs.y]), obs.r)
            if t is not None and t < best:
                best = float(t)
        t = _ray_bounds(pos, d, world.xmin, world.xmax, world.ymin, world.ymax)
        if t is not None and t < best:
            best = float(t)
        ranges[i] = best
    return ranges
