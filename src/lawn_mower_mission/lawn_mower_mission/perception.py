"""2D LiDAR people detection (pure numpy, unit-testable).

Pipeline:
  1. LaserScan ranges -> 2D points in the map frame (given the lidar pose).
  2. Remove points that belong to the known static map (trees, fence, ...).
  3. Segment the remaining points into clusters (jump-distance segmentation).
  4. Keep clusters whose width matches a person (legs / torso / seated person).
"""
import math

import numpy as np


def scan_to_points(ranges, angle_min, angle_increment, range_min, range_max,
                   pose=(0.0, 0.0, 0.0)):
    """Convert ranges to an (N, 2) array of points in the frame of `pose`.

    pose = (x, y, yaw) of the lidar in the target frame. Invalid returns are
    dropped. Also returns the indices of kept beams (scan order).
    """
    r = np.asarray(ranges, dtype=float)
    idx = np.nonzero(np.isfinite(r) & (r >= range_min) & (r <= range_max))[0]
    ang = angle_min + idx * angle_increment + pose[2]
    pts = np.stack([pose[0] + r[idx] * np.cos(ang),
                    pose[1] + r[idx] * np.sin(ang)], axis=1) if len(idx) else np.zeros((0, 2))
    return pts, idx


def dilate(mask, radius_cells):
    """Binary dilation with a square structuring element (no scipy needed)."""
    out = mask.copy()
    h, w = mask.shape
    for dy in range(-radius_cells, radius_cells + 1):
        for dx in range(-radius_cells, radius_cells + 1):
            ys0, ys1 = max(0, dy), min(h, h + dy)
            xs0, xs1 = max(0, dx), min(w, w + dx)
            out[ys0:ys1, xs0:xs1] |= mask[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    return out


class StaticMapFilter:
    """Tells whether a point lies on (or close to) a known static obstacle."""

    def __init__(self, occ, resolution, origin_x, origin_y, tolerance=0.25):
        occ = np.asarray(occ)
        self.res = resolution
        self.ox, self.oy = origin_x, origin_y
        self.blocked = dilate(occ >= 50, int(math.ceil(tolerance / resolution)))
        self.h, self.w = occ.shape

    def is_static(self, pts):
        if len(pts) == 0:
            return np.zeros(0, dtype=bool)
        gx = ((pts[:, 0] - self.ox) / self.res).astype(int)
        gy = ((pts[:, 1] - self.oy) / self.res).astype(int)
        inside = (gx >= 0) & (gx < self.w) & (gy >= 0) & (gy < self.h)
        out = np.ones(len(pts), dtype=bool)   # outside the map -> ignore
        out[inside] = self.blocked[gy[inside], gx[inside]]
        return out


def cluster_points(pts, beam_idx, jump=0.3, max_beam_gap=3):
    """Split consecutive scan points into clusters.

    A new cluster starts when two consecutive points are farther apart than
    `jump` metres or more than `max_beam_gap` beams apart. Handles wrap-around
    of a 360 deg scan is not needed for our use (small clusters).
    """
    clusters = []
    if len(pts) == 0:
        return clusters
    cur = [0]
    for k in range(1, len(pts)):
        gap_m = np.hypot(*(pts[k] - pts[k - 1]))
        if gap_m > jump or (beam_idx[k] - beam_idx[k - 1]) > max_beam_gap:
            clusters.append(cur)
            cur = []
        cur.append(k)
    clusters.append(cur)
    return [pts[c] for c in clusters]


def person_candidates(clusters, min_points=3, min_width=0.1, max_width=1.0):
    """Return list of (cx, cy, width) for clusters that look like a person."""
    out = []
    for c in clusters:
        if len(c) < min_points:
            continue
        width = float(np.hypot(*(c.max(axis=0) - c.min(axis=0))))
        if min_width <= width <= max_width:
            cx, cy = c.mean(axis=0)
            out.append((float(cx), float(cy), width))
    return out


def merge_nearby(dets, radius=0.5):
    """Merge detections closer than `radius` (e.g. the two legs of a walker)."""
    merged = []
    for d in dets:
        for m in merged:
            if math.hypot(d[0] - m[0], d[1] - m[1]) < radius:
                n = m[3] + 1
                m[0] = (m[0] * m[3] + d[0]) / n
                m[1] = (m[1] * m[3] + d[1]) / n
                m[2] = max(m[2], d[2])
                m[3] = n
                break
        else:
            merged.append([d[0], d[1], d[2], 1])
    return [(m[0], m[1], m[2]) for m in merged]


def person_clusters(clusters, min_points=3, min_width=0.1, max_width=1.0, merge_radius=0.5):
    """Person-sized clusters with their points: [(cx, cy, width, points(N,2))].

    Same acceptance rule as person_candidates(); clusters whose centres are
    closer than `merge_radius` (two legs of a walker) are merged and keep all
    their points, so that distances can use the closest point, not the centre.
    """
    out = []
    for c in clusters:
        if len(c) < min_points:
            continue
        width = float(np.hypot(*(c.max(axis=0) - c.min(axis=0))))
        if not min_width <= width <= max_width:
            continue
        cx, cy = c.mean(axis=0)
        for m in out:
            if math.hypot(cx - m[0], cy - m[1]) < merge_radius:
                pts = np.vstack([m[3], c])
                m[0], m[1] = (float(v) for v in pts.mean(axis=0))
                m[2] = max(m[2], width)
                m[3] = pts
                break
        else:
            out.append([float(cx), float(cy), width, np.asarray(c, dtype=float)])
    return [tuple(m) for m in out]


def to_robot_frame(points, pose):
    """World points (N,2) -> frame of `pose` = (x, y, yaw)."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    dx, dy = pts[:, 0] - pose[0], pts[:, 1] - pose[1]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.column_stack([c * dx + s * dy, -s * dx + c * dy])


def footprint_clearance(points_base, half_length=0.32, half_width=0.26):
    """Smallest distance from the robot footprint rectangle (centred on the
    axle, base frame) to any point; 0 if a point lies inside. inf if none."""
    pts = np.asarray(points_base, dtype=float).reshape(-1, 2)
    if not len(pts):
        return math.inf
    dx = np.maximum(np.abs(pts[:, 0]) - half_length, 0.0)
    dy = np.maximum(np.abs(pts[:, 1]) - half_width, 0.0)
    return float(np.hypot(dx, dy).min())
