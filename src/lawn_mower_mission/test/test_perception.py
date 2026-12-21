import math

from lawn_mower_mission import perception
import numpy as np


def synthetic_scan(objects, n=360, rmax=12.0):
    """Ray-cast circles (x, y, r) from the origin."""
    ranges = np.full(n, np.inf)
    for k in range(n):
        a = -math.pi + k * 2 * math.pi / n
        d = np.array([math.cos(a), math.sin(a)])
        for (cx, cy, r) in objects:
            c = np.array([cx, cy])
            b = d @ c
            disc = b * b - (c @ c - r * r)
            if disc >= 0:
                t = b - math.sqrt(disc)
                if 0 < t < ranges[k]:
                    ranges[k] = t
    ranges[ranges > rmax] = np.inf
    return ranges


def test_scan_to_points_drops_invalid():
    pts, idx = perception.scan_to_points([1.0, np.inf, 0.01, 2.0], 0.0, math.pi / 2, 0.1, 10.0)
    assert len(pts) == 2 and list(idx) == [0, 3]
    assert np.allclose(pts[0], [1.0, 0.0])
    assert np.allclose(pts[1], [0.0, -2.0], atol=1e-9)


def test_detects_person_but_not_static_tree():
    # person at (3, 0), tree at (0, 4) which is in the static map
    scan = synthetic_scan([(3.0, 0.0, 0.2), (0.0, 4.0, 0.3)])
    res = 0.05
    occ = np.zeros((200, 200), dtype=np.int16)   # origin (-5, -5)
    gx, gy = int((0 + 5) / res), int((4 + 5) / res)
    occ[gy - 6:gy + 7, gx - 6:gx + 7] = 100
    filt = perception.StaticMapFilter(occ, res, -5.0, -5.0, tolerance=0.2)
    pts, idx = perception.scan_to_points(scan, -math.pi, 2 * math.pi / 360, 0.1, 12.0)
    keep = ~filt.is_static(pts)
    clusters = perception.cluster_points(pts[keep], idx[keep])
    dets = perception.person_candidates(clusters)
    assert len(dets) == 1
    assert abs(dets[0][0] - 2.9) < 0.2 and abs(dets[0][1]) < 0.1


def test_wall_is_not_a_person():
    pts = np.stack([np.full(50, 2.0), np.linspace(-2, 2, 50)], axis=1)
    clusters = perception.cluster_points(pts, np.arange(50))
    assert perception.person_candidates(clusters) == []


def test_merge_legs():
    dets = perception.merge_nearby([(1.0, 0.0, 0.15), (1.0, 0.3, 0.15), (5, 5, 0.2)])
    assert len(dets) == 2
