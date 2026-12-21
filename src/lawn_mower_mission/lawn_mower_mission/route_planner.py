"""Route ordering for mowing targets (TSP heuristic: nearest neighbour + 2-opt).

Pure Python, no ROS dependency. Distances are Euclidean by default but any
callable `dist(a, b)` can be passed (e.g. Nav2 path lengths).
"""
from .geometry import distance


def nearest_neighbor_order(start, targets, dist=distance):
    """Greedy tour: always go to the closest unvisited target."""
    remaining = list(range(len(targets)))
    order = []
    cur = start
    while remaining:
        k = min(remaining, key=lambda i: dist(cur, targets[i]))
        order.append(k)
        remaining.remove(k)
        cur = targets[k]
    return order


def route_cost(start, targets, order, dist=distance, end=None):
    pts = [start] + [targets[i] for i in order]
    if end is not None:
        pts.append(end)
    return sum(dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def two_opt(start, targets, order, dist=distance, end=None, max_iter=100):
    """Improve an open tour (fixed start, optional fixed end) with 2-opt moves."""
    best = list(order)
    best_cost = route_cost(start, targets, best, dist, end)
    improved = True
    it = 0
    while improved and it < max_iter:
        improved = False
        it += 1
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                c = route_cost(start, targets, cand, dist, end)
                if c < best_cost - 1e-9:
                    best, best_cost = cand, c
                    improved = True
    return best, best_cost


def plan_route(start, targets, max_targets=8, dist=distance,
               energy_per_meter=0.0, energy_per_target=0.0,
               available_energy=None, return_point=None):
    """Select and order targets into a route.

    targets: list of (x, y) (already sorted by priority, most urgent first).
    The `max_targets` most urgent targets are ordered with NN + 2-opt. If an
    energy budget is given, the route is truncated so that the robot can still
    reach `return_point` (the charging station) afterwards.

    Returns list of indices into `targets` in visiting order.
    """
    if not targets:
        return []
    cand_idx = list(range(min(max_targets, len(targets))))
    cand = [targets[i] for i in cand_idx]
    order = nearest_neighbor_order(start, cand, dist)
    order, _ = two_opt(start, cand, order, dist)
    route = [cand_idx[k] for k in order]

    if available_energy is None or return_point is None:
        return route

    # truncate so that: energy(route prefix) + energy(back to station) <= budget
    kept = []
    used = 0.0
    cur = start
    for idx in route:
        leg = dist(cur, targets[idx]) * energy_per_meter + energy_per_target
        back = dist(targets[idx], return_point) * energy_per_meter
        if used + leg + back > available_energy:
            break
        used += leg
        kept.append(idx)
        cur = targets[idx]
    return kept
