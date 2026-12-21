"""V4 regression tests: grass visual sync, station recovery, energy budget,
closest-point people distances, drive guard helpers."""
import math

import numpy as np
import pytest

from lawn_mower_mission.drive_guard import fresh, limit_approach
from lawn_mower_mission.energy_model import service_decision
from lawn_mower_mission.perception import (footprint_clearance, person_clusters,
                                           to_robot_frame)
from lawn_mower_mission.station_recovery import marker_in_view, predock_candidates
from lawn_mower_mission.visual_sync import TileSync


# ------------------------------------------------------------ visual sync
def _fill(ts, n=139, t=0.0, z=-.01):
    for k in range(n):
        ts.set_desired((k, 0), z, t, raised=z > 0)


def test_sync_never_exceeds_inflight_limit():
    ts = TileSync(max_inflight=4)
    _fill(ts)
    first = ts.select(0.0)
    assert len(first) == 4
    assert ts.select(0.1) == []              # nothing completes -> nothing new
    assert len(ts.inflight) == 4


def test_sync_all_139_with_dropped_requests():
    """Every 3rd request is silently dropped (no response); all tiles still sync."""
    ts = TileSync(max_inflight=4, timeout=1.0, backoff=0.2)
    _fill(ts)
    t, k = 0.0, 0
    while ts.summary()['synced'] < 139 and t < 400:
        for key, z, rid in ts.select(t):
            k += 1
            if k % 3:
                ts.complete(key, rid, True, t + .05)
        t += .1
    s = ts.summary()
    assert s['synced'] == 139 and s['acked'] == 139
    assert s['timeouts'] > 0 and s['retries'] > 0 and s['inflight'] == 0


def test_late_callback_does_not_corrupt_newer_request():
    ts = TileSync(max_inflight=1, timeout=1.0, backoff=0.0)
    ts.set_desired((0, 0), .10, 0.0, raised=True)
    (key, z, rid1), = ts.select(0.0)
    ts.set_desired((0, 0), -.01, 0.5, raised=False)   # grass mowed meanwhile
    (key, z2, rid2), = ts.select(2.0)                # rid1 timed out, re-sent
    assert z2 == -.01 and rid2 != rid1
    assert ts.complete(key, rid1, True, 2.1) is False  # late answer ignored
    assert key not in ts.shown and ts.stats['late'] == 1
    assert ts.complete(key, rid2, True, 2.2)
    assert ts.shown[key] == -.01


def test_failure_retried_after_backoff():
    ts = TileSync(max_inflight=2, backoff=1.0)
    ts.set_desired((1, 1), .09, 0.0, raised=True)
    (key, z, rid), = ts.select(0.0)
    ts.complete(key, rid, False, 0.1)
    assert ts.select(0.5) == []
    assert len(ts.select(1.2)) == 1 and ts.stats['retries'] == 1


def test_threshold_crossing_and_nearby_first():
    ts = TileSync(max_inflight=1)
    centers = {(0, 0): (0.0, 0.0), (5, 5): (10.0, 10.0), (9, 9): (20.0, 20.0)}
    for k in centers:
        ts.set_desired(k, -.01, 0.0, raised=False)
        ts.shown[k] = -.01
    ts.set_desired((0, 0), -.011 + .007, 0.0, raised=False)      # small change, near
    ts.set_desired((9, 9), .09, 0.0, raised=True)               # crossing, far
    (key, _, _), = ts.select(0.0, (0.0, 0.0), centers)
    assert key == (9, 9)


def test_ageing_serves_far_tiles_eventually():
    ts = TileSync(max_inflight=1, age_weight=2.0, crossing_bonus=0.0)
    centers = {(0, 0): (0., 0.), (1, 0): (30., 0.)}
    ts.set_desired((1, 0), .09, 0.0, raised=None)
    ts.set_desired((0, 0), .09, 16.0, raised=None)
    (key, _, _), = ts.select(16.0, (0., 0.), centers)
    assert key == (1, 0)                    # waited 16 s: 30 - 32 < 0


# ------------------------------------------------------- station recovery
def test_predock_candidates_geometry():
    c = predock_candidates(-13.04, 4.0, math.pi)
    assert c[0] == pytest.approx((-13.04, 4.0, math.pi))
    assert c[1][0] == pytest.approx(-12.64)                 # 0.4 m further from station
    assert c[2][1] != c[3][1]
    nominal = c[0]
    assert all(marker_in_view(k, nominal) for k in c)
    assert not marker_in_view((-13.04, 6.0, math.pi), nominal)


# ----------------------------------------------------------- energy budget
def test_unloader_trip_needs_budget():
    assert service_decision(.5, .96, .1, .2, .12) == 'unload'
    assert service_decision(.3, .96, .1, .2, .12) == 'charge'   # .3-.2 <= .12
    assert service_decision(.2, .1, .1, .2, .12) == 'charge'
    assert service_decision(.8, .5, .1, .2, .12) is None


# -------------------------------------------------- people closest points
def test_closest_point_not_centroid():
    pts = np.array([[2.0, y] for y in np.linspace(-.3, .3, 7)]
                   + [[2.6, y] for y in np.linspace(-.3, .3, 7)])
    people = person_clusters([pts], 3, .1, 1.0)
    assert len(people) == 1
    cx, cy, w, cpts = people[0]
    local = to_robot_frame(cpts, (0.0, 0.0, 0.0))
    d = np.hypot(local[:, 0], local[:, 1]).min()
    assert d == pytest.approx(2.0) and cx == pytest.approx(2.3)
    assert footprint_clearance(local) == pytest.approx(2.0 - .32)


def test_person_clusters_merge_keeps_points_and_rejects_walls():
    leg1 = np.array([[1.0, .1], [1.02, .12], [1.04, .15], [1.0, .2]])
    leg2 = leg1 + [0, .3]
    wall = np.array([[3.0, y] for y in np.linspace(-2, 2, 30)])
    people = person_clusters([leg1, leg2, wall], 3, .1, 1.0)
    assert len(people) == 1 and len(people[0][3]) == 8


def test_footprint_clearance_inside_and_rotation():
    assert footprint_clearance([[0.1, 0.1]]) == 0.0
    assert footprint_clearance([]) == math.inf
    local = to_robot_frame([[0.0, 1.0]], (0.0, 0.0, math.pi / 2))
    assert footprint_clearance(local) == pytest.approx(1.0 - .32)


# ------------------------------------------------------------ drive guard
def test_guard_thresholds_unchanged_and_fresh():
    assert limit_approach(.4, [(.85, 0.)]) == 0.
    assert limit_approach(.4, [(1.3, 0.)]) == .12
    assert limit_approach(.4, [(1.4, 0.)]) == .4
    assert limit_approach(.4, [(.8, 0.)], offset=.10) == 0.
    assert fresh(.3, .4) and not fresh(.5, .4)
    assert not fresh(None, .4) and not fresh(-.1, .4)


# ------------------------------------------------------ targeted test modes
def test_people_trials_do_not_inject_faults():
    from lawn_mower_mission.energy_model import BatteryModel, BinModel
    from lawn_mower_mission.trial import TARGET_PATCHES, Trial
    for mode in ('seated', 'crossing', 'normal'):
        t, b, k = Trial(mode), BatteryModel(), BinModel()
        soc = b.soc
        assert t.observe(1.0, b, k) is False and b.soc == soc and k.level == 0.0
    # patch centres: seated_person_0 at (-4, 2), walker_2 corridor x = -1
    centre = {m: [(-15 + 2 * i + 1, -10 + 2 * j + 1) for i, j in p]
              for m, p in TARGET_PATCHES.items()}
    assert centre['seated'] == [(-8, 7), (-4, 3)] and centre['crossing'] == [(0, 1)]  # V5


# ------------------------------------------- vanishing close person (V4 fix)
def test_blade_hold_after_close_person():
    from lawn_mower_mission.trial import blade_allowed
    # person vanished (inf) 1 s after being 0.7 m away: blade must stay off
    assert not blade_allowed(True, math.inf, 1.65, .1, True, False, 1.0, 3.0)
    assert blade_allowed(True, math.inf, 1.65, .1, True, False, 3.5, 3.0)
    # V3 behaviour unchanged when no hold is requested
    assert blade_allowed(True, 1.9, 1.65, .1, True, False)
    assert not blade_allowed(True, 1.8, 1.65, .1, True, False)
    assert blade_allowed(True, 1.7, 1.65, .1, True, True)


def test_guard_remembers_vanished_close_person():
    from lawn_mower_mission.drive_guard import remembered
    prev = [(.6, .1), (5., 0.)]
    assert remembered([], prev, .5) == [(.6, .1)]
    assert remembered([], prev, 1.5) == []
    # V5: per-point memory keeps the vanished close point although another is seen
    assert remembered([(2., 0.)], prev, .2) == [(2., 0.), (.6, .1)]
    assert limit_approach(.3, remembered([], prev, .5)) == 0.
