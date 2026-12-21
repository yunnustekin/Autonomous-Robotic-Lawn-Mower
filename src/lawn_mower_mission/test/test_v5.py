"""V5 regression tests: tracking, prediction, virtual obstacles, escape,
per-point memory and the blade clear-evidence rule (pure Python)."""
import math

from lawn_mower_mission import people_tracker as ptk
from lawn_mower_mission.drive_guard import remembered
from lawn_mower_mission.trial import blade_allowed, Trial, TARGET_PATCHES


def _walk(tr, x0, y0, vx, vy, n=15, dt=0.1, robot=(10.0, 10.0), noise=0.0):
    t = 0.0
    for k in range(n):
        t = k * dt
        j = noise * (1 if k % 2 else -1)
        tr.update([(x0 + vx * t + j, y0 + vy * t - j)], t, robot)
    return t


def test_tracker_velocity_of_walker():
    tr = ptk.Tracker()
    _walk(tr, 0, 0, 0.8, 0.0, noise=0.05)
    (t,) = tr.tracks
    assert abs(t.vx - 0.8) < 0.15 and abs(t.vy) < 0.15
    assert ptk.moving(t)


def test_viewpoint_shift_of_seated_person_is_not_moving():
    tr = ptk.Tracker()
    _walk(tr, 0, 0, 0.6, 0.0, n=6)          # centroid drifts 0.3 m while robot turns
    assert not ptk.moving(tr.tracks[0])


def test_tracker_static_jitter_is_not_moving():
    tr = ptk.Tracker()
    _walk(tr, 0, 0, 0.0, 0.0, noise=0.06)
    assert not ptk.moving(tr.tracks[0])


def test_tracker_keeps_ids_for_two_people():
    tr = ptk.Tracker()
    for k in range(10):
        t = k * 0.1
        tr.update([(0.8 * t, 0.0), (5.0, 2.0 - 0.7 * t)], t, (0, 0))
    assert len(tr.tracks) == 2 and {x.hits for x in tr.tracks} == {10}


def test_close_track_coasts_longer_than_far():
    tr = ptk.Tracker(coast_far=1.0, coast_close=3.0, close_range=2.5)
    tr.update([(1.0, 0.0), (6.0, 0.0)], 0.0, (0.0, 0.0))
    live = tr.update([], 2.0, (0.0, 0.0))
    assert [round(x.x) for x in live] == [1]
    assert tr.update([], 3.5, (0.0, 0.0)) == []


def test_coasting_extrapolation_is_capped():
    tr = ptk.Tracker(extrapolate_cap=1.0)
    t_end = _walk(tr, 0, 0, 1.0, 0.0)
    x, _ = tr.position(tr.tracks[0], t_end + 5.0)
    assert x < 1.4 + 1.0 + 0.3


def test_obstacle_points_cover_seated_feet_and_skip_robot():
    tr = ptk.Tracker()
    tr.update([(2.0, 0.0)], 0.0, (0, 0))
    pts = ptk.obstacle_points(tr, tr.tracks, 0.0, (0.0, 0.0, 0.0), r_static=1.1)
    assert pts and max(math.hypot(x - 2.0, y) for x, y in pts) <= 1.1 + 1e-6
    # foot 0.8 m in front of the hip, robot side, is covered
    assert min(math.hypot(x - 1.2, y) for x, y in pts) < 0.06
    assert not any(abs(x) <= .47 and abs(y) <= .41 for x, y in pts)


def test_obstacle_points_include_prediction_for_walker():
    tr = ptk.Tracker()
    t = _walk(tr, 3.0, -3.0, 0.0, 0.8)
    pts = ptk.obstacle_points(tr, tr.tracks, t, (0.0, 0.0, 0.0), r_moving=0.8, horizon=1.5)
    y_now = -3.0 + 0.8 * t
    assert max(y for _, y in pts) > y_now + 0.8 * 1.5 + 0.5


def test_clearance_and_yield_before_crossing():
    # walker 3 m to the left, 2 m ahead, walking right (toward the robot path)
    tracks = [(2.0, 3.0, 0.0, -0.8)]
    c_go, _ = ptk.min_clearance(tracks, 0.5)
    c_stop, _ = ptk.min_clearance(tracks, 0.0)
    assert c_go < 0.5 < c_stop
    v, w, status = ptk.choose_motion(tracks, 0.5, [])
    assert v == 0.0 and status == 'YIELD_PREDICT'


def test_no_yield_when_walker_walks_away():
    assert ptk.choose_motion([(2.0, 1.0, 0.0, 0.8)], 0.4, []) == (0.4, 0.0, 'OK')


def test_escape_when_walker_heads_into_standing_robot():
    tracks = [(0.0, 2.5, 0.0, -0.8)]          # from the left, straight at the robot
    v, w, status = ptk.choose_motion(tracks, 0.0, [])
    assert status == 'ESCAPE' and (v, w) != (0.0, 0.0)
    c_esc, _ = ptk.traj_clearance(tracks, v, w)
    assert c_esc > ptk.traj_clearance(tracks, 0.0, 0.0)[0] + ptk.ESCAPE_GAIN


def test_escape_blocked_by_obstacles_stops_instead():
    tracks = [(0.0, 2.5, 0.0, -0.8)]
    # boxed in: obstacles all around the outline
    obstacles = [(0.5 * math.cos(a / 10), 0.45 * math.sin(a / 10)) for a in range(63)]
    v, w, status = ptk.choose_motion(tracks, 0.0, obstacles)
    assert (v, w) == (0.0, 0.0) and status == 'STOP_PREDICT'


def test_head_on_walker_in_corridor_escapes_sideways():
    # V5 crossing run 2: robot faces the walker (straight ahead, 2 m, 0.7 m/s),
    # offset 0.34 m from the walker line; backing up alone cannot escape
    tracks = [(3.0, 0.34, -0.7, 0.0)]
    v, w, status = ptk.choose_motion(tracks, 0.0, [])
    assert status == 'ESCAPE'
    phi, ve = ptk.choose_motion.last
    poses = ptk.rollout(ve, 0.0, ptk.HORIZON, 0.1, phi)
    assert ptk.poses_clearance(tracks, poses)[0] > 0.0 > ptk.traj_clearance(
        tracks, 0, 0, ptk.HORIZON)[0]
    # with a wall right behind the robot the escape must turn
    wall = [(-0.7, y / 10) for y in range(-10, 11)]
    v, w, status = ptk.choose_motion(tracks, 0.0, wall)
    assert status == "ESCAPE" and w != 0.0 and ptk.choose_motion.last[1] > 0


def test_memory_keeps_vanished_close_point_while_others_visible():
    prev = [(0.5, 0.1), (3.0, 3.0)]
    cur = [(3.0, 3.05)]                       # far person still seen, close one gone
    out = remembered(cur, prev, 0.3)
    assert (0.5, 0.1) in out and (3.0, 3.05) in out
    assert remembered(cur, prev, 1.5) == cur


def test_blade_needs_clear_evidence():
    # person point far, but an unconfirmed return at 0.9 m -> min() used by node
    assert not blade_allowed(True, min(3.0, 0.9), 1.65, 0.1, True, False, 10.0, 3.0)
    assert blade_allowed(True, min(3.0, 2.5), 1.65, 0.1, True, False, 10.0, 3.0)


def test_service_trial_sets_both():
    class B:
        soc = 0.9

    class Bin:
        level = 0.1
    tr = Trial('service')
    assert tr.observe(0.006, B, Bin) and B.soc == 0.20 and Bin.level == 1.0
    assert TARGET_PATCHES['seated'][0] == (3, 8)


def test_overtaking_walker_from_behind_leaves_the_lane():
    # V5 crossing run 3: robot mows along the walker lane (0.3 m/s), walker
    # 2.5 m behind at 0.7 m/s; the escape must leave the lane sideways
    tracks = [(-2.5, 0.08, 0.7, 0.0)]
    v, w, status = ptk.choose_motion(tracks, 0.3, [])
    assert status == 'ESCAPE' and w != 0.0
    phi, ve = ptk.choose_motion.last
    poses = ptk.rollout(ve, 0.0, ptk.HORIZON, 0.1, phi)
    assert ptk.poses_clearance(tracks, poses)[0] > 0.0
