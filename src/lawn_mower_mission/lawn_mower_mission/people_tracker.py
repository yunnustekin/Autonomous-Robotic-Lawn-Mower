"""V5 person tracking, prediction and virtual-obstacle geometry (pure Python).

Only LiDAR detections are used (never simulator ground truth).

* Tracker: nearest-neighbour association of person clusters (map frame)
  across scans, velocity = least-squares slope over the last ~1 s of
  positions (robust to centroid jitter), coasting of vanished tracks
  (longer when the track vanished close to the robot).
* obstacle_points(): filled discs around every track plus predicted future
  discs of moving tracks, in the robot frame, minus the robot outline, for a
  Nav2 obstacle-layer PointCloud2 source (protects feet below the scan plane).
* min_clearance()/choose_motion(): predicted footprint-to-body clearance for
  a straight robot motion, used by drive_guard for early yielding and for a
  safe escape when a walker approaches a stationary robot.
"""
import math

BODY_R = 0.25          # m, walker body radius used for prediction
HALF_L, HALF_W = 0.32, 0.26


class Track:
    __slots__ = ('id', 'x', 'y', 'vx', 'vy', 't_seen', 'hits', 'hist', 'close', 'x0', 'y0',
                 'disp')

    def __init__(self, tid, x, y, t):
        self.id, self.x, self.y, self.vx, self.vy = tid, x, y, 0.0, 0.0
        self.t_seen, self.hits, self.hist, self.close = t, 1, [(t, x, y)], False
        self.x0, self.y0, self.disp = x, y, 0.0     # largest distance from first sighting

    def speed(self):
        return math.hypot(self.vx, self.vy)


def lsq_velocity(hist):
    """Least-squares slope of x(t), y(t)."""
    n = len(hist)
    if n < 3 or hist[-1][0] - hist[0][0] < 0.3:
        return 0.0, 0.0
    tm = sum(h[0] for h in hist) / n
    xm = sum(h[1] for h in hist) / n
    ym = sum(h[2] for h in hist) / n
    den = sum((h[0] - tm) ** 2 for h in hist)
    if den <= 1e-9:
        return 0.0, 0.0
    return (sum((h[0] - tm) * (h[1] - xm) for h in hist) / den,
            sum((h[0] - tm) * (h[2] - ym) for h in hist) / den)


class Tracker:

    def __init__(self, gate=0.8, window=1.0, coast_far=1.0, coast_close=3.0,
                 close_range=2.5, vmax=2.0, extrapolate_cap=1.0):
        self.gate, self.window = gate, window
        self.coast_far, self.coast_close, self.close_range = coast_far, coast_close, close_range
        self.vmax, self.cap = vmax, extrapolate_cap
        self.tracks = []
        self.next_id = 0

    def position(self, tr, t):
        dt = min(max(t - tr.t_seen, 0.0), self.cap)
        return tr.x + tr.vx * dt, tr.y + tr.vy * dt

    def update(self, dets, t, robot_xy):
        """dets: [(x, y), ...] map frame. Returns the live track list."""
        pairs = []
        for i, tr in enumerate(self.tracks):
            px, py = self.position(tr, t)
            g = self.gate + 0.3 * min(t - tr.t_seen, 3.0)
            for j, (x, y) in enumerate(dets):
                d = math.hypot(x - px, y - py)
                if d <= g:
                    pairs.append((d, i, j))
        pairs.sort()
        used_t, used_d = set(), set()
        for _, i, j in pairs:
            if i in used_t or j in used_d:
                continue
            used_t.add(i)
            used_d.add(j)
            tr = self.tracks[i]
            x, y = dets[j]
            tr.hist.append((t, x, y))
            tr.hist = [h for h in tr.hist if t - h[0] <= self.window]
            vx, vy = lsq_velocity(tr.hist)
            s = math.hypot(vx, vy)
            if s > self.vmax:
                vx, vy = vx * self.vmax / s, vy * self.vmax / s
            tr.vx, tr.vy, tr.x, tr.y, tr.t_seen = vx, vy, x, y, t
            tr.disp = max(tr.disp, math.hypot(x - tr.x0, y - tr.y0))
            tr.hits += 1
        for j, (x, y) in enumerate(dets):
            if j not in used_d:
                self.tracks.append(Track(self.next_id, x, y, t))
                self.next_id += 1
        live = []
        rx, ry = robot_xy
        for tr in self.tracks:
            if tr.t_seen == t:
                tr.close = math.hypot(tr.x - rx, tr.y - ry) <= self.close_range
            limit = self.coast_close if tr.close else self.coast_far
            if t - tr.t_seen <= limit:
                live.append(tr)
        self.tracks = live
        return live


MIN_DISPLACEMENT = 0.7   # m: a seated person's cluster centroid shifts with the
#                          viewpoint (V5 crossing run: false ESCAPE while the robot
#                          rotated next to seated_person_0) but never this far


def moving(tr, threshold=0.3, min_hits=4):
    return tr.hits >= min_hits and tr.speed() >= threshold and tr.disp >= MIN_DISPLACEMENT


def disc(cx, cy, r, step=0.07):
    out = []
    n = int(r / step)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x, y = i * step, j * step
            if x * x + y * y <= r * r:
                out.append((cx + x, cy + y))
    return out


def to_base(x, y, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = x - pose[0], y - pose[1]
    return c * dx + s * dy, -s * dx + c * dy


def obstacle_points(tracker, tracks, t, base_pose, r_static=1.1, r_moving=0.8,
                    horizon=1.5, step_t=0.5, margin=0.15, max_dist=8.0):
    """Virtual person obstacles in the robot frame (x forward, y left)."""
    pts = []
    for tr in tracks:
        px, py = tracker.position(tr, t)
        centres = []
        if moving(tr):
            centres.append((px, py, r_moving))
            k = 1
            while k * step_t <= horizon + 1e-9:
                centres.append((px + tr.vx * k * step_t, py + tr.vy * k * step_t, r_moving))
                k += 1
        else:
            centres.append((px, py, r_static))
        for cx, cy, r in centres:
            bx, by = to_base(cx, cy, base_pose)
            if math.hypot(bx, by) > max_dist + r:
                continue
            for x, y in disc(bx, by, r):
                if abs(x) <= HALF_L + margin and abs(y) <= HALF_W + margin:
                    continue        # never mark under the robot: no self-blockage
                pts.append((x, y))
    return pts


def clearing_ring(radius=8.0, n=1440):
    return [(radius * math.cos(2 * math.pi * k / n), radius * math.sin(2 * math.pi * k / n))
            for k in range(n)]


def rect_clearance(px, py, hl=HALF_L, hw=HALF_W):
    """Signed distance from the robot rectangle to a point (negative inside)."""
    dx, dy = abs(px) - hl, abs(py) - hw
    if dx <= 0 and dy <= 0:
        return max(dx, dy)
    return math.hypot(max(dx, 0.0), max(dy, 0.0))


def rollout(v, w, horizon=3.0, dt=0.1, turn_to=None, w_turn=1.0):
    """Robot poses (t, x, y, th) from the current pose. With `turn_to` (rad,
    relative) the robot first turns on the spot at w_turn, then drives
    straight with speed v; otherwise constant (v, w)."""
    out, x, y, th = [], 0.0, 0.0, 0.0
    for k in range(int(round(horizon / dt)) + 1):
        out.append((k * dt, x, y, th))
        if turn_to is not None:
            err = turn_to - th
            if abs(err) > 1e-6:
                step = math.copysign(min(abs(err), w_turn * dt), err)
                th += step
                continue
            x += v * math.cos(th) * dt
            y += v * math.sin(th) * dt
        else:
            x += v * math.cos(th) * dt
            y += v * math.sin(th) * dt
            th += w * dt
    return out


def poses_clearance(rel_tracks, poses):
    best, tbest = math.inf, 0.0
    for t, rx, ry, th in poses:
        c, s = math.cos(th), math.sin(th)
        for x, y, vx, vy in rel_tracks:
            dx, dy = x + vx * t - rx, y + vy * t - ry
            cl = rect_clearance(c * dx + s * dy, -s * dx + c * dy) - BODY_R
            if cl < best:
                best, tbest = cl, t
    return best, tbest


def traj_clearance(rel_tracks, v, w=0.0, horizon=3.0, dt=0.1):
    """Predicted min footprint-to-body clearance when the robot follows
    (v, w) and every tracked person keeps its velocity. rel_tracks:
    [(x, y, vx, vy)] in the robot frame, velocities over ground."""
    return poses_clearance(rel_tracks, rollout(v, w, horizon, dt))


def min_clearance(rel_tracks, v, horizon=3.0, dt=0.1):
    """Straight motion with speed v (kept for the V5 tests)."""
    return traj_clearance(rel_tracks, v, 0.0, horizon, dt)


def path_free(points, v, w=0.0, duration=2.0, margin=0.10, dt=0.1, turn_to=None):
    """No obstacle point (robot frame, now) enters the outline + margin along
    the first `duration` s of the motion. Points already inside the outline
    now (a walker overlapping the robot, own body) are ignored."""
    near = [(x, y) for x, y in points if math.hypot(x, y) <= abs(v) * duration + 1.0
            and not (abs(x) <= HALF_L and abs(y) <= HALF_W)]
    for _, rx, ry, th in rollout(v, w, duration, dt, turn_to)[1:]:
        c, s = math.cos(th), math.sin(th)
        for x, y in near:
            dx, dy = x - rx, y - ry
            if abs(c * dx + s * dy) <= HALF_L + margin and abs(-s * dx + c * dy) <= HALF_W + margin:
                return False
    return True


YIELD_CLEAR = 0.50     # m predicted clearance below which the robot yields
ESCAPE_CLEAR = 0.30    # m predicted clearance below which escape is considered
ESCAPE_GAIN = 0.15     # m an escape must gain over stopping / continuing
HORIZON = 5.0          # s; V5 crossing run 3: 3 s missed walkers overtaking from behind
# escape manoeuvres: turn on the spot to a relative heading, then straight
ESCAPE_MOTIONS = [(phi, v) for phi in (0.0, 0.785, -0.785, 1.571, -1.571, 2.356, -2.356, 3.1416)
                  for v in (0.30, -0.25)]
W_TURN = 1.0


def first_command(phi, v):
    """Command for the current control cycle of a turn-then-drive manoeuvre."""
    if abs(phi) > 0.12:
        return 0.0, math.copysign(W_TURN, phi)
    return v, 0.0


def choose_motion(rel_tracks, v_cmd, obstacles, horizon=HORIZON, w_cmd=0.0, prefer=None):
    """Returns (v, w, status[, manoeuvre]). status: OK | YIELD_PREDICT | ESCAPE |
    STOP_PREDICT. `prefer` = turn sign of the running escape (-1, 0, 1): a
    manoeuvre turning the same way (or straight) gets a 0.1 m bonus, so the
    robot does not dither between left and right. The chosen manoeuvre's
    turn sign is left in choose_motion.last_sign."""
    if not rel_tracks:
        return v_cmd, w_cmd, 'OK'
    c_cmd, _ = traj_clearance(rel_tracks, v_cmd, w_cmd, horizon)
    if c_cmd >= YIELD_CLEAR:
        return v_cmd, w_cmd, 'OK'
    c_stop, _ = traj_clearance(rel_tracks, 0.0, 0.0, horizon)
    if c_stop >= ESCAPE_CLEAR and c_stop > c_cmd + 0.05:
        return 0.0, 0.0, 'YIELD_PREDICT'
    base = max(c_cmd, c_stop)
    scored = []
    for phi, v in ESCAPE_MOTIONS:
        c, _ = poses_clearance(rel_tracks, rollout(v, 0.0, horizon, 0.1, phi, W_TURN))
        if prefer is not None and (phi == 0.0 or math.copysign(1, phi) == prefer):
            c += 0.1                    # hysteresis toward the running manoeuvre
        scored.append((c, phi, v))
    scored.sort(reverse=True)
    for c, phi, v in scored:
        if c <= base + ESCAPE_GAIN:
            break
        if path_free(obstacles, v, 0.0, duration=abs(phi) / W_TURN + 1.5, turn_to=phi):
            vv, ww = first_command(phi, v)
            choose_motion.last_sign = 0 if phi == 0.0 else int(math.copysign(1, phi))
            choose_motion.last = (phi, v)
            return vv, ww, 'ESCAPE'
    if c_stop >= c_cmd:
        return 0.0, 0.0, 'STOP_PREDICT'
    return v_cmd, w_cmd, 'OK'


choose_motion.last_sign = 0
choose_motion.last = None
