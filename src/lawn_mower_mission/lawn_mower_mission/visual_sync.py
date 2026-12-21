"""Bounded, fair scheduler for Gazebo grass-tile pose requests (pure Python).

V3 fired one asynchronous set_pose request per changed tile in a single burst
and only forgot a request when its response arrived. Requests that never got a
response stayed "pending" forever, so the visual sync froze after ~10 tiles.

This scheduler keeps at most `max_inflight` requests outstanding, times them
out, retries with a short back-off, ignores late responses to superseded
requests and orders work by: threshold crossings first, then distance to the
robot, with an ageing term so that every tile is eventually served.
"""
import math


class TileSync:

    def __init__(self, max_inflight=4, timeout=3.0, tolerance=0.005,
                 backoff=1.0, age_weight=2.0, crossing_bonus=50.0):
        self.max_inflight = max_inflight
        self.timeout = timeout
        self.tol = tolerance
        self.backoff = backoff
        self.age_weight = age_weight
        self.crossing_bonus = crossing_bonus
        self.desired = {}       # key -> (z, crossed_threshold, since)
        self.shown = {}         # key -> z confirmed by the simulator
        self.inflight = {}      # key -> (request_id, sent_time, z)
        self.retry_at = {}      # key -> earliest time for the next attempt
        self.next_id = 0
        self.stats = dict(sent=0, ok=0, failed=0, timeouts=0, retries=0, late=0,
                          lat_sum=0.0, lat_max=0.0)

    # ------------------------------------------------------------ desired
    def set_desired(self, key, z, now, raised=None):
        """Register the wanted tile height; `raised` = above mowing threshold."""
        old = self.desired.get(key)
        if old is not None and abs(old[0] - z) < self.tol:
            return
        shown = self.shown.get(key)
        crossed = (shown is None or raised is None
                   or (shown > 0.0) != bool(raised))
        self.desired[key] = (z, crossed, now if old is None or crossed else old[2])

    def out_of_sync(self, key):
        d = self.desired.get(key)
        s = self.shown.get(key)
        return d is not None and (s is None or abs(s - d[0]) >= self.tol)

    # ------------------------------------------------------------- engine
    def expire(self, now):
        for key, (rid, sent, _) in list(self.inflight.items()):
            if now - sent > self.timeout:
                del self.inflight[key]
                self.stats['timeouts'] += 1
                self.retry_at[key] = now + self.backoff

    def select(self, now, robot_xy=None, centers=None):
        """Return up to the free in-flight slots of (key, z, request_id)."""
        self.expire(now)
        free = self.max_inflight - len(self.inflight)
        if free <= 0:
            return []
        cands = []
        for key, (z, crossed, since) in self.desired.items():
            if key in self.inflight or not self.out_of_sync(key):
                continue
            if self.retry_at.get(key, -math.inf) > now:
                continue
            dist = 0.0
            if robot_xy is not None and centers is not None and key in centers:
                cx, cy = centers[key]
                dist = math.hypot(cx - robot_xy[0], cy - robot_xy[1])
            score = dist - self.age_weight * (now - since)
            if crossed:
                score -= self.crossing_bonus
            cands.append((score, key, z))
        cands.sort()
        out = []
        for _, key, z in cands[:free]:
            self.next_id += 1
            if key in self.retry_at:
                self.stats['retries'] += 1
                del self.retry_at[key]
            self.inflight[key] = (self.next_id, now, z)
            self.stats['sent'] += 1
            out.append((key, z, self.next_id))
        return out

    def complete(self, key, request_id, success, now):
        """Handle a response; stale responses of superseded requests are ignored."""
        cur = self.inflight.get(key)
        if cur is None or cur[0] != request_id:
            self.stats['late'] += 1
            return False
        del self.inflight[key]
        if success:
            self.shown[key] = cur[2]
            lat = now - cur[1]
            self.stats['ok'] += 1
            self.stats['lat_sum'] += lat
            self.stats['lat_max'] = max(self.stats['lat_max'], lat)
            d = self.desired.get(key)
            if d is not None and abs(d[0] - cur[2]) < self.tol:
                self.desired[key] = (d[0], False, d[2])
        else:
            self.stats['failed'] += 1
            self.retry_at[key] = now + self.backoff
        return success

    # -------------------------------------------------------- diagnostics
    def summary(self):
        synced = sum(1 for k in self.desired if not self.out_of_sync(k))
        s = self.stats
        mean = s['lat_sum'] / s['ok'] if s['ok'] else 0.0
        return dict(tiles=len(self.desired), synced=synced, acked=len(self.shown),
                    inflight=len(self.inflight), sent=s['sent'], ok=s['ok'],
                    failed=s['failed'], timeouts=s['timeouts'], retries=s['retries'],
                    late=s['late'], lat_mean_ms=round(1000 * mean, 1),
                    lat_max_ms=round(1000 * s['lat_max'], 1))
