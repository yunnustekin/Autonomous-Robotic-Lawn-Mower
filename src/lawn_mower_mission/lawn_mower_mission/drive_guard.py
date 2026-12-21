"""Single simulation bridge input. Reject invalid twists and stop on command loss.

/cmd_vel (Nav2 velocity smoother, docking server) -> checks -> /drive/checked
-> ros_gz_bridge -> Gazebo DiffDrive. Checks, in order:
  1. every component finite (else zero + REJECT_TWIST)
  2. clamp to the platform limits
  3. person-candidate feed fresh (sim time AND wall time), else stop
  4. approach limit toward the closest person point (base frame):
     slow to 0.12 m/s inside 1.35 m, no linear motion toward it inside 0.90 m.
     Turning and moving away stay allowed.
A wall-clock watchdog publishes zero when no fresh command arrived, so a
command issued before a simulator pause is never replayed after resume.
V4: node runs on simulation time (use_sim_time), publishes drive_guard/status.
V5: predictive layer on top (people/tracks from the LiDAR tracker):
  5. predicted footprint-to-body clearance for the next 3 s; if it falls
     below 0.5 m and stopping is safer, yield before the crossing
     (YIELD_PREDICT); if even stopping leaves < 0.3 m, drive straight
     forward/backward when that clearly increases the clearance AND the swept
     path is free in the raw scan (ESCAPE); otherwise stop (STOP_PREDICT).
     Escape is only used in the navigation states, never at a station.
  Memory is per point: a close point that vanished while other people are
  still visible is kept for 1 s as well.
"""
import math

from .people_tracker import choose_motion

V_MAX, W_MAX = .6, 1.5
STOP_DIST, SLOW_DIST, SLOW_SPEED, CORRIDOR = .90, 1.35, .12, .67
MEMORY = 1.0     # s: close person points are kept if they suddenly vanish


def remembered(current, previous, age, match=0.6):
    """Keep previous close points (<= SLOW_DIST) that have no current point
    within `match` m, for MEMORY s (a walker very close to / inside the robot
    outline can disappear from the LiDAR while other people stay visible).
    Points far away are never remembered."""
    if age is None or not 0 <= age <= MEMORY:
        return current
    kept = [(x, y) for x, y in previous if math.hypot(x, y) <= SLOW_DIST
            and all(math.hypot(x - a, y - b) > match for a, b in current)]
    return list(current) + kept


ESCAPE_STATES = ('GOTO_PATCH', 'MOW_PATCH', 'GOTO_STATION', 'PLAN')


def checked(v, w):
    if not (math.isfinite(v) and math.isfinite(w)):
        return 0.0, 0.0
    return min(V_MAX, max(-V_MAX, v)), min(W_MAX, max(-W_MAX, w))


def limit_approach(v, points, offset=0.0):
    """Points are person points relative to the axle (x forward, y left).

    `offset` is added to x (kept for points given in the laser frame)."""
    for x, y in points:
        x += offset
        if v*x <= 0 or abs(y) > CORRIDOR:
            continue
        if abs(x) <= STOP_DIST:
            return 0.0
        if abs(x) <= SLOW_DIST:
            v = math.copysign(min(SLOW_SPEED, abs(v)), v)
    return v


def fresh(age, limit):
    return age is not None and 0.0 <= age <= limit


def main(args=None):
    import time
    import rclpy
    from rclpy.clock import Clock, ClockType
    import json
    from geometry_msgs.msg import Twist, PoseArray
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import String
    rclpy.init(args=args)
    n = rclpy.create_node('drive_guard')       # use_sim_time from mission.yaml
    n.declare_parameter('command_timeout', 0.4)       # s, sim and wall
    n.declare_parameter('candidate_timeout', 0.75)    # s, sim
    n.declare_parameter('candidate_wall_timeout', 1.5)
    cmd_to = n.get_parameter('command_timeout').value
    cand_to = n.get_parameter('candidate_timeout').value
    cand_wall_to = n.get_parameter('candidate_wall_timeout').value
    out = n.create_publisher(Twist, '/drive/checked', 1)
    status_pub = n.create_publisher(String, '/drive_guard/status', 1)
    log = n.get_logger()
    st = dict(last=None, last_wall=None, observed=None, observed_wall=None,
              state='?', status='', candidates=[])

    def now():
        return n.get_clock().now().nanoseconds / 1e9

    def set_status(s):
        if s != st['status']:
            st['status'] = s
            status_pub.publish(String(data=s))

    def on_state(msg):
        st['state'] = msg.data

    def on_candidates(msg):
        pts = [(p.position.x, p.position.y) for p in msg.poses]
        t = now()
        last = st.get('close')
        st['candidates'] = remembered(pts, last[1] if last else [],
                                      None if last is None else t - last[0])
        close = [(x, y) for x, y in pts if math.hypot(x, y) <= SLOW_DIST]
        if close:
            st['close'] = (t, close)
        st['observed'] = now()
        st['observed_wall'] = time.monotonic()

    n.create_subscription(PoseArray, '/people/relative', on_candidates, 1)
    n.declare_parameter('laser_x', 0.10)
    laser_x = n.get_parameter('laser_x').value
    st.update(tracks=[], tracks_t=None, scan=[], scan_t=None, escape_until=-1.0,
              escape_vw=(0.0, 0.0))

    def on_tracks(msg):
        d = json.loads(msg.data)
        st['tracks'] = [(a['x'], a['y'], a['vx'], a['vy']) for a in d['tracks'] if a['moving']]
        st['tracks_t'] = now()

    def on_scan(msg):
        pts = []
        a = msg.angle_min
        for r in msg.ranges:
            if math.isfinite(r) and msg.range_min <= r <= 4.0:
                pts.append((laser_x + r * math.cos(a), r * math.sin(a)))
            a += msg.angle_increment
        st['scan'], st['scan_t'] = pts, now()

    n.create_subscription(String, '/people/tracks', on_tracks, 1)
    n.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)

    def predictive(v, w, t_sim):
        """V5 predictive yield / escape; returns (v, w, status)."""
        if st['tracks_t'] is None or not fresh(t_sim - st['tracks_t'], cand_to):
            return v, w, 'OK'
        scan_ok = st['scan_t'] is not None and fresh(t_sim - st['scan_t'], cand_to)
        if not scan_ok:                 # unknown surroundings: never escape blind
            obstacles = [(0.5 * math.cos(a / 10), 0.45 * math.sin(a / 10)) for a in range(63)]
        else:
            obstacles = st['scan'] + st['candidates']
        prefer = choose_motion.last_sign if t_sim < st['escape_until'] + 1.0 else None
        v2, w2, status = choose_motion(st['tracks'], v, obstacles, w_cmd=w, prefer=prefer)
        if status == 'ESCAPE' and st['state'] not in ESCAPE_STATES:
            return 0.0, 0.0, 'STOP_PREDICT'
        if status == 'ESCAPE':
            st['escape_until'], st['escape_vw'] = t_sim + 0.8, (v2, w2)
        elif t_sim < st['escape_until'] and status != 'OK':
            v2, w2, status = *st['escape_vw'], 'ESCAPE'     # commit 0.8 s to an escape
        return v2, w2, status

    def command(msg):
        t_sim, t_wall = now(), time.monotonic()
        st['last'], st['last_wall'] = t_sim, t_wall
        t = Twist()
        values = [a for q in (msg.linear, msg.angular) for a in (q.x, q.y, q.z)]
        if not all(map(math.isfinite, values)):
            log.error(f'REJECT_TWIST sim={t_sim:.3f} state={st["state"]} input={values}',
                      throttle_duration_sec=1.0)
            set_status('REJECT_TWIST')
        else:
            t.linear.x, t.angular.z = checked(msg.linear.x, msg.angular.z)
            obs, obs_w = st['observed'], st['observed_wall']
            if not (fresh(None if obs is None else t_sim - obs, cand_to)
                    and fresh(None if obs_w is None else t_wall - obs_w, cand_wall_to)):
                t.linear.x = 0.0
                t.angular.z = 0.0
                log.warn(f'WAIT_CANDIDATES sim={t_sim:.3f}: proximity feed stale',
                         throttle_duration_sec=5.0)
                set_status('WAIT_CANDIDATES')
            else:
                limited = limit_approach(t.linear.x, st['candidates'])
                pv, pw, pstat = predictive(limited, t.angular.z, t_sim)
                if pstat == 'ESCAPE':
                    log.warn(f'ESCAPE sim={t_sim:.3f} v={pv:.2f} w={pw:.2f} (walker predicted to '
                             'reach the robot; swept path free)', throttle_duration_sec=1.0)
                    t.angular.z = pw
                    set_status('ESCAPE')
                elif pstat != 'OK' and (pv, pw) != (limited, t.angular.z):
                    t.angular.z = pw
                    log.info(f'{pstat} sim={t_sim:.3f} v={limited:.3f} -> {pv:.3f}',
                             throttle_duration_sec=.5)
                    set_status(pstat)
                elif limited != t.linear.x:
                    log.info(f'YIELD sim={t_sim:.3f} v={t.linear.x:.3f} limited={limited:.3f}',
                             throttle_duration_sec=.5)
                    set_status('STOP_PERSON' if limited == 0.0 else 'SLOW_PERSON')
                else:
                    set_status('OK')
                t.linear.x = pv
        out.publish(t)

    def watchdog():
        # wall clock: keeps working while the simulator is paused
        lw, ls = st['last_wall'], st['last']
        if not (fresh(None if lw is None else time.monotonic() - lw, cmd_to)
                and fresh(None if ls is None else now() - ls, cmd_to)):
            out.publish(idle_escape())

    def idle_escape():
        """V5: no motion command (robot standing between goals): still escape
        from a walker predicted to walk into the robot, in navigation states."""
        t_sim = now()
        obs, obs_w = st['observed'], st['observed_wall']
        if (st['state'] not in ESCAPE_STATES
                or not fresh(None if obs is None else t_sim - obs, cand_to)
                or not fresh(None if obs_w is None else time.monotonic() - obs_w, cand_wall_to)):
            return Twist()
        tw = Twist()
        v, w, status = predictive(0.0, 0.0, t_sim)
        if status == 'ESCAPE':
            log.warn(f'ESCAPE (idle) sim={t_sim:.3f} v={v:.2f} w={w:.2f}',
                     throttle_duration_sec=1.0)
            set_status('ESCAPE')
            tw.linear.x, tw.angular.z = v, w
        return tw

    n.create_subscription(String, '/mission/state', on_state, 1)
    n.create_subscription(Twist, '/cmd_vel', command, 1)
    n.create_timer(.05, watchdog, clock=Clock(clock_type=ClockType.STEADY_TIME))
    n.create_timer(1.0, lambda: status_pub.publish(String(data=st['status'] or 'IDLE')))
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:                   # noqa: BLE001 - context torn down by launch
        if rclpy.ok():
            raise
    finally:
        if rclpy.ok():
            out.publish(Twist())
        n.destroy_node()
        rclpy.try_shutdown()
