"""Independent human-clearance evaluator (V4/V5). Never feeds navigation.

V5: seated clearance uses the EXACT ground projection of every SDF collision
primitive below 0.40 m (dense sampling, shoes included) whenever the circle
approximation is below 0.6 m (column <name>_src = exact|approx); the audit
waits up to 180 s for the first Gazebo sample, so it can be started together
with the simulation; the summary reports when the robot first moved and
overlap intervals (count and duration).

Ground truth sources (simulator, not robot perception):
  * robot pose: Gazebo /world/lawn/dynamic_pose/info read with `gz topic --json-output`
  * seated people: static model poses + collision primitives from lawn.sdf
  * walking actors: Gazebo pose if present in the same message; otherwise the
    scripted SDF waypoint trajectory evaluated at the SAME simulator stamp
    (source column says which one was used)

Per sample and person the CSV gives three different quantities:
  centre_m     robot axle centre -> person origin distance
  clear_m      robot footprint rectangle (0.64 x 0.52 m) -> person geometry
               (seated: collision primitives below 0.40 m height projected to
               the ground plane; actor: circle of radius ACTOR_R)
  contact      clear_m <= 0 (geometric overlap; actors have no collision, so
               an overlap is NOT a physical contact response in Gazebo)
Usage: python3 tools/audit.py results/clearance_<stamp>.csv [--summary-only CSV]
"""
import csv
import math
import sys
import time
import xml.etree.ElementTree as et
from pathlib import Path

HALF_L, HALF_W = 0.32, 0.26
ACTOR_R = 0.25          # walking person footprint radius (approximation)
MAX_Z = 0.40            # primitives fully above this height cannot touch the robot


def rect_clearance(px, py, robot):
    """Distance from robot footprint rectangle to point (world frame)."""
    rx, ry, ryaw = robot
    dx, dy = px - rx, py - ry
    c, s = math.cos(ryaw), math.sin(ryaw)
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    return math.hypot(max(abs(lx) - HALF_L, 0.0), max(abs(ly) - HALF_W, 0.0))


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def _pose(text):
    v = [float(a) for a in (text or '0 0 0 0 0 0').split()]
    return v + [0.0] * (6 - len(v))


def seated_circles(model):
    """Ground-projected circles (x, y, r) in world frame for low collision parts."""
    mx, my, _, _, _, myaw = _pose(model.findtext('pose'))
    c, s = math.cos(myaw), math.sin(myaw)
    out = []
    for col in model.iter('collision'):
        px, py, pz, _, pitch, yaw = _pose(col.findtext('pose'))
        g = col.find('geometry')
        pts = []
        if g.find('sphere') is not None:
            r = float(g.findtext('sphere/radius'))
            if pz - r > MAX_Z:
                continue
            pts = [(px, py, r)]
        elif g.find('cylinder') is not None:
            r = float(g.findtext('cylinder/radius'))
            ln = float(g.findtext('cylinder/length'))
            ax = (math.sin(pitch) * math.cos(yaw), math.sin(pitch) * math.sin(yaw),
                  math.cos(pitch))
            if pz - abs(ax[2]) * ln / 2 - r > MAX_Z:
                continue
            for k in range(5):
                t = (k / 4.0 - 0.5) * ln
                if pz + ax[2] * t - r <= MAX_Z:
                    pts.append((px + ax[0] * t, py + ax[1] * t, r))
        elif g.find('box') is not None:
            sx, sy, sz = (float(a) for a in g.findtext('box/size').split())
            if pz - sz / 2 > MAX_Z:
                continue
            pts = [(px, py, math.hypot(sx, sy) / 2)]
        for x, y, r in pts:
            out.append((mx + c * x - s * y, my + s * x + c * y, r))
    return out


def actor_tracks(world):
    tracks = {}
    for a in world.findall('actor'):
        if not a.get('name', '').startswith('walker_'):
            continue        # V6 joggers run outside the fence (not lawn people)
        wps = [(float(w.findtext('time')), *_pose(w.findtext('pose'))[:2])
               for w in a.iter('waypoint')]
        if wps:
            tracks[a.get('name')] = wps
    return tracks


def actor_at(wps, t):
    """Linear interpolation of a looping waypoint script at simulator time t."""
    period = wps[-1][0]
    t = t % period if period > 0 else 0.0
    for (t0, x0, y0), (t1, x1, y1) in zip(wps, wps[1:]):
        if t0 <= t <= t1:
            f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return x0 + f * (x1 - x0), y0 + f * (y1 - y0)
    return wps[-1][1], wps[-1][2]


def exact_points(model):
    """Dense ground-projected sample points (world frame) of every collision
    primitive whose lowest point is below MAX_Z (boxes, spheres, cylinders)."""
    mx, my, _, _, _, myaw = _pose(model.findtext('pose'))
    c, s = math.cos(myaw), math.sin(myaw)
    out = []
    for col in model.iter('collision'):
        px, py, pz, _, pitch, yaw = _pose(col.findtext('pose'))
        g = col.find('geometry')
        pts = []
        if g.find('box') is not None:
            sx, sy, sz = map(float, g.findtext('box/size').split())
            if pz - sz / 2 <= MAX_Z:
                pts = [(px + (i / 20 - .5) * sx, py + (j / 20 - .5) * sy)
                       for i in range(21) for j in range(21)
                       if i in (0, 20) or j in (0, 20)]      # outline is enough
        elif g.find('sphere') is not None:
            r = float(g.findtext('sphere/radius'))
            if pz - r <= MAX_Z:
                pts = [(px + r * math.cos(a / 48 * 2 * math.pi),
                        py + r * math.sin(a / 48 * 2 * math.pi)) for a in range(48)]
        elif g.find('cylinder') is not None:
            r = float(g.findtext('cylinder/radius'))
            ln = float(g.findtext('cylinder/length'))
            ax = (math.sin(pitch) * math.cos(yaw), math.sin(pitch) * math.sin(yaw),
                  math.cos(pitch))
            for k in range(21):
                t = (k / 20 - .5) * ln
                if pz + ax[2] * t - r <= MAX_Z:
                    pts += [(px + ax[0] * t + r * math.cos(a / 32 * 2 * math.pi),
                             py + ax[1] * t + r * math.sin(a / 32 * 2 * math.pi))
                            for a in range(32)]
        out += [(mx + c * x - s * y, my + s * x + c * y) for x, y in pts]
    return out


def overlap_intervals(times, flags, max_gap=0.5):
    """[(start, end)] of consecutive overlap samples."""
    out = []
    for t, f in zip(times, flags):
        if not f:
            continue
        if out and t - out[-1][1] <= max_gap:
            out[-1][1] = t
        else:
            out.append([t, t])
    return [tuple(x) for x in out]


def summarize(path):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        print('no samples')
        return
    names = sorted({k[:-8] for k in rows[0] if k.endswith('_clear_m') and k != 'min_clear_m'})
    ts = [float(r['world_s']) for r in rows]
    gap = max((b - a for a, b in zip(ts, ts[1:])), default=0.0)
    print(f'samples={len(rows)} sim={rows[0]["world_s"]}..{rows[-1]["world_s"]} '
          f'max_gap={gap:.3f} s {"COMPLETE-WINDOW" if gap <= 0.5 else "HAS-GAPS"} '
          '(coverage outside this window is NOT measured)')
    x0, y0 = float(rows[0]['robot_x']), float(rows[0]['robot_y'])
    moved = next((float(r['world_s']) for r in rows
                  if math.hypot(float(r['robot_x']) - x0, float(r['robot_y']) - y0) > 0.05), None)
    print(f'first sample {ts[0]:.2f} s; robot first moved >0.05 m at '
          f'{"never" if moved is None else f"{moved:.2f} s"} -> motion '
          f'{"covered from its start" if moved is not None and moved - ts[0] >= 2.0 else "NOT shown to be covered from its start (robot not stationary for the first 2 s of the audit)"}')
    for n in names:
        tl = [float(r['world_s']) for r in rows if r[n + '_clear_m'] not in ('', 'nan')]
        fl = [float(r[n + '_clear_m']) <= 0.0 for r in rows if r[n + '_clear_m'] not in ('', 'nan')]
        iv = overlap_intervals(tl, fl)
        if iv:
            print(f'  {n}: overlap intervals {len(iv)}, total '
                  f'{sum(b - a for a, b in iv) + 0.05 * len(iv):.2f} s: '
                  + ', '.join(f'{a:.1f}-{b:.1f}' for a, b in iv[:6]))
        vals = [(float(r[n + '_clear_m']), float(r[n + '_centre_m']), float(r['world_s']))
                for r in rows if r[n + '_clear_m'] not in ('', 'nan')]
        if not vals:
            print(f'{n}: no data')
            continue
        m = min(vals)
        contacts = sum(1 for v in vals if v[0] <= 0.0)
        src = {r.get(n + '_src', '') for r in rows} - {''}
        print(f'{n}: min_clear={m[0]:.3f} m (centre {m[1]:.3f} m) at {m[2]:.2f} s; '
              f'contact_samples={contacts}; source={",".join(sorted(src))}')


def main():
    if len(sys.argv) > 2 and sys.argv[1] == '--summary-only':
        summarize(sys.argv[2])
        return
    import json
    import subprocess
    world = et.parse(Path(__file__).resolve().parents[1]
                     / 'src/lawn_mower_gazebo/worlds/lawn.sdf').find('world')
    seated = {m.get('name'): seated_circles(m) for m in world.findall('model')
              if m.get('name', '').startswith('seated_person_')}
    exact = {m.get('name'): exact_points(m) for m in world.findall('model')
             if m.get('name', '').startswith('seated_person_')}
    seat_origin = {m.get('name'): _pose(m.findtext('pose'))[:2] for m in world.findall('model')
                   if m.get('name', '').startswith('seated_person_')}
    tracks = actor_tracks(world)
    people = sorted(seated) + sorted(tracks)
    # Gazebo ground truth read directly with gz-transport (the ROS bridge's
    # Pose_V -> TFMessage conversion drops the entity names).
    import signal
    import threading
    cmd = ['gz', 'topic', '-e', '-t', '/world/lawn/dynamic_pose/info', '--json-output']
    meta = dict(gz_starts=0, gz_exit_codes=[], restarts=0, gaps=[], stall_events=0)
    lines = []                         # queue filled by the reader thread
    cv = threading.Condition()
    state = dict(proc=None, stop=False)

    def spawn():
        # own session: a Ctrl+C / SIGINT to the audit process group does not
        # reach gz-transport-topic (it crashed once in libc free() on SIGINT)
        pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True,
                              start_new_session=True)
        meta['gz_starts'] += 1
        state['proc'] = pr

        def reader():
            for ln in pr.stdout:
                with cv:
                    lines.append(ln)
                    cv.notify()
            with cv:
                cv.notify()
        threading.Thread(target=reader, daemon=True).start()
        return pr

    def stop_gz():
        pr = state['proc']
        if pr is None or pr.poll() is not None:
            if pr is not None:
                meta['gz_exit_codes'].append(pr.returncode)
            return
        pr.terminate()                 # SIGTERM to gz only
        try:
            pr.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pr.kill()
            pr.wait()
        meta['gz_exit_codes'].append(pr.returncode)

    spawn()
    out = sys.argv[1]
    last, n, seen = -1.0, 0, set()
    last_wall = time.monotonic()
    prev_stamp = None
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    # a background job of a non-interactive shell starts with SIGINT ignored;
    # re-enable it explicitly (V5 crossing run: the audit ignored SIGINT and
    # only ended through its own stall detector)
    signal.signal(signal.SIGINT, signal.default_int_handler)

    def next_line():
        nonlocal last_wall
        while True:
            with cv:
                if not lines:
                    cv.wait(timeout=1.0)
                if lines:
                    last_wall = time.monotonic()
                    state['fails'] = 0
                    return lines.pop(0)
            pr = state['proc']
            if pr.poll() is not None or time.monotonic() - last_wall > (5.0 if n else 180.0):
                # stream ended or stalled while the audit should be running
                meta['stall_events'] += 1
                print(f'AUDIT_STREAM_LOST gz_exit={pr.poll()} after {n} samples; '
                      'restarting gz topic', flush=True)
                stop_gz()
                state['fails'] = state.get('fails', 0) + 1
                if state['fails'] > 3:     # no data after 3 restarts: simulator gone
                    print('AUDIT_END no Gazebo data after 3 restarts', flush=True)
                    raise KeyboardInterrupt
                meta['restarts'] += 1
                spawn()
                last_wall = time.monotonic()
    try:
        with open(out, 'x', buffering=1) as f:
            w = csv.writer(f)
            head = ['world_s', 'robot_x', 'robot_y', 'robot_yaw', 'min_clear_m', 'min_person']
            for p in people:
                head += [p + '_centre_m', p + '_clear_m', p + '_contact']
                head.append(p + '_src')     # gazebo | script | exact | approx
            w.writerow(head)
            while True:
                line = next_line()
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                st = msg.get('header', {}).get('stamp', {})
                stamp = float(st.get('sec', 0)) + float(st.get('nsec', 0)) * 1e-9
                poses = {}
                for ps in msg.get('pose', []):
                    name = ps.get('name', '')
                    if name != 'lawn_mower' and name not in tracks:
                        continue
                    pos, q = ps.get('position', {}), ps.get('orientation', {})
                    qw, qz = float(q.get('w', 1.0)), float(q.get('z', 0.0))
                    qx, qy = float(q.get('x', 0.0)), float(q.get('y', 0.0))
                    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
                    poses[name] = (float(pos.get('x', 0.0)), float(pos.get('y', 0.0)), yaw)
                if 'lawn_mower' not in poses or 0 <= stamp - last < .045:
                    continue
                if prev_stamp is not None and stamp - prev_stamp > 0.5:
                    meta['gaps'].append([round(prev_stamp, 3), round(stamp, 3)])
                    print(f'AUDIT_GAP {prev_stamp:.3f} -> {stamp:.3f} s', flush=True)
                prev_stamp = stamp
                if 'first_s' not in state:
                    state['first_s'] = round(stamp, 3)
                last = stamp
                if set(poses) - seen:
                    seen |= set(poses)
                    print('Gazebo pose entities used:', sorted(seen), flush=True)
                robot = poses['lawn_mower']
                row, best = [], (math.inf, '')
                for p in people:
                    if p in seated:
                        centre = math.dist(robot[:2], seat_origin[p])
                        clear = min(rect_clearance(x, y, robot) - r for x, y, r in seated[p])
                        src = 'approx'
                        if clear < 0.6:
                            clear = min(rect_clearance(x, y, robot) for x, y in exact[p])
                            src = 'exact'
                    else:
                        if p in poses:
                            ax, ay, src = poses[p][0], poses[p][1], 'gazebo'
                        else:
                            ax, ay = actor_at(tracks[p], stamp)
                            src = 'script'
                        centre = math.dist(robot[:2], (ax, ay))
                        clear = rect_clearance(ax, ay, robot) - ACTOR_R
                    best = min(best, (clear, p))
                    row += [round(centre, 3), round(clear, 3), int(clear <= 0.0)]
                    if src is not None:
                        row.append(src)
                w.writerow([round(stamp, 3), round(robot[0], 3), round(robot[1], 3),
                            round(robot[2], 3), round(best[0], 3), best[1], *row])
                n += 1
    except KeyboardInterrupt:
        pass
    finally:
        stop_gz()
        meta.update(samples=n, first_s=state.get('first_s'), last_s=round(last, 3) if n else None)
        meta['complete'] = bool(n) and not meta['gaps'] and meta['stall_events'] == 0
        with open(out[:-4] + '_meta.json', 'w') as mf:
            json.dump(meta, mf, indent=1)
    print(f'{n} samples written; meta: {meta}', flush=True)
    summarize(out)

if __name__ == '__main__':
    main()
