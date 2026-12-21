"""Check whether GPU LiDAR returns coincide with walking actors (observation only).

Actor positions: scripted SDF trajectory at the simulator stamp (tools/audit.py).
Robot pose: Gazebo ground truth (gz topic --json-output). For every walker within
`max_r` m, report the scan range at the predicted bearing (+/- 2 beams) vs the
predicted distance. Usage: python3 tools/actor_lidar_probe.py <seconds> [out.csv]
"""
import csv
import math
import sys
import time
import xml.etree.ElementTree as et
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit  # noqa: E402

LASER_X = 0.10


def main():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    dur = float(sys.argv[1])
    world = et.parse(Path(__file__).resolve().parents[1]
                     / 'src/lawn_mower_gazebo/worlds/lawn.sdf').find('world')
    tracks = audit.actor_tracks(world)
    rclpy.init()
    n = rclpy.create_node('actor_lidar_probe')
    st = dict(robot=None)
    rows = []

    def on_scan(s):
        if st['robot'] is None:
            return
        stamp = s.header.stamp.sec + s.header.stamp.nanosec * 1e-9
        rx, ry, ryaw = st['robot']
        lx, ly = rx + LASER_X * math.cos(ryaw), ry + LASER_X * math.sin(ryaw)
        for name, wps in tracks.items():
            ax, ay = audit.actor_at(wps, stamp)
            d = math.hypot(ax - lx, ay - ly)
            if d > 8.0:
                continue
            b = math.atan2(ay - ly, ax - lx) - ryaw
            b = math.atan2(math.sin(b), math.cos(b))
            i = int(round((b - s.angle_min) / s.angle_increment))
            win = [s.ranges[k % len(s.ranges)] for k in range(i - 2, i + 3)]
            win = [r for r in win if math.isfinite(r) and s.range_min < r < s.range_max]
            m = min(win) if win else math.inf
            rows.append((round(stamp, 2), name, round(d, 2), round(m, 2),
                         int(abs(m - d) < 0.6)))

    import json
    import subprocess
    import threading
    proc = subprocess.Popen(['gz', 'topic', '-e', '-t', '/world/lawn/dynamic_pose/info',
                             '--json-output'], stdout=subprocess.PIPE, text=True)

    def reader():
        for line in proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            for ps in msg.get('pose', []):
                if ps.get('name') == 'lawn_mower':
                    p, q = ps.get('position', {}), ps.get('orientation', {})
                    qw, qz = float(q.get('w', 1.0)), float(q.get('z', 0.0))
                    st['robot'] = (float(p.get('x', 0)), float(p.get('y', 0)),
                                   math.atan2(2 * qw * qz, 1 - 2 * qz * qz))
    threading.Thread(target=reader, daemon=True).start()
    n.create_subscription(LaserScan, '/scan', on_scan, qos_profile_sensor_data)
    end = time.monotonic() + dur
    while time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.1)
    proc.terminate()
    n.destroy_node()
    rclpy.try_shutdown()
    by = {}
    for r in rows:
        by.setdefault(r[1], []).append(r)
    for name, rs in sorted(by.items()):
        hit = sum(r[4] for r in rs)
        print(f'{name}: scans_in_range={len(rs)} lidar_match={hit} '
              f'example={rs[len(rs) // 2]}')
    if not rows:
        print('no walker within 8 m during the probe')
    if len(sys.argv) > 2:
        with open(sys.argv[2], 'w') as f:
            w = csv.writer(f)
            w.writerow(['sim_s', 'walker', 'pred_dist_m', 'scan_min_m', 'match'])
            w.writerows(rows)


if __name__ == '__main__':
    main()
