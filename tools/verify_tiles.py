"""Independent check of Gazebo grass tiles vs the grass model (observation only).

Reads the actual tile poses from Gazebo (/world/lawn/pose/info via `gz topic`)
and the current overgrown patches from ROS (/grass/overgrown). A tile is
"raised" in Gazebo when its top surface is above ground (z + t/2 > 0).
Prints matches / mismatches. Usage: python3 tools/verify_tiles.py [repeat] [gap_s]
"""
import math
import re
import subprocess
import sys
import time

T = 0.15
X0, Y0, P = -15.0, -10.0, 2.0


def gz_tiles():
    out = subprocess.run(['gz', 'topic', '-e', '-t', '/world/lawn/pose/info', '-n', '1'],
                         capture_output=True, text=True, timeout=15).stdout
    tiles = {}
    for m in re.finditer(r'name: "grass_tile_(\d+)_(\d+)".*?position \{(.*?)\}', out, re.S):
        z = re.search(r'z: ([-\de.+]+)', m.group(3))
        tiles[(int(m.group(1)), int(m.group(2)))] = float(z.group(1)) if z else 0.0
    return tiles


def ros_overgrown():
    import rclpy
    from geometry_msgs.msg import PoseArray
    rclpy.init()
    n = rclpy.create_node('verify_tiles')
    got = {}
    n.create_subscription(PoseArray, '/grass/overgrown', lambda m: got.setdefault('m', m), 10)
    end = time.monotonic() + 5
    while 'm' not in got and time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.2)
    n.destroy_node()
    rclpy.try_shutdown()
    if 'm' not in got:
        return None
    return {(int((p.position.x - X0) // P), int((p.position.y - Y0) // P)): p.position.z
            for p in got['m'].poses}


def main():
    rep = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    gap = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
    for k in range(rep):
        over = ros_overgrown()
        tiles = gz_tiles()
        raised = {key for key, z in tiles.items() if z + T / 2 > 0.0}
        if over is None:
            print('no /grass/overgrown message')
            return
        want = set(over)
        print(f'[{k}] gazebo_tiles={len(tiles)} raised={len(raised)} model_overgrown={len(want)} '
              f'match={len(raised & want)} raised_not_overgrown={sorted(raised - want)} '
              f'overgrown_not_raised={sorted(want - raised)}', flush=True)
        if k + 1 < rep:
            time.sleep(gap)


if __name__ == '__main__':
    main()
