"""docking_server: camera-based precision docking (ArUco visual servoing).

Action: lawn_mower_interfaces/action/Dock  (name: `dock`)
  undock=False  -> find the marker, align with its normal and drive in until
                   the camera is `target_distance` from the marker.
  undock=True   -> reverse straight back `undock_distance` metres (odometry).

The mission manager first brings the robot to a pre-dock pose ~1.5 m in front
of the station with Nav2 (coarse), then calls this action (fine alignment).
"""
import math
import threading
import time

import json

from geometry_msgs.msg import Twist
from lawn_mower_interfaces.action import Dock
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseArray
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import String

from .trial import aligned
from .aruco_utils import marker_relative_pose, MarkerDetector
from .docking_controller import DockingController
from .ros_utils import image_to_gray


class DockingServer(Node):

    def __init__(self):
        super().__init__('docking_server')
        p = self.declare_parameter
        p('marker_size', 0.18)
        p('aruco_dictionary', 'DICT_4X4_50')
        p('default_target_distance', 0.35)
        p('camera_offset', 0.31)        # camera ahead of the wheel axle [m]
        p('control_rate', 20.0)
        p('detection_timeout', 0.5)
        p('lost_timeout', 2.0)
        p('search_timeout', 25.0)
        p('dock_timeout', 90.0)
        p('search_angular_speed', 0.35)
        p('undock_distance', 1.0)
        p('undock_speed', 0.15)
        p('camera_hfov', 1.047)        # fallback if no camera_info
        p('laser_x', 0.10)             # lidar ahead of the axle [m]
        p('rear_clearance', 0.45)      # free distance needed behind the footprint [m]
        p('rear_wait_max', 30.0)       # s waiting for a blocked rear before failing
        gp = lambda n: self.get_parameter(n).value  # noqa: E731

        self.detector = MarkerDetector(gp('aruco_dictionary'), gp('marker_size'))
        self.lock = threading.Lock()
        self.K = None
        self.D = None
        self.detections = {}          # id -> (t, distance, lateral, heading)
        self.odom_xy = None

        cb = ReentrantCallbackGroup()
        self.create_subscription(Image, 'camera/image_raw', self.on_image,
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, 'camera/camera_info', self.on_info,
                                 qos_profile_sensor_data, callback_group=cb)
        self.create_subscription(Odometry, 'odometry/filtered', self.on_odom, 10,
                                 callback_group=cb)
        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.status_pub = self.create_publisher(String, 'dock/status', 10)
        self.rear = []                  # person points behind the robot (base frame)
        self.create_subscription(PoseArray, 'people/relative', self.on_people, 10,
                                 callback_group=cb)
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data,
                                 callback_group=cb)
        self.rear_scan_blocked = False
        self.server = ActionServer(self, Dock, 'dock', execute_callback=self.execute,
                                   goal_callback=lambda g: GoalResponse.ACCEPT,
                                   cancel_callback=lambda g: CancelResponse.ACCEPT,
                                   callback_group=cb)
        self.get_logger().info('docking_server ready')

    def now(self):
        """Return the current ROS time in seconds (sim time when use_sim_time is set)."""
        return self.get_clock().now().nanoseconds * 1e-9

    # ---------------------------------------------------------------- inputs
    def on_info(self, msg):
        if msg.k[0] > 0.0:
            with self.lock:
                self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
                self.D = np.array(msg.d, dtype=np.float64) if len(msg.d) else np.zeros(5)

    def on_odom(self, msg):
        with self.lock:
            self.odom_xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)

    def on_people(self, msg):
        with self.lock:
            self.rear = [(p.position.x, p.position.y) for p in msg.poses]

    def on_scan(self, msg):
        """Raw scan check of the corridor behind the robot (any obstacle)."""
        lx = self.get_parameter('laser_x').value
        clear = self.get_parameter('rear_clearance').value
        blocked = False
        a = msg.angle_min
        for r in msg.ranges:
            if msg.range_min < r < min(msg.range_max, 2.0):
                x, y = lx + r * math.cos(a), r * math.sin(a)
                if -0.32 - clear <= x <= -0.32 and abs(y) <= 0.30:
                    blocked = True
                    break
            a += msg.angle_increment
        self.rear_scan_blocked = blocked

    def rear_blocked(self):
        clear = self.get_parameter('rear_clearance').value
        with self.lock:
            people = list(self.rear)
        person = any(-0.32 - clear - 0.4 <= x <= 0.0 and abs(y) <= 0.45 for x, y in people)
        return person or self.rear_scan_blocked

    def publish_status(self, **kw):
        self.status_pub.publish(String(data=json.dumps(kw)))

    def on_image(self, msg):
        try:
            gray = image_to_gray(msg)
        except ValueError as e:
            self.get_logger().warn(str(e), throttle_duration_sec=5.0)
            return
        with self.lock:
            K, D = self.K, self.D
        if K is None:   # build K from the horizontal field of view
            f = (msg.width / 2.0) / math.tan(self.get_parameter('camera_hfov').value / 2.0)
            K = np.array([[f, 0, msg.width / 2.0], [0, f, msg.height / 2.0], [0, 0, 1.0]])
            D = np.zeros(5)
        found = self.detector.detect(gray)
        now = self.now()
        for mid, corners in found.items():
            pose = self.detector.estimate_pose(corners, K, D)
            if pose is not None:
                d, lat, head = marker_relative_pose(*pose)
            if (pose is None or not all(math.isfinite(a) for a in (d, lat, head))
                    or d <= 0 or d > 15.0 or abs(head) > 1.57):
                with self.lock:
                    self.detections.pop(mid, None)
                self.get_logger().warn(f'Rejected invalid marker pose ID={mid}',
                                       throttle_duration_sec=2.0)
                continue
            with self.lock:
                self.detections[mid] = (now, d, lat, head)

    def latest(self, marker_id):
        with self.lock:
            det = self.detections.get(marker_id)
        timeout = self.get_parameter('detection_timeout').value
        if det is None or not 0 <= self.now() - det[0] <= timeout:
            return None
        return det[1:]

    # ---------------------------------------------------------------- action
    def send(self, v, w):
        if not math.isfinite(v) or not math.isfinite(w):
            self.get_logger().error('Rejected nonfinite docking velocity', throttle_duration_sec=1.0)
            v, w = 0.0, 0.0
        t = Twist()
        t.linear.x = float(v)
        t.angular.z = float(w)
        self.cmd_pub.publish(t)

    def execute(self, goal_handle):
        g = goal_handle.request
        try:
            if g.undock:
                ok, msg = self.run_undock(goal_handle)
            else:
                ok, msg = self.run_dock(goal_handle, g)
        finally:
            self.send(0.0, 0.0)
        res = Dock.Result(success=ok, message=msg)
        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
        elif ok:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        self.get_logger().info(f'{"undock" if g.undock else "dock"} finished: {msg}')
        self.publish_status(station=getattr(g, 'station', ''), marker_id=int(g.marker_id),
                            phase='UNDOCK_DONE' if g.undock else 'DOCK_DONE',
                            ok=bool(ok), result=msg)
        return res

    def run_undock(self, gh):
        period = 1.0 / self.get_parameter('control_rate').value
        dist = self.get_parameter('undock_distance').value
        speed = self.get_parameter('undock_speed').value
        with self.lock:
            start = self.odom_xy
        t0 = self.now()
        waited = 0.0
        fb = Dock.Feedback(phase='UNDOCK')
        while rclpy.ok():
            if gh.is_cancel_requested:
                return False, 'canceled'
            with self.lock:
                cur = self.odom_xy
            if start is None:
                start = cur
            moved = math.dist(start, cur) if (start and cur) else speed * (self.now() - t0)
            if moved >= dist:
                self.publish_status(phase='UNDOCKED', moved=round(moved, 2))
                return True, f'undocked ({moved:.2f} m)'
            if self.rear_blocked():
                # wait without consuming the motion timeout; bounded overall
                if waited > self.get_parameter('rear_wait_max').value:
                    return False, 'rear blocked'
                self.send(0.0, 0.0)
                self.get_logger().warn('undock paused: obstacle or person behind',
                                       throttle_duration_sec=2.0)
                self.publish_status(phase='UNDOCK_WAIT_REAR', moved=round(moved, 2))
                waited += period
                t0 += period
                time.sleep(period)
                continue
            if self.now() - t0 > 3.0 * dist / speed + 5.0:
                return False, 'undock timeout'
            self.send(-speed, 0.0)
            fb.distance = float(moved)
            gh.publish_feedback(fb)
            time.sleep(period)
        return False, 'shutdown'

    def run_dock(self, gh, g):
        period = 1.0 / self.get_parameter('control_rate').value
        target = g.target_distance if g.target_distance > 0.0 else \
            self.get_parameter('default_target_distance').value
        ctrl = DockingController(target_distance=target,
                                 cam_offset=self.get_parameter('camera_offset').value)
        lost_timeout = self.get_parameter('lost_timeout').value
        search_timeout = self.get_parameter('search_timeout').value
        dock_timeout = self.get_parameter('dock_timeout').value
        w_search = self.get_parameter('search_angular_speed').value
        t0 = self.now()
        last_seen = None
        fb = Dock.Feedback()
        self.get_logger().info(f'docking at {g.station} (marker {g.marker_id}), '
                               f'target {target:.2f} m')
        while rclpy.ok():
            now = self.now()
            if gh.is_cancel_requested:
                return False, 'canceled'
            if now - t0 > dock_timeout:
                return False, 'dock timeout'
            det = self.latest(g.marker_id)
            if det is not None:
                last_seen = now
                d, lat, head = det
                v, w, done = ctrl.compute(d, lat, head)
                if not math.isfinite(v) or not math.isfinite(w):
                    self.send(0.0, 0.0)
                    return False, 'nonfinite visual servo output'
                self.get_logger().info(
                    f'visual ID={g.marker_id} d={d:.3f} lat={lat:.3f} head={head:.3f} v={v:.3f} w={w:.3f}',
                    throttle_duration_sec=1.0)
                self.publish_status(station=g.station, marker_id=int(g.marker_id),
                                    phase=ctrl.phase, d=round(d, 3), lat=round(lat, 3),
                                    head=round(head, 3), target=round(target, 3))
                fb.phase, fb.distance = ctrl.phase, float(d)
                fb.lateral_error, fb.heading_error = float(lat), float(head)
                gh.publish_feedback(fb)
                if done:
                    if not aligned(d, target, lat, head):
                        return False, f'alignment rejected {d:.3f} {lat:.3f} {head:.3f}'
                    return True, f'docked: d={d:.3f} lat={lat:.3f} head={head:.3f}'
                self.send(v, w)
            elif last_seen is None or now - last_seen > lost_timeout:
                # search: rotate in place until the marker appears
                if now - t0 > search_timeout and last_seen is None:
                    return False, f'marker {g.marker_id} not found'
                fb.phase = 'SEARCH'
                gh.publish_feedback(fb)
                ctrl.reset()
                self.send(0.0, w_search)
            else:
                self.send(0.0, 0.0)     # short dropout: wait
            time.sleep(period)
        return False, 'shutdown'


def main(args=None):
    rclpy.init(args=args)
    node = DockingServer()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:                   # noqa: BLE001 - context torn down by launch
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
