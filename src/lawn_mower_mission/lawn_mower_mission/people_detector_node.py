"""people_detector: finds people (walkers and seated people) in the 2D LiDAR scan.

Points that coincide with the static map are removed; the rest is clustered
and person-sized clusters are reported. Nav2's costmaps already make the robot
avoid every obstacle; this node adds the *semantic* information "there is a
person near the robot" that the mission uses for blade safety.
"""
import json
import math

import numpy as np

from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import OccupancyGrid
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Float32, String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from . import perception
from . import people_tracker as ptk
from .ros_utils import lookup_pose2d, MAP_QOS, occupancy_to_array


class PeopleDetector(Node):

    def __init__(self):
        super().__init__('people_detector')
        self.declare_parameter('global_frame', 'map')
        self.declare_parameter('map_tolerance', 0.3)
        self.declare_parameter('cluster_jump', 0.3)
        self.declare_parameter('min_points', 3)
        self.declare_parameter('min_width', 0.1)
        self.declare_parameter('max_width', 1.0)
        self.declare_parameter('max_range', 8.0)
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('laser_x', 0.10)          # lidar ahead of the axle [m]
        self.declare_parameter('footprint_half_length', 0.32)
        self.declare_parameter('footprint_half_width', 0.26)
        self.base_frame = self.get_parameter('base_frame').value
        self.laser_x = self.get_parameter('laser_x').value
        self.half_length = self.get_parameter('footprint_half_length').value
        self.half_width = self.get_parameter('footprint_half_width').value
        self.gframe = self.get_parameter('global_frame').value
        self.filter = None
        # V5: tracking, prediction and virtual obstacles for Nav2
        self.declare_parameter('person_radius_static', 1.1)   # covers feet ~0.8 m + 0.3 m
        self.declare_parameter('person_radius_moving', 0.8)
        self.declare_parameter('prediction_horizon', 3.0)   # V5 run 2: 1.5 s too short to cross a corridor
        self.declare_parameter('coast_close', 3.0)
        self.declare_parameter('clearing_radius', 8.0)
        self.tracker = ptk.Tracker(coast_close=self.get_parameter('coast_close').value)
        self.ring = [(x, y, 0.2) for x, y in ptk.clearing_ring(
            self.get_parameter('clearing_radius').value)]
        self.pub_obs = self.create_publisher(PointCloud2, 'people/obstacles', 2)
        self.pub_ring = self.create_publisher(PointCloud2, 'people/clearing', 2)
        self.pub_tracks = self.create_publisher(String, 'people/tracks', 5)
        self.pub_evidence = self.create_publisher(Float32, 'people/blade_evidence', 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(OccupancyGrid, 'map', self.on_map, MAP_QOS)
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.pub_det = self.create_publisher(PoseArray, 'people/detections', 10)
        self.pub_mk = self.create_publisher(MarkerArray, 'people/markers', 10)
        self.relative = self.create_publisher(PoseArray, 'people/relative', 5)
        self.pub_near = self.create_publisher(Float32, 'people/nearest_distance', 10)
        self.pub_clear = self.create_publisher(Float32, 'people/footprint_clearance', 10)

    def on_map(self, msg):
        occ, res, ox, oy = occupancy_to_array(msg)
        self.filter = perception.StaticMapFilter(
            occ, res, ox, oy, self.get_parameter('map_tolerance').value)
        self.get_logger().info('static map filter ready')

    def on_scan(self, scan):
        if self.filter is None:
            return
        pose = lookup_pose2d(self.tf_buffer, self.gframe, scan.header.frame_id)
        if pose is None:
            return
        rmax = min(scan.range_max, self.get_parameter('max_range').value)
        pts, idx = perception.scan_to_points(scan.ranges, scan.angle_min, scan.angle_increment,
                                             scan.range_min, rmax, pose)
        keep = ~self.filter.is_static(pts)
        pts, idx = pts[keep], idx[keep]
        nonstatic = pts.copy()          # V5 blade evidence: every non-map return
        # V4 self-filter: returns strictly inside the robot footprint (own body,
        # range_min 0.12 m) can never be a person outside the robot
        if len(pts):
            local_all = perception.to_robot_frame(pts, (
                pose[0] - self.laser_x * math.cos(pose[2]),
                pose[1] - self.laser_x * math.sin(pose[2]), pose[2]))
            inside = ((np.abs(local_all[:, 0]) < self.half_length - 0.03)
                      & (np.abs(local_all[:, 1]) < self.half_width - 0.03))
            if inside.any():
                self.get_logger().warn(f'SELF_FILTER dropped {int(inside.sum())} scan points '
                                       'inside the footprint', throttle_duration_sec=5.0)
            pts, idx = pts[~inside], idx[~inside]
        clusters = perception.cluster_points(pts, idx, self.get_parameter('cluster_jump').value)
        people = perception.person_clusters(
            clusters, self.get_parameter('min_points').value,
            self.get_parameter('min_width').value, self.get_parameter('max_width').value)
        base = lookup_pose2d(self.tf_buffer, self.gframe, self.base_frame)
        if base is None:                # fall back: laser pose shifted to the axle
            base = (pose[0] - self.laser_x * math.cos(pose[2]),
                    pose[1] - self.laser_x * math.sin(pose[2]), pose[2])

        pa = PoseArray()
        pa.header.frame_id = self.gframe
        pa.header.stamp = scan.header.stamp
        ma = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        rel = PoseArray()               # closest point of each person, base frame
        rel.header.stamp = scan.header.stamp
        rel.header.frame_id = self.base_frame
        nearest = math.inf              # blade centre (axle) -> closest person point
        clearance = math.inf            # footprint rectangle -> closest person point
        t = scan.header.stamp.sec + scan.header.stamp.nanosec * 1e-9
        tracks = self.tracker.update([(x, y) for x, y, _, _ in people], t, base[:2])
        for k, (x, y, w, cpts) in enumerate(people):
            p = Pose()
            p.position.x, p.position.y = x, y
            p.orientation.w = 1.0
            pa.poses.append(p)
            local = perception.to_robot_frame(cpts, base)
            d = np.hypot(local[:, 0], local[:, 1])
            j = int(d.argmin())
            nearest = min(nearest, float(d[j]))
            clearance = min(clearance, perception.footprint_clearance(
                local, self.half_length, self.half_width))
            q = Pose()
            q.position.x, q.position.y = float(local[j, 0]), float(local[j, 1])
            q.orientation.w = 1.0
            rel.poses.append(q)
            m = Marker()
            m.header = pa.header
            m.ns = 'people'
            m.id = k
            m.type = Marker.CYLINDER
            m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, 0.9
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = max(0.4, w)
            m.scale.z = 1.8
            m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.3, 0.0, 0.6
            ma.markers.append(m)
        # V5: coasting tracks (person vanished, e.g. very close / inside the
        # outline) stay in the proximity feed at their extrapolated position
        evidence = math.inf
        if len(nonstatic):
            ln = perception.to_robot_frame(nonstatic, base)
            evidence = float(np.hypot(ln[:, 0], ln[:, 1]).min())
        info = []
        for tr in tracks:
            px, py = self.tracker.position(tr, t)
            bx, by = ptk.to_base(px, py, base)
            c, s_ = math.cos(base[2]), math.sin(base[2])
            vx, vy = c * tr.vx + s_ * tr.vy, -s_ * tr.vx + c * tr.vy
            dist = math.hypot(bx, by)
            evidence = min(evidence, dist - ptk.BODY_R)
            coast = round(t - tr.t_seen, 2)
            info.append(dict(id=tr.id, x=round(bx, 3), y=round(by, 3), vx=round(vx, 3),
                             vy=round(vy, 3), moving=ptk.moving(tr), coast=coast))
            if coast > 0:
                f = max(dist - ptk.BODY_R, 0.0) / dist if dist > 1e-6 else 0.0
                q = Pose()
                q.position.x, q.position.y = bx * f, by * f
                q.orientation.w = 1.0
                rel.poses.append(q)
                nearest = min(nearest, dist - ptk.BODY_R)
                clearance = min(clearance, ptk.rect_clearance(bx, by) - ptk.BODY_R)
        self.pub_tracks.publish(String(data=json.dumps(dict(t=round(t, 3), tracks=info))))
        self.pub_evidence.publish(Float32(data=float(evidence)))
        obs = ptk.obstacle_points(
            self.tracker, tracks, t, base,
            self.get_parameter('person_radius_static').value,
            self.get_parameter('person_radius_moving').value,
            self.get_parameter('prediction_horizon').value)
        hdr = rel.header
        self.pub_obs.publish(point_cloud2.create_cloud_xyz32(hdr, [(x, y, 0.2) for x, y in obs]))
        self.pub_ring.publish(point_cloud2.create_cloud_xyz32(hdr, self.ring))
        self.relative.publish(rel)
        self.pub_det.publish(pa)
        self.pub_mk.publish(ma)
        self.pub_near.publish(Float32(data=float(nearest)))
        self.pub_clear.publish(Float32(data=float(clearance)))


def main(args=None):
    rclpy.init(args=args)
    node = PeopleDetector()
    try:
        rclpy.spin(node)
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
