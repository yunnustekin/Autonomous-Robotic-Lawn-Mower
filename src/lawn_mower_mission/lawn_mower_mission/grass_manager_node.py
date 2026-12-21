"""grass_manager: simulates grass growth and mowing.

* Grows grass with random hotspots (GrassField model).
* Cuts grass under the blade while the blade spins (pose from TF).
* Publishes overgrown patches for the mission planner, a height grid and
  RViz markers, and the cut grass volume (fills the bin).
* Optionally moves "grass tile" models in Gazebo so that grass growth and
  mowing are visible in the simulator (via /world/<name>/set_pose).
"""
import json
import math
import os
import time

import numpy as np

from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import OccupancyGrid
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Float64, String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .grass_model import GrassField
from .trial import TARGET_PATCHES
from .visual_sync import TileSync
from .ros_utils import lookup_pose2d, MAP_QOS, occupancy_to_array

try:  # Gazebo visual sync is optional
    from ros_gz_interfaces.msg import Entity
    from ros_gz_interfaces.srv import SetEntityPose
except ImportError:  # pragma: no cover
    SetEntityPose = None


class GrassManager(Node):

    def __init__(self):
        super().__init__('grass_manager')
        p = self.declare_parameter
        p('lawn_x_min', -15.0)
        p('lawn_x_max', 15.0)
        p('lawn_y_min', -10.0)
        p('lawn_y_max', 10.0)
        p('cell_size', 0.5)
        p('patch_size', 2.0)
        p('max_height', 0.15)
        p('cut_height', 0.03)
        p('base_growth', 0.0004)
        p('hotspot_rate', 0.02)
        p('hotspot_growth', 0.004)
        p('hotspot_sigma', 2.0)
        p('seed', 7)
        p('overgrown_threshold', 0.08)
        p('initial_overgrown_patches', 5)
        p('boundary_patches', 1)      # V6 operational boundary margin (patch rings)
        p('obstacle_clearance', 0.35)
        p('keep_out', [0.0])            # flat list x, y, r, x, y, r ...
        p('blade_radius', 0.25)
        p('blade_offset_x', 0.0)        # blade centre ahead of base_footprint
        p('blade_on_threshold', 10.0)   # rad/s
        p('update_rate', 5.0)
        p('publish_period', 1.0)
        p('global_frame', 'map')
        p('base_frame', 'base_footprint')
        p('gazebo_visuals', True)
        p('world_name', 'lawn')
        p('tile_thickness', 0.15)
        p('visual_period', 2.0)
        p('visual_max_inflight', 4)
        p('visual_timeout', 3.0)
        p('visual_dispatch_rate', 10.0)
        gp = lambda n: self.get_parameter(n).value  # noqa: E731

        self.field = GrassField(
            gp('lawn_x_min'), gp('lawn_x_max'), gp('lawn_y_min'), gp('lawn_y_max'),
            cell_size=gp('cell_size'), patch_size=gp('patch_size'),
            max_height=gp('max_height'), cut_height=gp('cut_height'),
            base_growth=gp('base_growth'), hotspot_rate=gp('hotspot_rate'),
            hotspot_growth=gp('hotspot_growth'), hotspot_sigma=gp('hotspot_sigma'),
            seed=gp('seed'), initial_height=(.03, .065))
        ko = list(gp('keep_out'))
        self.keep_out = [tuple(ko[i:i + 3]) for i in range(0, len(ko) - 2, 3)]
        self.threshold = gp('overgrown_threshold')
        self.blade_radius = gp('blade_radius')
        self.blade_offset = gp('blade_offset_x')
        self.blade_thr = gp('blade_on_threshold')
        self.gframe = gp('global_frame')
        self.bframe = gp('base_frame')
        self.tile_t = gp('tile_thickness')
        self.map_ready = False
        self.blade_speed = 0.0
        self.last_t = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(OccupancyGrid, 'map', self.on_map, MAP_QOS)
        self.create_subscription(Float64, 'blade_cmd', self.on_blade, 10)
        self.pub_overgrown = self.create_publisher(PoseArray, 'grass/overgrown', 10)
        self.pub_grid = self.create_publisher(OccupancyGrid, 'grass/height_grid', 1)
        self.pub_markers = self.create_publisher(MarkerArray, 'grass/markers', 1)
        self.pub_volume = self.create_publisher(Float64, 'grass/mowed_volume', 10)
        self.pub_cov = self.create_publisher(Float32, 'grass/mowed_fraction', 10)

        self.create_timer(1.0 / gp('update_rate'), self.on_update)
        self.create_timer(gp('publish_period'), self.on_publish)

        self.gz_client = None
        self.tiles = TileSync(max_inflight=int(gp('visual_max_inflight')),
                              timeout=gp('visual_timeout'))
        self.tile_center = {}
        self.futures = {}
        self.pub_vis = self.create_publisher(String, 'grass/visual_status', 1)
        self.pub_cuts = self.create_publisher(OccupancyGrid, 'grass/recent_cuts', 1)
        self.cut_at = np.full(self.field.height.shape, -np.inf)
        self.last_summary = -100.0
        if gp('gazebo_visuals') and SetEntityPose is not None:
            srv = f"/world/{gp('world_name')}/set_pose"
            self.gz_client = self.create_client(SetEntityPose, srv)
            self.create_timer(gp('visual_period'), self.on_visuals)
            self.create_timer(1.0 / gp('visual_dispatch_rate'), self.on_dispatch)
            self.get_logger().info(f'Gazebo grass visuals via {srv}')
        self.get_logger().info('grass_manager started, waiting for /map ...')

    # ---------------------------------------------------------------- inputs
    def on_map(self, msg):
        if self.map_ready:
            return
        occ, res, ox, oy = occupancy_to_array(msg)
        self.field.mask_from_occupancy(occ, res, ox, oy,
                                       clearance=self.get_parameter('obstacle_clearance').value,
                                       keep_out=self.keep_out,
                                       boundary_patches=self.get_parameter('boundary_patches').value)
        seeded = self.field.seed_overgrown(self.get_parameter('initial_overgrown_patches').value)
        mode = os.environ.get('MOWER_TRIAL', 'normal')
        for pi, pj in TARGET_PATCHES.get(mode, []):
            sl = self.field.patch_slice(pi, pj)
            self.field.height[sl] = np.where(self.field.mowable[sl], 0.14, 0.0)
            self.get_logger().warn(f'TEST TARGET {mode}: long grass placed at patch ({pi}, {pj})')
        if mode == 'endofwork':     # V6.1 TEST ONLY: start without long grass
            self.field.height = np.minimum(self.field.height, 0.05)
            self.get_logger().warn('TEST endofwork: all grass set below 5 cm at start')
        self.map_ready = True
        self.get_logger().info(f'initially overgrown patches: {seeded}')
        self.get_logger().info(
            f'map received, {int(self.field.mowable.sum())} mowable cells, '
            f'{int(self.field.patch_valid().sum())} patches')

    def on_blade(self, msg):
        self.blade_speed = msg.data

    # ----------------------------------------------------------------- loops
    def on_update(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.last_t is None:
            self.last_t = now
            return
        dt = now - self.last_t
        self.last_t = now
        if dt <= 0.0 or dt > 5.0:       # sim reset / pause
            return
        self.field.grow(dt)
        if abs(self.blade_speed) >= self.blade_thr:
            pose = lookup_pose2d(self.tf_buffer, self.gframe, self.bframe)
            if pose is not None:
                bx = pose[0] + self.blade_offset * math.cos(pose[2])
                by = pose[1] + self.blade_offset * math.sin(pose[2])
                before = self.field.height.copy()
                vol = self.field.mow(bx, by, self.blade_radius)
                if vol > 0.0:
                    self.cut_at[before > self.field.height + .0005] = now
                    self.pub_volume.publish(Float64(data=vol))

    def on_publish(self):
        if not self.map_ready:
            return
        stamp = self.get_clock().now().to_msg()
        # overgrown targets, most overgrown first; z carries the height
        pa = PoseArray()
        pa.header.frame_id = self.gframe
        pa.header.stamp = stamp
        for (_, _, x, y, h) in self.field.overgrown_patches(self.threshold):
            ps = Pose()
            ps.position.x, ps.position.y, ps.position.z = x, y, h
            ps.orientation.w = 1.0
            pa.poses.append(ps)
        self.pub_overgrown.publish(pa)
        self.pub_cov.publish(Float32(data=self.field.mowed_fraction(self.threshold)))

        # cell height grid (0..100, -1 = no grass) for RViz Map display
        g = OccupancyGrid()
        g.header = pa.header
        g.info.resolution = self.field.cell
        g.info.width = self.field.nx
        g.info.height = self.field.ny
        g.info.origin.position.x = self.field.x_min
        g.info.origin.position.y = self.field.y_min
        g.info.origin.orientation.w = 1.0
        vals = (self.field.height / self.field.max_height * 100.0).clip(0, 100).astype(int)
        vals[~self.field.mowable] = -1
        g.data = vals.flatten().tolist()
        self.pub_grid.publish(g)
        now = self.get_clock().now().nanoseconds * 1e-9
        recent = OccupancyGrid()
        recent.header, recent.info = g.header, g.info
        recent.data = ((now - self.cut_at < 18.0).astype(int)*100).ravel().tolist()
        self.pub_cuts.publish(recent)
        if now - self.last_summary >= 30.0:
            self.last_summary = now
            self.get_logger().info(f'GRASS sim={now:.1f} targets={len(pa.poses)} '
                                   f'short={self.field.mowed_fraction(self.threshold):.3f} '
                                   f'unique_cut_m2={np.isfinite(self.cut_at).sum()*self.field.cell**2:.2f} '
                                   f'visual_ack={len(self.tiles.shown)}')
            v = self.tiles.summary()
            self.get_logger().info('VISUAL ' + ' '.join(f'{k}={x}' for k, x in v.items()))

        # patch markers (colour: green=short -> yellow/brown=overgrown)
        ma = MarkerArray()
        heights = self.field.patch_heights()
        valid = self.field.patch_valid()
        k = 0
        for pj in range(self.field.py):
            for pi in range(self.field.px):
                if not valid[pj, pi]:
                    continue
                h = float(heights[pj, pi])
                x, y = self.field.patch_center(pi, pj)
                m = Marker()
                m.header = pa.header
                m.ns = 'grass'
                m.id = k
                k += 1
                m.type = Marker.CUBE
                m.pose.position.x, m.pose.position.y = x, y
                m.pose.position.z = h / 2.0
                m.pose.orientation.w = 1.0
                m.scale.x = m.scale.y = self.field.patch * 0.95
                m.scale.z = max(h, 0.005)
                over = min(1.0, h / self.threshold)
                m.color.r = 0.2 + 0.6 * over if h >= self.threshold else 0.1
                m.color.g = 0.8 - 0.3 * over if h >= self.threshold else 0.3 + 0.5 * over
                m.color.b = 0.1
                m.color.a = 0.6
                ma.markers.append(m)
        self.pub_markers.publish(ma)

    def on_visuals(self):
        """Update wanted tile heights: raised = patch mean >= threshold, else hidden."""
        if not self.map_ready:
            return
        heights = self.field.patch_heights()
        valid = self.field.patch_valid()
        now = time.monotonic()
        for pj in range(self.field.py):
            for pi in range(self.field.px):
                if not valid[pj, pi]:
                    continue
                h = float(heights[pj, pi])
                raised = h >= self.threshold
                self.tiles.set_desired((pi, pj), h if raised else -.010, now, raised)
                if (pi, pj) not in self.tile_center:
                    self.tile_center[(pi, pj)] = self.field.patch_center(pi, pj)

    def on_dispatch(self):
        """Send at most the free in-flight slots per tick (bounded, continuous)."""
        if not self.map_ready or not self.tiles.desired:
            return
        if not self.gz_client.service_is_ready():
            self.get_logger().warn('Grass visual service not ready', throttle_duration_sec=10.)
            return
        now = time.monotonic()
        pose = lookup_pose2d(self.tf_buffer, self.gframe, self.bframe)
        self.tiles.expire(now)
        for key in list(self.futures):
            if key not in self.tiles.inflight:
                f = self.futures.pop(key)
                if not f.done():
                    self.gz_client.remove_pending_request(f)
        for key, z, rid in self.tiles.select(now, pose[:2] if pose else None,
                                             self.tile_center):
            x, y = self.tile_center[key]
            req = SetEntityPose.Request()
            req.entity.name = f'grass_tile_{key[0]}_{key[1]}'
            req.entity.type = Entity.MODEL
            req.pose.position.x, req.pose.position.y = x, y
            req.pose.position.z = z - self.tile_t / 2.0
            req.pose.orientation.w = 1.0
            fut = self.gz_client.call_async(req)

            def ack(f, k=key, r=rid):
                ok = False
                try:
                    ok = bool(f.result().success)
                except Exception as e:  # noqa: BLE001
                    self.get_logger().warn(f'Grass pose error {k}: {e}', throttle_duration_sec=5.)
                if not self.tiles.complete(k, r, ok, time.monotonic()) and not ok:
                    self.get_logger().warn(f'Grass pose failed: {k}', throttle_duration_sec=5.)
            fut.add_done_callback(ack)
            self.futures[key] = fut
        st = self.tiles.summary()
        self.pub_vis.publish(String(data=json.dumps(st)))



def main(args=None):
    rclpy.init(args=args)
    node = GrassManager()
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
