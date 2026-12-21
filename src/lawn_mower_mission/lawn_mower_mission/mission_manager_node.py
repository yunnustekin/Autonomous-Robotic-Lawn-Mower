"""mission_manager: the mower's task-level state machine.

  WAIT_SYSTEM ─► PLAN ─► GOTO_PATCH ─► MOW_PATCH ─┐ (next patch of the route)
                  ▲  ▲                            │
                  │  └──── route finished ◄───────┘
                  │
                  │      battery low / bin full (checked continuously)
                  │                 │
                  │                 ▼
  UNDOCK ◄─ SERVICE (charge/unload) ◄─ DOCK ◄─ GOTO_STATION
     │
     └──► PLAN

* PLAN       take the overgrown patches published by grass_manager, select
             the most overgrown ones and order them (nearest neighbour + 2-opt),
             truncated so that the battery still suffices to return.
* GOTO_PATCH Nav2 NavigateToPose to the first stripe of the patch, blade off.
* MOW_PATCH  Nav2 NavigateToPose along the boustrophedon stripe points, blade on.
* GOTO_STATION / DOCK / SERVICE / UNDOCK: drive to the pre-dock pose with
             Nav2, visual docking with the camera, charge or empty the bin,
             reverse out, re-plan.
Safety: the blade is switched off whenever a person is closer than
`blade_safety_distance` (people_detector). Nav2 avoids all obstacles.
"""
import json
import math

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseArray
from lawn_mower_interfaces.action import Dock
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Path
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import BatteryState
from std_msgs.msg import Float32, Float64, String
from std_srvs.srv import SetBool
from tf2_ros import Buffer, TransformListener

from .trial import blade_allowed
from .end_of_work import after_service, end_of_work_service, grass_present, IdleTimer
from .energy_model import BatteryModel, service_decision
from .station_recovery import marker_in_view, predock_candidates
from .geometry import distance, path_length
from .grass_model import GrassField
from .ros_utils import lookup_pose2d, make_pose_stamped, MAP_QOS, occupancy_to_array
from .route_planner import plan_route


class MissionManager(Node):

    def __init__(self):
        super().__init__('mission_manager')
        p = self.declare_parameter
        # lawn geometry (must match grass_manager)
        p('lawn_x_min', -15.0)
        p('lawn_x_max', 15.0)
        p('lawn_y_min', -10.0)
        p('lawn_y_max', 10.0)
        p('patch_size', 2.0)
        p('swath', 0.5)
        p('waypoint_clearance', 0.45)
        # stations: [x, y, yaw] of the pre-dock pose, marker id
        p('charger_predock', [-13.3, 4.0, math.pi])
        p('charger_marker_id', 0)
        p('unloader_predock', [6.0, -8.4, -math.pi / 2.0])
        p('unloader_marker_id', 1)
        p('dock_target_distance', 0.35)
        # policy
        p('max_targets_per_route', 6)
        p('soc_reserve', 0.12)
        p('return_margin', 1.5)        # path length / straight line factor
        p('charge_full', 0.98)
        p('bin_threshold', 0.95)
        p('bin_empty_level', 0.02)
        p('cruise_speed', 0.4)
        p('blade_speed', 60.0)          # rad/s
        p('blade_safety_distance', 1.5)
        p('blacklist_time', 120.0)
        p('replan_period', 5.0)
        p('max_dock_retries', 2)
        p('max_predock_failures', 5)     # V4: bounded pre-dock retries
        p('predock_wait', 8.0)           # s before retrying the pre-dock pose
        p('max_undock_retries', 2)
        p('undock_wait', 5.0)
        p('person_block_window', 20.0)   # s: nav failure counts as person-blocked
        p('person_wait', 8.0)            # s to wait before resending the goal
        p('max_person_retries', 3)
        p('blade_person_hold', 3.0)      # s blade stays off after a close person
        p('global_frame', 'map')
        p('base_frame', 'base_footprint')
        # battery model params (for energy estimates; must match robot_state)
        p('idle_rate', 0.0005)
        p('motion_rate', 0.002)
        p('blade_rate', 0.0015)
        gp = lambda n: self.get_parameter(n).value  # noqa: E731

        self.geom = GrassField(gp('lawn_x_min'), gp('lawn_x_max'), gp('lawn_y_min'),
                               gp('lawn_y_max'), patch_size=gp('patch_size'),
                               cell_size=gp('patch_size') / 4.0, seed=0)
        model = BatteryModel(idle_rate=gp('idle_rate'), motion_rate=gp('motion_rate'),
                             blade_rate=gp('blade_rate'))
        self.epm = model.energy_per_meter(gp('cruise_speed'), blade_on=True)
        self.stations = {
            'charger': (tuple(gp('charger_predock')), gp('charger_marker_id')),
            'unloader': (tuple(gp('unloader_predock')), gp('unloader_marker_id')),
        }
        self.gframe = gp('global_frame')
        self.bframe = gp('base_frame')

        # inputs
        self.soc = None
        self.bin_level = 0.0
        self.targets = []               # [(x, y, h)]
        self.targets_n = None           # V6.1: raw count in the last grass message
        self.targets_time = None        # V6.1: receive time of that message
        self.idle = IdleTimer()         # V6.1: end-of-work idle timer
        self.end_of_work = False        # V6.1: end-of-work service sequence active
        self.next_service = None        # V6.1: next end-of-work station after undocking
        self.blade_running = False
        self.nearest_person = math.inf
        self.people_time = -math.inf
        self.map = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(BatteryState, 'battery_state', self.on_battery, 10)
        self.create_subscription(Float32, 'bin_level', self.on_bin, 10)
        self.create_subscription(PoseArray, 'grass/overgrown', self.on_targets, 10)
        self.create_subscription(Float32, 'people/nearest_distance', self.on_people, 10)
        # V5: positive clear evidence for blade restart: nearest non-map LiDAR
        # return or tracked (incl. coasting / vanished) person body
        self.evidence, self.evidence_time = -math.inf, -math.inf
        self.create_subscription(Float32, 'people/blade_evidence', self.on_evidence, 10)
        self.create_subscription(OccupancyGrid, 'map', self.on_map, MAP_QOS)
        self.create_subscription(String, 'drive_guard/status', self.on_guard, 10)

        # outputs
        self.blade_pub = self.create_publisher(Float64, 'blade_cmd', 10)
        self.state_pub = self.create_publisher(String, 'mission/state', 10)
        self.route_pub = self.create_publisher(Path, 'mission/route', 10)
        self.event_pub = self.create_publisher(String, 'mission/event', 10)
        self.target_pub = self.create_publisher(String, 'mission/target', 10)
        self.blade_status_pub = self.create_publisher(String, 'blade/status', 10)
        self.nav_to = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.dock_client = ActionClient(self, Dock, 'dock')
        self.charger_srv = self.create_client(SetBool, 'charger/connect')
        self.unloader_srv = self.create_client(SetBool, 'unloader/connect')

        # state
        self.state = 'WAIT_SYSTEM'
        self.state_since = self.now()
        self.route = []                 # list of (pi, pj)
        self.current_patch = None
        self.blacklist = {}             # (pi, pj) -> expiry time
        self.service_kind = None        # 'charge' | 'unload'
        self.dock_retries = 0
        self.goal_handle = None
        self.goal_token = 0
        self.action_result = None       # (status, result) when finished
        self.pending = False
        self.blade_wanted = False
        self.last_plan_try = 0.0
        self.stripe_index = 0
        self.stripe_failures = 0
        self.last_person_block = -math.inf
        self.deferred = None            # (time, callable): scheduled goal resend
        self.predock_attempt = 0
        self.predock_failures = 0
        self.undock_retries = 0
        self.person_retries = 0
        self.blade_reason = ''
        self.last_close_person = -math.inf

        self.create_timer(0.2, self.tick)
        self.get_logger().info('mission_manager started')

    # ---------------------------------------------------------------- inputs
    def on_battery(self, msg):
        self.soc = msg.percentage

    def on_bin(self, msg):
        self.bin_level = msg.data

    def on_targets(self, msg):
        self.targets = [(p.position.x, p.position.y, p.position.z) for p in msg.poses]
        self.targets_n, self.targets_time = len(msg.poses), self.now()

    def on_people(self, msg):
        self.nearest_person = msg.data
        self.people_time = self.now()
        if self.blade_running and not (msg.data > self.get_parameter('blade_safety_distance').value):
            self.update_blade()

    def on_evidence(self, msg):
        self.evidence, self.evidence_time = msg.data, self.now()
        if self.blade_running and not (msg.data > self.get_parameter('blade_safety_distance').value):
            self.update_blade()

    def on_guard(self, msg):
        if msg.data in ('STOP_PERSON', 'SLOW_PERSON', 'WAIT_CANDIDATES', 'YIELD_PREDICT',
                        'STOP_PREDICT', 'ESCAPE'):
            self.last_person_block = self.now()

    def on_map(self, msg):
        self.map = occupancy_to_array(msg)

    # --------------------------------------------------------------- helpers
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def set_state(self, s, why=''):
        if s != self.state:
            self.get_logger().info(f'[{self.state}] -> [{s}] {why}')
        self.state = s
        self.state_since = self.now()

    def is_free(self, x, y):
        """Check that (x, y) is at least waypoint_clearance away from map obstacles."""
        if self.map is None:
            return True
        occ, res, ox, oy = self.map
        r = int(math.ceil(self.get_parameter('waypoint_clearance').value / res))
        gx, gy = int((x - ox) / res), int((y - oy) / res)
        h, w = occ.shape
        if not (0 <= gx < w and 0 <= gy < h):
            return False
        win = occ[max(0, gy - r):gy + r + 1, max(0, gx - r):gx + r + 1]
        return not ((win >= 50) | (win < 0)).any()

    def patch_index(self, x, y):
        pi = int((x - self.geom.x_min) / self.geom.patch)
        pj = int((y - self.geom.y_min) / self.geom.patch)
        return pi, pj

    def robot_pose(self):
        return lookup_pose2d(self.tf_buffer, self.gframe, self.bframe)

    def soc_to_return(self, pose):
        pre = self.stations['charger'][0]
        d = distance(pose, pre) * self.get_parameter('return_margin').value
        return d * self.epm

    def soc_via_unloader(self, pose):
        """SOC for here -> unloader -> charger (V4 energy budget)."""
        unl = self.stations['unloader'][0]
        chg = self.stations['charger'][0]
        d = (distance(pose, unl) + distance(unl, chg)) * self.get_parameter('return_margin').value
        return d * self.epm

    def event(self, text, level='info'):
        """Failure / recovery message for log and dashboard."""
        # V6.1 fix: rclpy fixes the severity per call site, so each level
        # needs its own logging call (dynamic dispatch raised ValueError).
        if level in ('warn', 'warning'):
            self.get_logger().warning(f'EVENT {text}')
        elif level == 'error':
            self.get_logger().error(f'EVENT {text}')
        else:
            self.get_logger().info(f'EVENT {text}')
        self.event_pub.publish(String(data=f'{self.now():.1f} {self.state}: {text}'))

    def defer(self, delay, fn):
        self.deferred = (self.now() + delay, fn)

    def person_blocked(self, now):
        return now - self.last_person_block <= self.get_parameter('person_block_window').value

    def update_blade(self):
        limit = self.get_parameter('blade_safety_distance').value
        hold = self.get_parameter('blade_person_hold').value
        dist = min(self.nearest_person, self.evidence)
        if dist <= limit + 0.20:
            self.last_close_person = self.now()
        since_close = self.now() - self.last_close_person
        age = max(self.now() - self.people_time, self.now() - self.evidence_time)
        on = blade_allowed(self.blade_wanted, dist, limit, age, self.state == 'MOW_PATCH',
                           self.blade_running, since_close, hold)
        self.blade_running = on
        if on:
            reason = (f'ON: nearest person point {self.nearest_person:.2f} m, '
                      f'clear evidence {self.evidence:.2f} m')
        elif not self.blade_wanted or self.state != 'MOW_PATCH':
            reason = 'OFF: not mowing'
        elif not 0 <= age <= 0.75:
            reason = f'PAUSED: people data stale ({age:.1f} s)'
        elif since_close < hold and dist > limit + 0.20:
            reason = f'PAUSED: person seen close {since_close:.1f} s ago (hold {hold:.0f} s)'
        elif self.evidence < self.nearest_person:
            reason = (f'PAUSED: unconfirmed LiDAR return / tracked person {self.evidence:.2f} m '
                      f'(restart > {limit + 0.20:.2f})')
        else:
            reason = (f'PAUSED: person point {self.nearest_person:.2f} m '
                      f'(stop < {limit:.2f}, restart > {limit + 0.20:.2f})')
        self.blade_status_pub.publish(String(data=reason))
        if self.blade_wanted and not on and reason != self.blade_reason:
            self.get_logger().warn(f'blade paused: {reason}', throttle_duration_sec=3.0)
        self.blade_reason = reason
        speed = self.get_parameter('blade_speed').value if on else 0.0
        self.blade_pub.publish(Float64(data=float(speed)))

    def cancel_goal(self):
        self.deferred = None
        self.goal_token += 1            # invalidates callbacks of the old goal
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
        self.goal_handle = None
        self.pending = False
        self.action_result = None

    def send_goal(self, client, goal):
        """Send an action goal; the result is stored in self.action_result."""
        self.goal_token += 1
        token = self.goal_token
        self.action_result = None
        self.pending = True
        fut = client.send_goal_async(goal)

        def on_accept(f):
            gh = f.result()
            if token != self.goal_token:        # goal was superseded/canceled
                if gh.accepted:
                    gh.cancel_goal_async()
                return
            if not gh.accepted:
                self.pending = False
                self.action_result = (GoalStatus.STATUS_ABORTED, None)
                return
            self.goal_handle = gh
            gh.get_result_async().add_done_callback(on_result)

        def on_result(f):
            if token != self.goal_token:
                return
            r = f.result()
            self.pending = False
            self.goal_handle = None
            self.action_result = (r.status, r.result)

        fut.add_done_callback(on_accept)

    def take_result(self):
        """Return (succeeded: bool, result) once the running action finished."""
        if self.pending or self.action_result is None:
            return None
        status, result = self.action_result
        self.action_result = None
        return status == GoalStatus.STATUS_SUCCEEDED, result

    def call_connect(self, kind, value):
        cli = self.charger_srv if kind == 'charge' else self.unloader_srv
        if cli.service_is_ready():
            cli.call_async(SetBool.Request(data=value))
        else:
            self.get_logger().error(f'{cli.srv_name} not available')

    def publish_route(self, points):
        path = Path()
        path.header.frame_id = self.gframe
        path.header.stamp = self.get_clock().now().to_msg()
        for (x, y) in points:
            path.poses.append(make_pose_stamped(x, y, 0.0, self.gframe))
        self.route_pub.publish(path)

    # ------------------------------------------------------------ main loop
    def tick(self):
        self.state_pub.publish(String(data=self.state))
        self.advance()
        self.update_blade()

    def advance(self):
        now = self.now()
        self.blacklist = {k: t for k, t in self.blacklist.items() if t > now}

        if self.state == 'STRANDED':
            return
        if self.soc is not None and self.soc <= 0.0:
            self.cancel_goal()
            self.blade_wanted = False
            self.set_state('STRANDED', 'battery empty')
            return

        if self.state != 'PLAN':
            self.idle.reset()
        pose = self.robot_pose()
        if self.deferred is not None and now >= self.deferred[0]:
            fn = self.deferred[1]
            self.deferred = None
            fn()
        handler = getattr(self, 'st_' + self.state.lower())
        handler(pose, now)

    def check_interrupt(self, pose):
        """While mowing: go to a station if the battery or bin require it."""
        if pose is None or self.soc is None:
            return False
        kind = service_decision(self.soc, self.bin_level, self.soc_to_return(pose),
                                self.soc_via_unloader(pose),
                                self.get_parameter('soc_reserve').value,
                                self.get_parameter('bin_threshold').value)
        if kind is None:
            return False
        self.cancel_goal()
        self.blade_wanted = False
        if kind == 'charge' and self.bin_level >= self.get_parameter('bin_threshold').value:
            self.event('bin full but unloader detour not affordable: charging first', 'warn')
        self.service_kind = kind
        self.dock_retries = 0
        self.predock_attempt = 0
        self.predock_failures = 0
        self.set_state('GOTO_STATION',
                       f'{"battery low" if kind == "charge" else "bin full"} '
                       f'(soc={self.soc:.2f}, bin={self.bin_level:.2f})')
        return True

    # ---------------------------------------------------------------- states
    def st_wait_system(self, pose, now):
        ready = (pose is not None and self.soc is not None and self.map is not None
                 and self.nav_to.server_is_ready()
                 and self.dock_client.server_is_ready())
        if ready:
            self.set_state('PLAN', 'all systems ready')
        elif now - self.state_since > 10.0:
            self.get_logger().info(
                f'waiting: pose={pose is not None} battery={self.soc is not None} '
                f'map={self.map is not None} nav={self.nav_to.server_is_ready()} '
                f'dock={self.dock_client.server_is_ready()}', throttle_duration_sec=10.0)

    def st_plan(self, pose, now):
        if pose is None or self.check_interrupt(pose):
            return
        # V6.1 end-of-work: fresh grass data with zero targets for IDLE_TIME s
        self.blade_wanted = False
        was_idle = self.idle.since is not None
        self.idle.update(now, self.targets_n, self.targets_time)
        if self.idle.since is not None and not was_idle:
            self.event('no overgrown grass: waiting for new mowing targets')
        if self.idle.expired(now):
            self.start_end_of_work(pose)
            return
        if now - self.last_plan_try < self.get_parameter('replan_period').value:
            return
        self.last_plan_try = now
        cands = []
        for (x, y, h) in self.targets:
            idx = self.patch_index(x, y)
            if idx in self.blacklist:
                continue
            wps = self.geom.coverage_waypoints(*idx, swath=self.get_parameter('swath').value,
                                               is_free=self.is_free)
            if len(wps) >= 2:
                cands.append((idx, (x, y), wps))
        if not cands:
            self.get_logger().info('no overgrown grass right now - waiting',
                                   throttle_duration_sec=30.0)
            return
        avail = self.soc - self.get_parameter('soc_reserve').value
        per_target = sum(path_length(c[2]) for c in cands) / len(cands) * self.epm
        order = plan_route((pose[0], pose[1]), [c[1] for c in cands],
                           max_targets=self.get_parameter('max_targets_per_route').value,
                           energy_per_meter=self.epm, energy_per_target=per_target,
                           available_energy=avail,
                           return_point=self.stations['charger'][0][:2])
        if not order:
            self.service_kind = 'charge'
            self.dock_retries = 0
            self.predock_attempt = 0
            self.predock_failures = 0
            self.set_state('GOTO_STATION', 'not enough energy for any target')
            return
        self.route = [(cands[i][0], cands[i][2]) for i in order]
        self.publish_route([(pose[0], pose[1])] + [cands[i][1] for i in order])
        self.get_logger().info('new route: ' + ' -> '.join(
            f'{c[0]}' for c in self.route))
        self.start_next_patch()

    def soc_via_unloader_safe(self, pose):
        return self.soc_via_unloader(pose) if pose is not None else math.inf

    def start_end_of_work(self, pose):
        kind = end_of_work_service(self.soc, self.bin_level, self.soc_via_unloader_safe(pose),
                                   self.get_parameter('soc_reserve').value,
                                   self.get_parameter('bin_empty_level').value)
        self.idle.reset()
        self.end_of_work = True
        self.next_service = None
        what = 'unloading' if kind == 'unload' else 'charging'
        self.begin_service_trip(kind, f'end-of-work {what} '
                                f'(soc={self.soc:.2f}, bin={self.bin_level:.2f})')

    def begin_service_trip(self, kind, why):
        self.blade_wanted = False
        self.service_kind = kind
        self.dock_retries = 0
        self.predock_attempt = 0
        self.predock_failures = 0
        self.event(f'END_OF_WORK: {why}')
        self.set_state('GOTO_STATION', why)

    def start_next_patch(self):
        if not self.route:
            self.current_patch = None
            self.target_pub.publish(String(data='{}'))
            self.set_state('PLAN', 'route finished')
            self.last_plan_try = 0.0
            return
        self.current_patch = self.route.pop(0)
        idx, wps = self.current_patch
        self.person_retries = 0
        self.entry_skips = 0
        cx, cy = self.geom.patch_center(*idx)
        self.target_pub.publish(String(data=json.dumps(
            {'patch': list(idx), 'x': round(cx, 2), 'y': round(cy, 2),
             'remaining': [list(r[0]) for r in self.route]})))
        x, y = wps[0]
        yaw = math.atan2(wps[1][1] - y, wps[1][0] - x)
        goal = NavigateToPose.Goal()
        goal.pose = make_pose_stamped(x, y, yaw, self.gframe, self.get_clock().now().to_msg())
        self.blade_wanted = False
        self.send_goal(self.nav_to, goal)
        self.set_state('GOTO_PATCH', f'patch {idx}')

    def st_goto_patch(self, pose, now):
        if self.check_interrupt(pose):
            return
        res = self.take_result()
        if res is None:
            return
        idx, wps = self.current_patch
        if not res[0]:
            if (self.person_blocked(now)
                    and self.person_retries < self.get_parameter('max_person_retries').value):
                self.person_retries += 1
                self.event(f'patch {idx}: path blocked near a person, waiting '
                           f'{self.get_parameter("person_wait").value:.0f} s and replanning '
                           f'(try {self.person_retries})', 'warn')
                self.defer(self.get_parameter('person_wait').value, self.resend_patch_goal)
                return
            # V5: an entry point inside a person protection zone is skipped;
            # the rest of the patch is still mowed (bounded: 3 skips)
            if len(wps) > 2 and getattr(self, 'entry_skips', 0) < 3:
                self.entry_skips = getattr(self, 'entry_skips', 0) + 1
                self.current_patch = (idx, wps[1:])
                self.event(f'patch {idx}: entry point unreachable, trying the next stripe point '
                           f'(skip {self.entry_skips})', 'warn')
                self.resend_patch_goal()
                return
            self.event(f'could not reach patch {idx}, blacklisting', 'warn')
            self.blacklist[idx] = now + self.get_parameter('blacklist_time').value
            self.start_next_patch()
            return
        self.person_retries = 0
        self.blade_wanted = True
        self.stripe_index = 1
        self.stripe_failures = 0
        self.set_state('MOW_PATCH', f'patch {idx}, {len(wps) - 1} stripe points')
        self.send_stripe_goal()

    def resend_patch_goal(self):
        if self.state != 'GOTO_PATCH' or self.current_patch is None:
            return
        _, wps = self.current_patch
        x, y = wps[0]
        yaw = math.atan2(wps[1][1] - y, wps[1][0] - x)
        goal = NavigateToPose.Goal()
        goal.pose = make_pose_stamped(x, y, yaw, self.gframe, self.get_clock().now().to_msg())
        self.send_goal(self.nav_to, goal)

    def send_stripe_goal(self):
        """Drive to the next stripe end point (one NavigateToPose per stripe leg)."""
        if self.state != 'MOW_PATCH' or self.current_patch is None:
            return
        _, wps = self.current_patch
        k = self.stripe_index
        px, py = wps[k - 1]
        x, y = wps[k]
        goal = NavigateToPose.Goal()
        goal.pose = make_pose_stamped(x, y, math.atan2(y - py, x - px), self.gframe,
                                      self.get_clock().now().to_msg())
        self.send_goal(self.nav_to, goal)

    def st_mow_patch(self, pose, now):
        if self.check_interrupt(pose):
            return
        res = self.take_result()
        if res is None:
            return
        idx, wps = self.current_patch
        if not res[0]:
            if (self.person_blocked(now)
                    and self.person_retries < self.get_parameter('max_person_retries').value):
                self.person_retries += 1
                self.event(f'patch {idx}: stripe {self.stripe_index} blocked near a person, '
                           f'waiting (try {self.person_retries})', 'warn')
                self.defer(self.get_parameter('person_wait').value, self.send_stripe_goal)
                return
            self.stripe_failures += 1
            self.get_logger().warn(f'patch {idx}: stripe point {self.stripe_index} unreachable')
        self.person_retries = 0
        self.stripe_index += 1
        if self.stripe_index < len(wps):
            self.send_stripe_goal()
            return
        self.blade_wanted = False
        if self.stripe_failures > len(wps) // 2:
            self.event(f'mowing of patch {idx} incomplete, blacklisting', 'warn')
            self.blacklist[idx] = now + self.get_parameter('blacklist_time').value / 2.0
        self.start_next_patch()

    # ---------------------------------------------------------------- states
    def predock_pose(self):
        """Next collision-free pre-dock candidate with the marker in view."""
        nominal, _ = self.stations['charger' if self.service_kind == 'charge' else 'unloader']
        cands = predock_candidates(*nominal)
        for k in range(len(cands)):
            c = cands[(self.predock_attempt + k) % len(cands)]
            if self.is_free(c[0], c[1]) and marker_in_view(c, nominal):
                self.predock_attempt = (self.predock_attempt + k) % len(cands)
                return c
        return nominal

    def st_goto_station(self, pose, now):
        if self.deferred is not None:
            return
        # V4: an unloading trip is abandoned in favour of the charger if the
        # unloader -> charger budget no longer holds (never strand for unloading)
        if (self.service_kind == 'unload' and pose is not None and self.soc is not None
                and self.soc - self.soc_via_unloader(pose)
                <= self.get_parameter('soc_reserve').value):
            self.cancel_goal()
            self.service_kind = 'charge'
            self.predock_attempt = 0
            self.predock_failures = 0
            self.event(f'energy budget: unloader detour no longer affordable '
                       f'(soc={self.soc:.2f}), going to charger first', 'warn')
            return
        if not self.pending and self.action_result is None:
            x, y, yaw = self.predock_pose()
            goal = NavigateToPose.Goal()
            goal.pose = make_pose_stamped(x, y, yaw, self.gframe,
                                          self.get_clock().now().to_msg())
            self.send_goal(self.nav_to, goal)
            return
        res = self.take_result()
        if res is None:
            return
        if res[0]:
            self.predock_failures = 0
            goal = Dock.Goal()
            goal.station = 'charger' if self.service_kind == 'charge' else 'unloader'
            goal.marker_id = int(self.stations[goal.station][1])
            goal.target_distance = float(self.get_parameter('dock_target_distance').value)
            goal.undock = False
            self.send_goal(self.dock_client, goal)
            self.set_state('DOCK', goal.station)
            return
        self.predock_failures += 1
        limit = self.get_parameter('max_predock_failures').value
        if self.predock_failures > limit:
            self.event(f'pre-dock pose unreachable after {limit} retries: giving up', 'error')
            self.set_state('STRANDED', 'pre-dock unreachable')
            return
        if self.predock_failures >= 2:          # nominal pose failed twice: try alternatives
            self.predock_attempt += 1
        wait = self.get_parameter('predock_wait').value
        self.event(f'pre-dock pose not reached ({self.predock_failures}/{limit}'
                   f'{", person nearby" if self.person_blocked(now) else ""}); '
                   f'waiting {wait:.0f} s, candidate {self.predock_attempt % 4}', 'warn')
        self.defer(wait, lambda: None)          # the next tick resends the goal

    def st_dock(self, pose, now):
        res = self.take_result()
        if res is None:
            return
        if res[0]:
            self.call_connect(self.service_kind, True)
            self.set_state('SERVICE', 'charging' if self.service_kind == 'charge'
                           else 'unloading')
            return
        msg = res[1].message if res[1] is not None else 'no result'
        self.dock_retries += 1
        if self.dock_retries > self.get_parameter('max_dock_retries').value:
            self.event(f'docking failed ({msg}); giving up', 'error')
            self.set_state('STRANDED', f'docking failed: {msg}')
            return
        self.event(f'docking failed ({msg}); back to pre-dock, retry {self.dock_retries}', 'warn')
        self.set_state('GOTO_STATION', 'dock retry')

    def st_service(self, pose, now):
        if self.service_kind == 'charge':
            done = self.soc is not None and self.soc >= self.get_parameter('charge_full').value
        else:
            done = self.bin_level <= self.get_parameter('bin_empty_level').value
        if not done:
            return
        if self.end_of_work:
            nxt = after_service(self.service_kind, self.soc, self.bin_level,
                                self.soc_via_unloader_safe(pose),
                                self.get_parameter('soc_reserve').value,
                                self.get_parameter('bin_empty_level').value,
                                self.get_parameter('charge_full').value,
                                grass_present(now, self.targets_n, self.targets_time))
            if nxt == 'standby':        # stay docked, charger stays connected
                self.event('END_OF_WORK: ready - awaiting new targets (docked at charger)')
                self.set_state('STANDBY', 'ready - awaiting new targets')
                return
            if nxt == 'resume':
                self.end_of_work = False
                self.event('END_OF_WORK: new grass detected, resuming after service')
            else:
                self.next_service = nxt
        self.call_connect(self.service_kind, False)
        self.undock_retries = 0
        self.send_undock()
        self.set_state('UNDOCK', f'{self.service_kind} complete')

    def send_undock(self):
        if self.state not in ('SERVICE', 'UNDOCK'):
            return
        goal = Dock.Goal()
        goal.undock = True
        self.send_goal(self.dock_client, goal)

    def st_undock(self, pose, now):
        if self.deferred is not None:
            return
        res = self.take_result()
        if res is None:
            return
        if not res[0]:
            msg = res[1].message if res[1] is not None else 'no result'
            if self.undock_retries < self.get_parameter('max_undock_retries').value:
                self.undock_retries += 1
                wait = self.get_parameter('undock_wait').value
                self.event(f'undock failed ({msg}); waiting {wait:.0f} s, '
                           f'retry {self.undock_retries}', 'warn')
                self.defer(wait, self.send_undock)
                return
            self.event(f'undock failed ({msg}) after retries', 'error')
            self.service_kind = None
            self.set_state('STRANDED', f'undock failed: {msg}')
            return
        if self.end_of_work and self.next_service is not None:
            kind, self.next_service = self.next_service, None
            if not grass_present(now, self.targets_n, self.targets_time):
                self.begin_service_trip(kind, 'end-of-work '
                                        + ('unloading' if kind == 'unload' else 'charging'))
                return
            self.event('END_OF_WORK: new grass detected, resuming')
        self.end_of_work = False
        self.service_kind = None
        self.last_plan_try = 0.0
        self.set_state('PLAN', 'undocked')

    def st_standby(self, pose, now):
        """V6.1: docked and charging-connected at the charger until new grass."""
        if not grass_present(now, self.targets_n, self.targets_time):
            return
        self.event('END_OF_WORK: new grass detected, undocking from standby')
        self.call_connect('charge', False)
        self.end_of_work = False
        self.next_service = None
        self.undock_retries = 0
        self.set_state('UNDOCK', 'new targets')
        self.send_undock()

    def st_stranded(self, pose, now):
        pass


def main(args=None):
    rclpy.init(args=args)
    node = MissionManager()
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
