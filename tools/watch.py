"""Record only observed ROS messages. Blank means not received yet."""
import csv
import sys
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import BatteryState, Image, Imu, LaserScan
from geometry_msgs.msg import PoseArray
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float32, Float64, String

rclpy.init()
node = Node('mower_auto' if '/auto_' in sys.argv[1] else 'mower_observer')
fields = ['sim_s','state','soc','bin','blade_rad_s','person_m','cut_m3','x_odom','y_odom','targets','below_8cm']
streams = ['grass/overgrown','grass/mowed_fraction','scan','imu','camera/image_raw','odometry/filtered','people/nearest_distance']
state = dict.fromkeys(fields, '')
seen = {}
def receive(topic, msg):
    seen[topic] = time.monotonic()
    if topic == 'grass/overgrown':
        state['targets'] = len(msg.poses)
    if topic == 'grass/mowed_fraction':
        state['below_8cm'] = round(msg.data,4)
    if topic == 'clock':
        state['sim_s'] = round(msg.clock.sec + msg.clock.nanosec/1e9, 3)
    if topic == 'mission/state':
        state['state'] = msg.data
    if topic == 'battery_state':
        state['soc'] = round(msg.percentage, 4)
    if topic == 'grass/mowed_volume':
        state['cut_m3'] = (state['cut_m3'] or 0.0) + msg.data
    if topic == 'odometry/filtered':
        pos = msg.pose.pose.position
        state.update(x_odom=round(pos.x,3), y_odom=round(pos.y,3))
    for name, key in [('bin_level','bin'),('blade_cmd','blade_rad_s'),
                      ('people/nearest_distance','person_m')]:
        if topic == name:
            state[key] = round(msg.data,3)

for name, cls in [('grass/overgrown',PoseArray),('grass/mowed_fraction',Float32),('clock', Clock), ('scan', LaserScan), ('imu', Imu),
                  ('camera/image_raw', Image), ('odometry/filtered', Odometry),
                  ('grass/mowed_volume', Float64), ('mission/state', String),
                  ('battery_state', BatteryState), ('bin_level', Float32),
                  ('people/nearest_distance', Float32), ('blade_cmd', Float64)]:
    node.create_subscription(cls, name, lambda m, t=name: receive(t,m),
                             50 if name == 'grass/mowed_volume' else qos_profile_sensor_data)
with open(sys.argv[1], 'x', buffering=1) as out:
    writer = csv.writer(out)
    header = fields + ['missing_or_stale_3s']
    writer.writerow(header)
    print(' | '.join(header))
    def log():
        if state['sim_s'] == '': return
        stale = [t for t in streams + ['clock','mission/state','battery_state','bin_level','blade_cmd']
                 if time.monotonic() - seen.get(t,-99) > 3]
        row = [state[k] for k in fields]+[' '.join(stale)]
        writer.writerow(row)
        print(' | '.join(map(str,row)),flush=True)
    node.create_timer(1.0,log)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
