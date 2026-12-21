"""robot_state: simulated battery and grass-bin states of the mower.

Subscribes
  odometry/filtered (nav_msgs/Odometry)  -> speed for battery drain
  blade_cmd (std_msgs/Float64)           -> blade on/off for battery drain
  grass/mowed_volume (std_msgs/Float64)  -> fills the bin
Publishes
  battery_state (sensor_msgs/BatteryState), bin_level (std_msgs/Float32)
Services (std_srvs/SetBool)
  charger/connect   true while the robot is docked at the charging station
  unloader/connect  true while the robot is docked at the unloading station
"""
import os

from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import BatteryState
from std_msgs.msg import Float32, Float64
from std_srvs.srv import SetBool

from .trial import Trial
from .energy_model import BatteryModel, BinModel


class RobotState(Node):

    def __init__(self):
        super().__init__('robot_state')
        p = self.declare_parameter
        p('initial_soc', 1.0)
        p('idle_rate', 0.0005)
        p('motion_rate', 0.002)
        p('blade_rate', 0.0015)
        p('charge_rate', 0.02)
        p('bin_capacity_m3', 1.5)
        p('bin_empty_rate', 0.1)
        p('blade_on_threshold', 10.0)
        p('rate', 10.0)
        gp = lambda n: self.get_parameter(n).value  # noqa: E731

        self.battery = BatteryModel(gp('initial_soc'), gp('idle_rate'), gp('motion_rate'),
                                    gp('blade_rate'), gp('charge_rate'))
        self.bin = BinModel(gp('bin_capacity_m3'), 0.0, gp('bin_empty_rate'))
        self.trial = Trial(os.environ.get('MOWER_TRIAL', 'normal'))
        self.get_logger().info('SIMULATION scenario: ' + self.trial.mode)
        if self.trial.mode == 'endofwork':      # V6.1 TEST ONLY
            from .trial import ENDOFWORK_BIN
            self.bin.level = ENDOFWORK_BIN
            self.get_logger().warn(f'TEST endofwork: bin starts at {ENDOFWORK_BIN:.2f}')
        self.blade_thr = gp('blade_on_threshold')
        self.speed = 0.0
        self.blade_on = False
        self.last_t = None
        self.warned_empty = False

        self.create_subscription(Odometry, 'odometry/filtered', self.on_odom, 10)
        self.create_subscription(Float64, 'blade_cmd', self.on_blade, 10)
        self.create_subscription(Float64, 'grass/mowed_volume', self.on_volume, 50)
        self.pub_batt = self.create_publisher(BatteryState, 'battery_state', 10)
        self.pub_bin = self.create_publisher(Float32, 'bin_level', 10)
        self.create_service(SetBool, 'charger/connect', self.on_charger)
        self.create_service(SetBool, 'unloader/connect', self.on_unloader)
        self.create_timer(1.0 / gp('rate'), self.on_timer)

    def on_odom(self, msg):
        self.speed = abs(msg.twist.twist.linear.x)

    def on_blade(self, msg):
        self.blade_on = abs(msg.data) >= self.blade_thr

    def on_volume(self, msg):
        if not self.bin.unloading:
            self.bin.add(msg.data)
            if self.trial.observe(msg.data, self.battery, self.bin):
                self.get_logger().warn('TEST INJECTION after mowing: ' + self.trial.mode)

    def on_charger(self, req, res):
        self.battery.charging = bool(req.data)
        res.success = True
        res.message = 'charging' if req.data else 'disconnected from charger'
        self.get_logger().info(res.message)
        return res

    def on_unloader(self, req, res):
        self.bin.unloading = bool(req.data)
        res.success = True
        res.message = 'unloading bin' if req.data else 'disconnected from unloader'
        self.get_logger().info(res.message)
        return res

    def on_timer(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.last_t is None:
            self.last_t = now
            return
        dt = now - self.last_t
        self.last_t = now
        if dt <= 0.0 or dt > 5.0:
            return
        self.battery.step(dt, self.speed, self.blade_on)
        self.bin.step(dt)
        if self.battery.empty and not self.warned_empty:
            self.get_logger().error('BATTERY EMPTY - robot stranded')
            self.warned_empty = True
        elif not self.battery.empty:
            self.warned_empty = False

        b = BatteryState()
        b.header.stamp = self.get_clock().now().to_msg()
        b.percentage = float(self.battery.soc)
        b.voltage = float(21.0 + 4.2 * self.battery.soc)
        b.present = True
        b.power_supply_technology = BatteryState.POWER_SUPPLY_TECHNOLOGY_LION
        b.power_supply_status = (BatteryState.POWER_SUPPLY_STATUS_CHARGING
                                 if self.battery.charging
                                 else BatteryState.POWER_SUPPLY_STATUS_DISCHARGING)
        self.pub_batt.publish(b)
        self.pub_bin.publish(Float32(data=float(self.bin.level)))


def main(args=None):
    rclpy.init(args=args)
    node = RobotState()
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
