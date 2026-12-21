"""Mission nodes: grass simulation, battery/bin, people detection, docking, task FSM."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('lawn_mower_mission'), 'config')
    params = [os.path.join(cfg, 'mission.yaml'), os.path.join(cfg, 'layout.yaml')]

    def node(executable):
        return Node(package='lawn_mower_mission', executable=executable, name=executable,
                    output='screen', parameters=params)

    return LaunchDescription([
        node('drive_guard'),
        node('grass_manager'),
        node('robot_state'),
        node('people_detector'),
        node('docking_server'),
        node('mission_manager'),
    ])
