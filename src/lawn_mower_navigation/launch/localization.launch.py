"""EKF (odom + IMU) + map_server + AMCL."""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('lawn_mower_navigation')
    params = LaunchConfiguration('params_file')
    map_yaml = LaunchConfiguration('map')
    with open(os.path.join(pkg, 'config', 'spawn.yaml')) as f:
        spawn = yaml.safe_load(f)
    # V5 controlled test start: MOWER_SPAWN="x,y,yaw" (same pose for Gazebo and AMCL)
    if os.environ.get('MOWER_SPAWN'):
        spawn = dict(zip(('x', 'y', 'yaw'), map(float, os.environ['MOWER_SPAWN'].split(','))))
    init = {'initial_pose.x': float(spawn['x']), 'initial_pose.y': float(spawn['y']),
            'initial_pose.yaw': float(spawn['yaw']), 'set_initial_pose': True}

    return LaunchDescription([
        DeclareLaunchArgument('params_file',
                              default_value=os.path.join(pkg, 'config', 'nav2_params.yaml')),
        DeclareLaunchArgument('map', default_value=os.path.join(pkg, 'maps', 'lawn.yaml')),

        Node(package='robot_localization', executable='ekf_node', name='ekf_filter_node',
             output='screen', parameters=[os.path.join(pkg, 'config', 'ekf.yaml')]),
        Node(package='nav2_map_server', executable='map_server', name='map_server',
             output='screen',
             parameters=[params, {'yaml_filename': map_yaml, 'use_sim_time': True}]),
        Node(package='nav2_amcl', executable='amcl', name='amcl', output='screen',
             parameters=[params, init]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_localization', output='screen',
             parameters=[{'use_sim_time': True, 'autostart': True,
                          'node_names': ['map_server', 'amcl']}]),
    ])
