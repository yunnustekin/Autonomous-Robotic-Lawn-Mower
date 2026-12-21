"""Everything: Gazebo + robot + EKF/AMCL + Nav2 + mission (+ RViz).

  ros2 launch lawn_mower_bringup bringup.launch.py [rviz:=true] [headless:=false] [server_only:=false]
                                                   [mission:=true]
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    gz = get_package_share_directory('lawn_mower_gazebo')
    nav = get_package_share_directory('lawn_mower_navigation')
    bringup = get_package_share_directory('lawn_mower_bringup')

    def include(pkg_dir, name, args=None, delay=0.0, condition=None):
        inc = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(pkg_dir, 'launch', name)),
            launch_arguments=(args or {}).items(), condition=condition)
        return TimerAction(period=delay, actions=[inc]) if delay > 0 else inc

    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('headless', default_value='false',
                              description='No Gazebo GUI, EGL headless rendering'),
        DeclareLaunchArgument('server_only', default_value='false',
                              description='No Gazebo GUI, normal rendering (Xvfb)'),
        DeclareLaunchArgument('mission', default_value='true',
                              description='Start the autonomous mission (false = Nav2 only)'),

        include(gz, 'sim.launch.py', {'headless': LaunchConfiguration('headless'),
                                      'server_only': LaunchConfiguration('server_only')}),
        include(nav, 'localization.launch.py', delay=5.0),
        include(nav, 'navigation.launch.py', delay=8.0),
        include(bringup, 'mission.launch.py', delay=12.0,
                condition=IfCondition(LaunchConfiguration('mission'))),

        Node(package='rviz2', executable='rviz2', output='log',
             arguments=['-d', os.path.join(bringup, 'rviz', 'lawn_mower.rviz')],
             parameters=[{'use_sim_time': True}],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
