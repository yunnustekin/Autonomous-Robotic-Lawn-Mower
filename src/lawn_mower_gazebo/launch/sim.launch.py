"""Start Gazebo Harmonic with the lawn world, spawn the mower and bridge topics.

  ros2 launch lawn_mower_gazebo sim.launch.py [headless:=true] [world:=/path/to.sdf]
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument,
                            IncludeLaunchDescription)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    gz_pkg = get_package_share_directory('lawn_mower_gazebo')
    desc_pkg = get_package_share_directory('lawn_mower_description')
    nav_pkg = get_package_share_directory('lawn_mower_navigation')
    ros_gz_sim = get_package_share_directory('ros_gz_sim')

    with open(os.path.join(nav_pkg, 'config', 'spawn.yaml')) as f:
        spawn = yaml.safe_load(f)
    # V5 controlled test start: MOWER_SPAWN="x,y,yaw" (same pose for Gazebo and AMCL)
    if os.environ.get('MOWER_SPAWN'):
        spawn = dict(zip(('x', 'y', 'yaw'), map(float, os.environ['MOWER_SPAWN'].split(','))))

    gui_cfg = os.path.join(gz_pkg, 'config', 'gui.config')   # V6 default camera
    world = LaunchConfiguration('world')
    headless = LaunchConfiguration('headless')

    server_only = LaunchConfiguration('server_only')
    # headless:=true    -> gz server only, EGL headless rendering (GPU, no X needed)
    # server_only:=true -> gz server only, normal rendering (e.g. under Xvfb)
    gz_args = PythonExpression([
        "'-r -v 2 ' + ('-s --headless-rendering ' if '", headless, "' == 'true' else "
        "('-s ' if '", server_only, "' == 'true' else '--gui-config " + gui_cfg + " ')) + '",
        world, "'"])

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value=os.path.join(gz_pkg, 'worlds', 'lawn.sdf')),
        DeclareLaunchArgument('headless', default_value='false',
                              description='gz server only + EGL headless rendering'),
        DeclareLaunchArgument('server_only', default_value='false',
                              description='gz server only (no GUI), normal rendering'),
        # Let Gazebo find model://aruco_marker_* and the robot meshes
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.join(gz_pkg, 'models')),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.dirname(desc_pkg)),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(ros_gz_sim, 'launch', 'gz_sim.launch.py')),
            launch_arguments={'gz_args': gz_args, 'on_exit_shutdown': 'true'}.items()),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(desc_pkg, 'launch', 'rsp.launch.py')),
            launch_arguments={'use_sim_time': 'true'}.items()),

        Node(package='ros_gz_sim', executable='create', output='screen',
             arguments=['-name', 'lawn_mower', '-topic', 'robot_description',
                        '-x', str(spawn['x']), '-y', str(spawn['y']), '-z', '0.02',
                        '-Y', str(spawn['yaw'])]),

        Node(package='ros_gz_bridge', executable='parameter_bridge', name='gz_bridge',
             output='screen',
             parameters=[{'config_file': os.path.join(gz_pkg, 'config', 'bridge.yaml'),
                          'use_sim_time': True}]),
        # Service bridge used by grass_manager to move the grass tiles
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='gz_service_bridge',
             output='screen',
             arguments=['/world/lawn/set_pose@ros_gz_interfaces/srv/SetEntityPose'],
             parameters=[{'use_sim_time': True}]),
    ])
