#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
mode=${1:-normal}
case "$mode" in normal|charge|unload|service|seated|crossing|endofwork|check|build|watch|live|record|panel|audit|lidar|rviz) ;; *) echo "Use normal, charge, unload, service, seated, crossing, endofwork, check, build, watch, live, panel, audit, lidar, rviz or record"; exit 2;; esac
shift || true
if [[ $PWD == *" "* ]]; then echo "Extract to a path without spaces"; exit 2; fi
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=${MOWER_DOMAIN:-48}
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_PARTITION="mower_${USER}_${ROS_DOMAIN_ID}"
mkdir -p results
stamp=$(date +%Y%m%d_%H%M%S)
case "$mode" in
audit) exec /usr/bin/python3 tools/audit.py "results/clearance_$stamp.csv";;
panel) exec bash ME48B_Panel.sh;;
watch) exec /usr/bin/python3 tools/watch.py "results/mission_$stamp.csv";;
live) exec /usr/bin/python3 tools/live.py;;
lidar|rviz)  # V6: RViz only - connects to the RUNNING simulation, starts no Gazebo
  [[ -e install/setup.bash ]] && source install/setup.bash
  cfg=src/lawn_mower_bringup/rviz/$([[ $mode == lidar ]] && echo lidar_view.rviz || echo navigation_view.rviz)
  exec rviz2 -d "$cfg" --ros-args -p use_sim_time:=true;;
record) exec ros2 bag record -o "results/bag_$stamp" /clock /tf /tf_static /scan /imu /odom /odometry/filtered /cmd_vel /drive/checked /people/relative /mission/state /mission/route /grass/mowed_volume /blade_cmd /battery_state /bin_level /people/nearest_distance /people/detections /joint_states;;
esac
check_env(){
  local bad=0
  for cmd in colcon ros2 gz; do command -v "$cmd" || bad=1; done
  /usr/bin/python3 -c 'import cv2, yaml, numpy, rclpy; print("OpenCV",cv2.__version__); print(cv2.aruco.DICT_4X4_50)' || bad=1
  for p in ros_gz_sim ros_gz_bridge ros_gz_interfaces robot_localization xacro nav2_amcl nav2_mppi_controller nav2_bt_navigator nav2_navfn_planner nav2_velocity_smoother nav2_map_server nav2_waypoint_follower nav2_behaviors robot_state_publisher rviz2; do
    ros2 pkg prefix "$p" >/dev/null || { echo "Missing: $p"; bad=1; }
  done
  return "$bad"
}
if [[ "$mode" == check || "$mode" == build || ! -e install/setup.bash || ! -e .built ]]; then
  check_env
  if [[ "$mode" == check ]]; then echo "Preflight OK"; exit; fi
  colcon build --symlink-install --parallel-workers 2 --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 2>&1 | tee "results/build_$stamp.log"
  touch .built
fi
if [[ "$mode" == build ]]; then exit; fi
export MOWER_TRIAL="$mode"
/usr/bin/python3 tools/watch.py "results/auto_${mode}_$stamp.csv" > /dev/null &
observer=$!
cleanup() {
  kill "$observer" 2>/dev/null || true
  wait "$observer" 2>/dev/null || true
}
trap cleanup EXIT
echo "Automatic CSV in results/. Dashboard: bash demo.sh panel"
echo "Simulation scenario $mode. Second terminal: bash demo.sh watch"
bash scripts/run_sim.sh rviz:=false "$@" 2>&1 | tee "results/${mode}_$stamp.log"
