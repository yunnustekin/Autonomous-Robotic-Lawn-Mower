#!/usr/bin/env bash
# Start the full simulation (Gazebo + Nav2 + mission + RViz).
# Extra arguments are passed to ros2 launch, e.g.:  bash scripts/run_sim.sh rviz:=false
set -eo pipefail
WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
# shellcheck disable=SC1091
source "${WS_DIR}/install/setup.bash"
# Laptop with hybrid graphics: render Gazebo on the NVIDIA GPU
if command -v nvidia-smi >/dev/null 2>&1; then
  export __NV_PRIME_RENDER_OFFLOAD=1
  export __GLX_VENDOR_LIBRARY_NAME=nvidia
fi
exec ros2 launch lawn_mower_bringup bringup.launch.py "$@"
