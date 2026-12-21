# Autonomous Robotic Lawn Mower

**ME48B – Introduction to Mobile Robotics · Boğaziçi University · Mechanical Engineering**
Team: Yunus Emre Tekin · Gürkan Alper Gürel · Yakup Ali Cebeci
Repository: https://github.com/yunnustekin/Autonomous-Robotic-Lawn-Mower

ROS 2 Jazzy · Gazebo Harmonic · Nav2 · Ubuntu 24.04

A simulated autonomous lawn mower for a public park. The robot:
- finds overgrown grass and plans an energy-aware route;
- mows patch by patch with stripe coverage;
- avoids seated and walking people using LiDAR person tracking;
- returns to a charging station and an unloading station, docking visually with an ArUco marker;
- performs end-of-work servicing and waits in standby until new grass grows.

The project was developed for the ME48B course. It is a **simulation only**: the safety logic is a simulation guard, not a certified safety function.

![Simulation, RViz LiDAR view and web dashboard](docs/screen_full_layout.jpg)

![Park layout](docs/park_plan.png)

## Features

| Area | What it does |
|---|---|
| Grass model | Mowing area of 2 m patches (outer ring excluded as a boundary margin). Grass grows over time. A patch counts as overgrown above 8 cm and as mowed below 3 cm; grass is capped at 15 cm. Gazebo tiles show the grass height |
| Route planning | Nearest-neighbour + 2-opt ordering within a battery budget (keeps a return reserve) |
| Navigation | Nav2 (AMCL, MPPI controller, NavFn planner) on a static park map, with a separate person obstacle layer fed by the people detector |
| Mowing | Stripe coverage waypoints per patch. The blade runs only in `MOW_PATCH` with fresh, clear person data |
| Human safety | LiDAR clusters become person candidates with tracking and prediction. Blade stops at 1.65 m (restarts above 1.85 m). Drive guard slows at 1.35 m and stops at 0.90 m. Predictive yield and escape when a walker is about to cross. Undocking pauses if someone is behind the robot |
| Energy | Battery model (idle, motion, blade). Goes to the charger when the remaining energy is needed for the return. An unloading trip starts only if the unloader → charger trip stays above the reserve |
| Collection bin | Bin fills with the cut volume. Goes to the unloader at 95 % |
| Visual docking | Front camera detects ArUco markers (ID 0 = charger, ID 1 = unloader). Pre-dock pose, then closed-loop approach with distance, lateral and heading acceptance. Bounded retries and alternative pre-dock poses |
| End of work | After 30 s (simulation time) of fresh grass data with 0 overgrown patches: unload if needed, charge to full, stay docked in `STANDBY`. New grass makes the robot undock automatically and resume |
| Dashboards | Web dashboard (`demo.sh panel`, English). Terminal dashboard (`demo.sh live`, Turkish labels). RViz views for LiDAR and navigation |

## Architecture

![Software architecture](docs/architecture.png)

- **Localization:** robot_localization EKF (wheel odometry + IMU), then AMCL on the known occupancy map (no online SLAM).
- **Grass model:** 0.5 m cells grouped into 2 × 2 m patches. A patch is a target when the mean height of its eligible cells exceeds 8 cm. Grass height is simulated by `grass_manager`; there is no onboard grass-height sensor.
- **Route planning:** up to six targets, nearest-neighbour then 2-opt, accepted only if the energy budget, including the return to the charger, stays above the 12 % reserve.
- **Coverage:** alternating stripes 0.5 m apart. Stripe points too close to obstacles are filtered out. Near the fence this collapsed whole patches to a single line (below), so the outer 2 m ring of patches was excluded from mowing (139 → 103 eligible patches, 392.75 m²).
- **People:** scan points that do not match the map are clustered into candidates and tracked. The predicted motion feeds the drive guard (yield/escape) and the blade interlock.
- **Docking:** a Nav2 goal to the pre-dock pose, then ArUco pose estimation from the front camera and a closed-loop approach to the marker.

![Boundary stripe filtering](docs/boundary_stripes.png)

### Mission states
`WAIT_SYSTEM → PLAN → GOTO_PATCH → MOW_PATCH → … → GOTO_STATION → DOCK → SERVICE → UNDOCK → PLAN`, plus `STANDBY` (end of work, docked at the charger) and `STRANDED` (unrecoverable failure; waits for an operator).

![Mission FSM](docs/mission_fsm.png)

## Experimental results (final 30-minute run, 1432.9 s simulation time)

| Metric | Value |
|---|---|
| Unique area cut | 36.00 m² |
| Eligible grass below 8 cm at the end | 96.37 % |
| Visual dockings | 5 successful, 0 failed |
| Station services | 3 charges, 2 unloadings |
| Minimum battery | 16.78 % (no stranding) |
| End-of-work | standby at t = 689.7 s, automatic undock on new grass at t = 738.8 s |
| Crashes / stranded | 0 / 0 (3 non-fatal Nav2 path cancellation errors) |
| Closest LiDAR person candidate | 0.347 m (blade off) |
| Closest candidate with the blade on | 2.031 m (cut-off 1.65 m) |

![Battery and bin](docs/battery_bin.png)
![Targets](docs/targets.png)
![Person distance](docs/people_distance.png)

The distances are LiDAR candidate estimates, not ground-truth clearance. A single seeded simulation does not prove collision-free operation.

## Repository layout

```
demo.sh                   launcher for all modes (build, run, dashboards, tests)
ME48B_Panel.sh            web dashboard (Python standard library HTTP server + ROS subscriber)
scripts/run_sim.sh        ros2 launch wrapper
src/
  lawn_mower_bringup/     top-level launch files, RViz configs
  lawn_mower_description/ URDF/xacro robot model and meshes
  lawn_mower_gazebo/      world, park assets, ArUco station models, walking-person actor
  lawn_mower_interfaces/  Dock action definition
  lawn_mower_navigation/  map, Nav2 and robot_localization configuration
  lawn_mower_mission/     Python nodes: mission_manager, grass_manager, robot_state,
                          people_detector, drive_guard, docking_server (+ unit tests)
tools/                    world/asset generators, live dashboard, CSV observer,
                          evaluation-only clearance audit, analysis scripts
docs/                     images
results/                  run outputs (created at runtime, git-ignored)
```

## Requirements

- Ubuntu 24.04, ROS 2 **Jazzy**, Gazebo **Harmonic**. Tested on a laptop with an NVIDIA RTX 3050.
- ROS packages:
  `navigation2`, `robot_localization`, `ros_gz_sim`, `ros_gz_bridge`, `ros_gz_interfaces`, `xacro`, `robot_state_publisher`, `joint_state_publisher_gui`, `rviz2`.
- Python: `python3-numpy`, `python3-opencv` (with `cv2.aruco`), `python3-yaml`, `python3-pytest`.
- Build tool: `python3-colcon-common-extensions`.

## Installation

```bash
# ROS 2 Jazzy desktop must already be installed (docs.ros.org)
sudo apt update
sudo apt install ros-jazzy-navigation2 ros-jazzy-robot-localization \
  ros-jazzy-ros-gz ros-jazzy-xacro ros-jazzy-joint-state-publisher-gui \
  python3-colcon-common-extensions python3-opencv python3-numpy python3-yaml python3-pytest

git clone <this repository> ME48B_lawn_mower      # path must not contain spaces
cd ME48B_lawn_mower
bash demo.sh check        # preflight: verifies tools and ROS packages
bash demo.sh build        # colcon build --symlink-install
```

`demo.sh` sets an isolated environment: `ROS_DOMAIN_ID=48` (override with `MOWER_DOMAIN`), `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` and a private `GZ_PARTITION`. Run one simulation at a time.

## Running

Open one terminal per command, all in the repository folder.

```bash
bash demo.sh normal       # full simulation with Gazebo GUI (main demo)
bash demo.sh panel        # web dashboard -> http://127.0.0.1:8748/
bash demo.sh live         # terminal dashboard (Turkish labels)
bash demo.sh lidar        # RViz: LiDAR view (connects to the running simulation)
bash demo.sh rviz         # RViz: map, robot, LiDAR, path, goal, costmaps
bash demo.sh normal headless:=true    # without Gazebo GUI
```

Stop each process with **Ctrl+C**. Every run writes `results/<mode>_<time>.log` and an observer CSV `results/auto_<mode>_<time>.csv`. The CSV columns are sim time, state, SOC, bin, blade, nearest person, cut volume, pose, targets, area below 8 cm and stale topics.

### Scenario modes (labelled test inputs)

| Command | Purpose |
|---|---|
| `bash demo.sh charge` | Caps the simulated SOC at 12 % once after the first cut → charging trip |
| `bash demo.sh unload` | Sets the bin to 100 % once after the first cut → unloading trip |
| `bash demo.sh service` | Low SOC and full bin at once → energy priority (charge, then unload) |
| `bash demo.sh seated` | Long grass next to seated people |
| `bash demo.sh crossing` | Long grass across a walker's path |
| `bash demo.sh endofwork` | Starts with no long grass and the bin at 30 % → end-of-work servicing and standby |

These inject only the stated initial condition or fault. Navigation, perception, safety and docking are unchanged.

### Evaluation tools

```bash
bash demo.sh watch        # live CSV observer
bash demo.sh record       # rosbag of the main topics
bash demo.sh audit        # Gazebo ground-truth clearance audit (evaluation only, never used for control)
bash tools/run_scenario.sh <mode> <wall_seconds>    # simulation + audit, stopped cleanly
python3 tools/analyze_run.py results/<run>.log
```

## Tests

```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
cd src/lawn_mower_mission
python3 -m pytest -q -p no:cacheprovider test --deselect test/test_flake8.py
```

There are 84 unit tests:
- route planner, energy model, grass model, perception, docking geometry;
- scenarios and blade interlock;
- end-of-work logic;
- an rclpy logging regression test.

The ament flake8 test reports pre-existing style findings and is not used as a gate.

## Known limitations

- Nav2 start-up can occasionally stall in `WAIT_SYSTEM` (lifecycle race in `map_server`). Restart the simulation if the mission does not leave `WAIT_SYSTEM` within about a minute.
- Gazebo real-time factor is about 0.75–0.85 on an RTX 3050 laptop with the detailed park. Simulation time runs slower than wall time.
- Person detection is LiDAR-only. Candidates are not a head count, and the CSV person distance is an estimate, not true clearance.
- Station service (charging and unloading) is a simulated connection after a confirmed docking, not contact physics.

## Credits and licence

- Package manifests declare the MIT licence. Add a `LICENSE` file with the final author names before publishing.
- `src/lawn_mower_gazebo/models/walking_person/meshes/walk.dae` comes from Gazebo Classic (© 2012 Open Source Robotics Foundation, Apache 2.0). See the `LICENSE` and `README.md` in that folder.
- Park assets and ArUco station models are generated procedurally by `tools/generate_assets.py` and `tools/generate_world.py`.
