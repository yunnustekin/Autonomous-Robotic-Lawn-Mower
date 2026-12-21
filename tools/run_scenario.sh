#!/usr/bin/env bash
# V5 test runner: one simulation + independent clearance audit.
# Usage: [MOWER_SPAWN="x,y,yaw"] bash tools/run_scenario.sh <mode> <wall_seconds>
# The audit starts together with the simulation (it waits up to 180 s for the
# first Gazebo sample), so robot motion is covered from its start. At the end
# the simulation gets SIGINT first (robot motion ends), the audit 1 s later
# (before its 5 s stall detector), then the simulation is waited for.
set -u
cd "$(dirname "$0")/.."
mode=$1; dur=$2
if pgrep -f 'gz sim' >/dev/null; then echo "Another simulation is running; not starting."; exit 1; fi
setsid bash demo.sh "$mode" > /dev/null 2>&1 &
sim=$!
echo "sim pgid=$sim mode=$mode spawn=${MOWER_SPAWN:-default}"
sleep 1
setsid bash demo.sh audit > "results/audit_stdout_${mode}_$(date +%H%M%S).txt" 2>&1 &
aud=$!
sleep "$dur"
kill -INT -"$sim" 2>/dev/null
sleep 1
kill -INT "$aud" 2>/dev/null     # audit python only (exec); it stops its gz child itself
for _ in $(seq 40); do pgrep -f 'gz sim' >/dev/null || break; sleep 1; done
if pgrep -f 'gz sim' >/dev/null; then kill -TERM -"$sim" 2>/dev/null; sleep 5; fi
for _ in $(seq 15); do kill -0 "$aud" 2>/dev/null || break; sleep 1; done
kill -0 "$aud" 2>/dev/null && echo "WARNING: audit still running (pid $aud)"
pgrep -f 'gz sim' >/dev/null && echo "WARNING: simulator still running" || echo "stopped cleanly"
