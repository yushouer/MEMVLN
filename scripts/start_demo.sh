#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/mujoco_demo"
unset VLN_TEST_OBSTACLE
export MUJOCO_GL=egl
export VLN_LOCAL_PLANNER=grid_astar
export VLN_GRID_MAP="$ROOT/maps/scene_grid_full_no_test_obstacle.npz"
export VLN_MPC_MODE=original VLN_SAFETY_MODE=grid_stop
export VLN_MEM_V1=on VLN_MEM_V2=on VLN_MEM_STOP_V11=off
export VLN_PATH_CONSISTENCY=off VLN_NAV_RECOVERY=off VLN_PATH_EVIDENCE=off
export VLN_RUN_EPOCH_GUARD=off VLN_SAFETY_SPEED_FALLBACK=off
export VLN_SAFETY_ADAPTIVE_CERT=off VLN_ADAPTIVE_CLEARANCE_CERT=off
exec vln-mujoco --vln-server ws://127.0.0.1:8050 --host 127.0.0.1 --port 8088
