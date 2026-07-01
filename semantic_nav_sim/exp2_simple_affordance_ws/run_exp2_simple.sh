#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate conceptgraph

python3 exp2_simple_affordance_astar.py \
  --vlmap_dir ../exp1_open_vocab_vlmap_ws/outputs/open_vocab_2d_vlmap_full \
  --map_yaml ../outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml \
  --affordance_config config/affordance_objects.json \
  --poses_yaml /home/nsc/fetch_ws/src/fetch_semantic_nav/config/soccer_start_goal_poses.yaml \
  --fallback_goal_yaml ../exp1_open_vocab_vlmap_ws/outputs/open_vocab_2d_vlmap_full/queries/doorway/selected_goal_doorway.yaml \
  --object_name soccer_ball \
  --safety_margin 0.10 \
  --out_dir outputs/exp2_simple_soccer_movable_astar

echo ""
echo "Open results:"
echo "  xdg-open outputs/exp2_simple_soccer_movable_astar/movable_query_soccer_ball.png"
echo "  xdg-open outputs/exp2_simple_soccer_movable_astar/astar_movable_comparison.png"
echo "  cat outputs/exp2_simple_soccer_movable_astar/exp2_simple_affordance_result.json"
