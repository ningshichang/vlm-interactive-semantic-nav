#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate conceptgraph

python3 exp3_soft_constraint_planner.py \
  --map_yaml ../outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml \
  --movable_mask ../exp2_simple_affordance_ws/outputs/exp2_simple_soccer_movable_astar/soccer_ball_movable_mask.npy \
  --poses_yaml /home/nsc/fetch_ws/src/fetch_semantic_nav/config/soccer_start_goal_poses.yaml \
  --fallback_goal_yaml ../exp1_open_vocab_vlmap_ws/outputs/open_vocab_2d_vlmap_full/queries/doorway/selected_goal_doorway.yaml \
  --safety_margin 0.10 \
  --interaction_cost 5.0 \
  --interaction_costs "0,3,5,8,10,12,15,20" \
  --resample_spacing 0.10 \
  --smooth_iterations 250 \
  --smooth_alpha 0.25 \
  --smooth_w_data 0.12 \
  --smooth_w_smooth 0.45 \
  --max_deviation 0.25 \
  --waypoint_spacing 0.15 \
  --out_dir outputs/exp3_soft_constraint_nav

echo ""
echo "Open result image:"
echo "  xdg-open outputs/exp3_soft_constraint_nav/exp3_decision_comparison.png"
echo ""
echo "Check selected fixed path:"
echo "  head -60 outputs/exp3_soft_constraint_nav/selected_path.yaml"
echo ""
echo "Check result json:"
echo "  cat outputs/exp3_soft_constraint_nav/exp3_soft_constraint_result.json"
echo ""
echo "Check cost sweep:"
echo "  cat outputs/exp3_soft_constraint_nav/exp3_cost_sweep.csv"
