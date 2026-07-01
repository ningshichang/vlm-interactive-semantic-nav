#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate conceptgraph

python3 exp3_path_centered_corridor_planner.py \
  --map_yaml ../outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml \
  --movable_mask ../exp2_simple_affordance_ws/outputs/exp2_simple_soccer_movable_astar/soccer_ball_movable_mask.npy \
  --poses_yaml /home/nsc/fetch_ws/src/fetch_semantic_nav/config/soccer_start_goal_poses.yaml \
  --fallback_goal_yaml ../exp1_open_vocab_vlmap_ws/outputs/open_vocab_2d_vlmap_full/queries/doorway/selected_goal_doorway.yaml \
  --interaction_cost 5.0 \
  --interaction_costs "0,3,5,8,10,12,15,20" \
  --interaction_zone_radius 0.80 \
  --normal_desired_clearance 0.40 \
  --interaction_desired_clearance 0.10 \
  --clearance_weight 10.0 \
  --shortcut_cost_ratio 1.03 \
  --resample_spacing 0.10 \
  --smooth_iterations 250 \
  --smooth_alpha 0.25 \
  --smooth_w_data 0.12 \
  --smooth_w_smooth 0.45 \
  --max_deviation 0.20 \
  --smooth_allow_cost_increase_ratio 1.02 \
  --normal_corridor_radius 0.25 \
  --interaction_corridor_radius 0.12 \
  --normal_speed 0.20 \
  --interaction_speed 0.07 \
  --waypoint_spacing 0.15 \
  --out_dir outputs/exp3_path_centered_corridor

echo ""
echo "Open result image:"
echo "  xdg-open outputs/exp3_path_centered_corridor/exp3_path_centered_corridor_comparison.png"
echo ""
echo "Check selected fixed path:"
echo "  head -120 outputs/exp3_path_centered_corridor/selected_path_with_speed.yaml"
echo ""
echo "Check result json:"
echo "  cat outputs/exp3_path_centered_corridor/exp3_path_centered_corridor_result.json"
echo ""
echo "Check cost sweep:"
echo "  cat outputs/exp3_path_centered_corridor/exp3_cost_sweep.csv"
