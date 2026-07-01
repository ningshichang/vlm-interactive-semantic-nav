#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate conceptgraph

echo "========== Build full open-vocabulary 2D VLMap =========="

python3 open_vocab_2d_vlmap.py build \
  --out_dir outputs/open_vocab_2d_vlmap_full \
  --frame_stride 10 \
  --crop_sizes 112,160,224 \
  --crop_stride 96 \
  --sample_step 10 \
  --batch_size 32

echo "========== Batch query from the same feature map =========="

python3 open_vocab_2d_vlmap.py batch-query \
  --vlmap_dir outputs/open_vocab_2d_vlmap_full \
  --queries "doorway" "sofa" "table" "chair" "cabinet" "soccer ball" \
  --min_weight 1.0 \
  --top_percent 1.5 \
  --safety_margin 0.20 \
  --min_goal_dist 0.35 \
  --max_goal_dist 1.30

echo "========== Done =========="
echo ""
echo "Coverage:"
echo "  xdg-open outputs/open_vocab_2d_vlmap_full/coverage_overlay.png"
echo ""
echo "Query results:"
echo "  xdg-open outputs/open_vocab_2d_vlmap_full/queries/doorway/query_doorway_goal.png"
echo "  xdg-open outputs/open_vocab_2d_vlmap_full/queries/sofa/query_sofa_goal.png"
echo "  xdg-open outputs/open_vocab_2d_vlmap_full/queries/table/query_table_goal.png"
echo "  xdg-open outputs/open_vocab_2d_vlmap_full/queries/chair/query_chair_goal.png"
echo "  xdg-open outputs/open_vocab_2d_vlmap_full/queries/cabinet/query_cabinet_goal.png"
echo "  xdg-open outputs/open_vocab_2d_vlmap_full/queries/soccer_ball/query_soccer_ball_goal.png"
