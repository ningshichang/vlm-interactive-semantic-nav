#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate conceptgraph

echo "========== Check environment =========="
python3 open_vocab_2d_vlmap.py check

echo "========== Build test20 Open-Vocabulary 2D VLMap =========="
python3 open_vocab_2d_vlmap.py build \
  --out_dir outputs/open_vocab_2d_vlmap_test20 \
  --frame_stride 20 \
  --max_frames 20 \
  --crop_sizes 160,224 \
  --crop_stride 112 \
  --sample_step 12 \
  --batch_size 32

echo "========== Query test20 VLMap =========="
python3 open_vocab_2d_vlmap.py batch-query \
  --vlmap_dir outputs/open_vocab_2d_vlmap_test20 \
  --queries "doorway" "sofa" "table"

echo "========== Done =========="
echo ""
echo "Open coverage:"
echo "  xdg-open outputs/open_vocab_2d_vlmap_test20/coverage_overlay.png"
echo ""
echo "Open query results:"
echo "  xdg-open outputs/open_vocab_2d_vlmap_test20/queries/doorway/query_doorway_goal.png"
echo "  xdg-open outputs/open_vocab_2d_vlmap_test20/queries/sofa/query_sofa_goal.png"
echo "  xdg-open outputs/open_vocab_2d_vlmap_test20/queries/table/query_table_goal.png"
