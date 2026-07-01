#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
export_exp1_results.py

作用：
  整理实验一 Feature-based Open-Vocabulary 2D VLMap 的最终结果。

实验一核心目标：
  构建一次二维开放词汇特征地图，然后输入不同语言目标，
  在同一张地图中检索不同语义区域，并生成对应导航目标点。

本脚本会：
  1. 只保留 doorway / table / chair / soccer ball 四个 query。
  2. 复制 coverage 图、query heatmap 图、clean goal 图。
  3. 汇总每个 query 的目标区域、goal 坐标、相似度、可达性。
  4. 生成 CSV 和 Markdown，方便论文记录。
"""

import os
import csv
import json
import shutil
from pathlib import Path


QUERIES = [
    ("doorway", "doorway"),
    ("table", "table"),
    ("chair", "chair"),
    ("soccer ball", "soccer_ball"),
]


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def copy_if_exists(src, dst):
    if os.path.exists(src):
        ensure_dir(os.path.dirname(dst))
        shutil.copy2(src, dst)
        print("Copied:", dst)
        return True
    else:
        print("Missing:", src)
        return False


def main():
    vlmap_dir = Path("outputs/open_vocab_2d_vlmap_full")
    out_dir = Path("paper_results_exp1")

    ensure_dir(out_dir)
    ensure_dir(out_dir / "figures")
    ensure_dir(out_dir / "figures" / "queries")
    ensure_dir(out_dir / "tables")

    metadata_path = vlmap_dir / "metadata.json"

    if not metadata_path.exists():
        raise RuntimeError(f"metadata.json not found: {metadata_path}")

    metadata = json.load(open(metadata_path, "r"))

    # 复制建图结果图
    copy_if_exists(
        vlmap_dir / "coverage_overlay.png",
        out_dir / "figures" / "fig_exp1_feature_coverage.png"
    )

    copy_if_exists(
        vlmap_dir / "exp1_query_overview.png",
        out_dir / "figures" / "fig_exp1_query_heatmap_overview.png"
    )

    copy_if_exists(
        vlmap_dir / "exp1_query_clean_overview.png",
        out_dir / "figures" / "fig_exp1_query_clean_overview.png"
    )

    # 汇总 query 结果
    rows = []

    for query_text, qname in QUERIES:
        qdir = vlmap_dir / "queries" / qname

        result_path = qdir / f"query_{qname}_result.json"
        heatmap_png = qdir / f"query_{qname}_goal.png"
        clean_png = qdir / f"query_{qname}_clean_goal.png"

        copy_if_exists(
            heatmap_png,
            out_dir / "figures" / "queries" / f"{qname}_heatmap_goal.png"
        )

        copy_if_exists(
            clean_png,
            out_dir / "figures" / "queries" / f"{qname}_clean_goal.png"
        )

        if not result_path.exists():
            print("Missing result json:", result_path)
            continue

        data = json.load(open(result_path, "r"))

        goal = data.get("goal", {})
        target = data.get("semantic_target", {})
        nav = data.get("navigation_constraints", {})

        rows.append({
            "query": query_text,
            "target_x": target.get("target_xy", [None, None])[0],
            "target_y": target.get("target_xy", [None, None])[1],
            "goal_x": goal.get("x", None),
            "goal_y": goal.get("y", None),
            "goal_yaw": goal.get("yaw", None),
            "component_area_cells": target.get("component_area_cells", None),
            "mean_similarity": target.get("mean_similarity", None),
            "max_similarity": target.get("max_similarity", None),
            "reachable_from_start": nav.get("reachable_from_start", None),
            "path_length_cells": nav.get("path_length_cells", None),
            "safety_margin_m": nav.get("safety_margin_m", None),
            "min_goal_dist_m": nav.get("min_goal_dist_m", None),
            "max_goal_dist_m": nav.get("max_goal_dist_m", None)
        })

    # 写 CSV 表格
    csv_path = out_dir / "tables" / "exp1_query_results.csv"

    fieldnames = [
        "query",
        "target_x",
        "target_y",
        "goal_x",
        "goal_y",
        "goal_yaw",
        "component_area_cells",
        "mean_similarity",
        "max_similarity",
        "reachable_from_start",
        "path_length_cells",
        "safety_margin_m",
        "min_goal_dist_m",
        "max_goal_dist_m"
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print("Saved table:", csv_path)

    # 写 Markdown 实验说明
    md_path = out_dir / "README_exp1_results.md"

    with open(md_path, "w") as f:
        f.write("# Experiment 1: Feature-based Open-Vocabulary 2D VLMap\n\n")

        f.write("## Purpose\n\n")
        f.write(
            "This experiment builds a 2D open-vocabulary feature map from RGB-D observations and camera poses. "
            "After building the map once, different language queries are used to retrieve semantic regions "
            "from the same feature map and generate navigation goal points near the queried regions.\n\n"
        )

        f.write("## Map construction\n\n")
        f.write("The map is represented by:\n\n")
        f.write("- `vlmap_2d_features.npy`: H x W x D CLIP visual-language feature grid.\n")
        f.write("- `vlmap_2d_weights.npy`: H x W observation weight map.\n")
        f.write("- `coverage_overlay.png`: visual coverage of fused features.\n\n")

        f.write("## Metadata\n\n")
        f.write(f"- CLIP model: `{metadata.get('clip_model')}`\n")
        f.write(f"- Feature dimension: `{metadata.get('feature_dim')}`\n")
        f.write(f"- Frames used: `{metadata.get('frames_used')}`\n")
        f.write(f"- Frame stride: `{metadata.get('frame_stride')}`\n")
        f.write(f"- Map shape H,W: `{metadata.get('map_shape_hw')}`\n")
        f.write(f"- Resolution: `{metadata.get('resolution')}` m/cell\n")
        f.write(f"- Observed cells: `{metadata.get('observed_cells')}`\n")
        f.write(f"- Observed cell ratio: `{metadata.get('observed_cell_ratio')}`\n\n")

        f.write("## Queries\n\n")
        f.write("The following queries were evaluated from the same feature map:\n\n")
        for query_text, _ in QUERIES:
            f.write(f"- `{query_text}`\n")

        f.write("\n## Output figures\n\n")
        f.write("- `figures/fig_exp1_feature_coverage.png`: feature coverage map.\n")
        f.write("- `figures/fig_exp1_query_heatmap_overview.png`: query-specific similarity heatmaps.\n")
        f.write("- `figures/fig_exp1_query_clean_overview.png`: clean query results with selected semantic regions and goals.\n")
        f.write("- `figures/queries/*_clean_goal.png`: individual clean results.\n")
        f.write("- `tables/exp1_query_results.csv`: numerical summary of retrieved regions and generated goals.\n\n")

        f.write("## Interpretation\n\n")
        f.write(
            "The colored heatmap figures show query-specific CLIP similarity over the 2D feature map. "
            "The clean figures show the final selected semantic component and the generated goal point. "
            "The goal is constrained to be in free space, at a safe distance from obstacles, and near the retrieved semantic region.\n"
        )

    print("Saved README:", md_path)

    # 复制 metadata
    copy_if_exists(
        metadata_path,
        out_dir / "metadata.json"
    )

    print("")
    print("Done.")
    print("Final result directory:", out_dir)


if __name__ == "__main__":
    main()
