#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
export_exp1_midterm_materials.py

用途：
  整理实验一中期答辩 PPT 材料。

输入：
  exp1_ppt_materials_regenerated/
    figures/
      fig_exp1_clean_overview_regenerated.png
      fig_exp1_heatmap_overview_regenerated.png
    exp1_regenerated_summary.json

  outputs/open_vocab_2d_vlmap_full/metadata.json

输出：
  ../ppt_midterm_materials/exp1/
    figures/
    tables/
    README_exp1_for_ppt.md
"""

import csv
import json
import shutil
from pathlib import Path


def safe_copy(src, dst):
    src = Path(src)
    dst = Path(dst)
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    print("[WARN] missing:", src)
    return False


def main():
    src_dir = Path("exp1_ppt_materials_regenerated")
    fig_dir = src_dir / "figures"
    summary_json = src_dir / "exp1_regenerated_summary.json"

    metadata_json = Path("outputs/open_vocab_2d_vlmap_full/metadata.json")

    out_dir = Path("../ppt_midterm_materials/exp1")
    out_fig = out_dir / "figures"
    out_tables = out_dir / "tables"

    out_fig.mkdir(parents=True, exist_ok=True)
    out_tables.mkdir(parents=True, exist_ok=True)

    safe_copy(
        fig_dir / "fig_exp1_clean_overview_regenerated.png",
        out_fig / "fig_exp1_clean_overview_regenerated.png"
    )

    safe_copy(
        fig_dir / "fig_exp1_heatmap_overview_regenerated.png",
        out_fig / "fig_exp1_heatmap_overview_regenerated.png"
    )

    summary = {}
    if summary_json.exists():
        summary = json.load(open(summary_json, "r"))

    metadata = {}
    if metadata_json.exists():
        metadata = json.load(open(metadata_json, "r"))

    # 生成 query 结果表
    csv_path = out_tables / "exp1_query_summary_for_ppt.csv"

    with open(csv_path, "w", newline="") as f:
        fieldnames = [
            "query",
            "path_success",
            "path_cells",
            "goal_x",
            "goal_y",
            "component_area",
            "selection"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        queries = summary.get("queries", {})
        for query, info in queries.items():
            goal_xy = info.get("goal_xy")
            target_info = info.get("target_info") or {}

            writer.writerow({
                "query": query,
                "path_success": info.get("path_success"),
                "path_cells": info.get("path_cells"),
                "goal_x": None if goal_xy is None else goal_xy[0],
                "goal_y": None if goal_xy is None else goal_xy[1],
                "component_area": target_info.get("component_area"),
                "selection": target_info.get("selection")
            })

    # 生成 PPT 说明文档
    readme_path = out_dir / "README_exp1_for_ppt.md"

    with open(readme_path, "w") as f:
        f.write("# 实验一：开放词汇二维语义地图与文本查询导航\n\n")

        f.write("## 实验目的\n\n")
        f.write("实验一用于验证系统能否基于 RGB-D 图像、相机位姿和二维占据地图构建开放词汇二维语义地图，并根据不同自然语言文本查询生成对应的语义响应区域和导航目标点。\n\n")

        f.write("## 方法概述\n\n")
        f.write("系统首先将 RGB-D 图像中的局部图像 patch 通过 CLIP 视觉编码器转换为视觉语言特征，然后根据深度图和相机位姿将这些特征投影并融合到二维栅格地图中。最终得到的地图不是固定类别标签地图，而是一个 H×W×D 的二维视觉语言特征地图。查询阶段，将输入文本通过 CLIP 文本编码器转换为文本特征，并与地图中每个栅格的视觉特征计算相似度，从而生成 query-specific heatmap。\n\n")

        f.write("## 图 1：Heatmap overview 说明\n\n")
        f.write("Heatmap 图展示了不同文本 query 在同一张二维开放词汇语义地图上的相似度响应。颜色从蓝色、绿色、黄色到红色表示文本与地图栅格视觉语言特征的相似度逐渐增强。可以看到，输入 doorway、table、chair 和 soccer ball 时，地图响应区域会随文本目标发生变化，说明该地图支持开放词汇语义检索。\n\n")

        f.write("## 图 2：Clean result overview 说明\n\n")
        f.write("Clean result 图展示了文本查询后的目标区域和导航可达性验证结果。黄色区域表示根据文本 query 选出的目标语义区域，绿色 GOAL 表示在目标区域附近自动生成的导航目标点，蓝色路径表示从机器人起点 START 到目标点的 A* 可达性验证路径。该结果说明，同一张二维语义地图可以根据不同文本目标生成不同导航目标。\n\n")

        f.write("## 地图构建统计\n\n")
        if metadata:
            f.write(f"- Feature map 类型：{metadata.get('type')}\n")
            f.write(f"- CLIP 模型：{metadata.get('clip_model')}\n")
            f.write(f"- 地图尺寸 H×W：{metadata.get('map_shape_hw')}\n")
            f.write(f"- Feature 维度：{metadata.get('feature_dim')}\n")
            f.write(f"- 使用帧数：{metadata.get('frames_used')} / {metadata.get('frames_total')}\n")
            f.write(f"- 已观测栅格数：{metadata.get('observed_cells')}\n")
            f.write(f"- 已观测比例：{metadata.get('observed_cell_ratio')}\n")
            f.write(f"- 分辨率：{metadata.get('resolution')} m/cell\n")
        else:
            f.write("metadata.json 未找到。\n")

        f.write("\n## PPT 建议表达\n\n")
        f.write("实验一已经完成开放词汇二维语义地图构建，并验证了同一张地图可以响应多个不同文本目标，包括 doorway、table、chair 和 soccer ball。该实验为后续实验二的 affordance 标注和实验三的软约束交互导航提供语义地图基础。\n")

    print("Done.")
    print("Exported to:", out_dir)
    print("")
    print("Check files:")
    print("  tree ../ppt_midterm_materials/exp1 -L 3")
    print("  cat ../ppt_midterm_materials/exp1/tables/exp1_query_summary_for_ppt.csv")
    print("  cat ../ppt_midterm_materials/exp1/README_exp1_for_ppt.md")


if __name__ == "__main__":
    main()
