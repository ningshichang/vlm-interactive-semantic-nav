#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_exp1_overview.py

作用：
  整理实验一 open-vocabulary 2D VLMap 的查询结果。

输入：
  outputs/open_vocab_2d_vlmap_full/queries/<query>/
    query_<query>_goal.png
    query_<query>_clean_goal.png
    query_<query>_result.json

输出：
  exp1_query_overview.png
    彩色 heatmap 查询总览图

  exp1_query_clean_overview.png
    干净论文图总览图

  exp1_query_summary.json
    每个 query 的目标区域、goal、相似度、可达性统计
"""

import os
import cv2
import json
import numpy as np


def safe_name(text):
    return text.strip().lower().replace(" ", "_")


def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def add_label(img, label):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (255, 255, 255), -1)
    cv2.putText(
        out,
        label,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2,
        cv2.LINE_AA
    )
    return out


def make_grid(images, cols=2, pad=12):
    """
    把多张图片拼成网格。
    """
    if len(images) == 0:
        raise RuntimeError("No images to make grid.")

    h = max(img.shape[0] for img in images)
    w = max(img.shape[1] for img in images)

    resized = []
    for img in images:
        canvas = np.ones((h, w, 3), dtype=np.uint8) * 255
        canvas[:img.shape[0], :img.shape[1]] = img
        resized.append(canvas)

    rows = int(np.ceil(len(resized) / float(cols)))

    grid_h = rows * h + (rows + 1) * pad
    grid_w = cols * w + (cols + 1) * pad

    grid = np.ones((grid_h, grid_w, 3), dtype=np.uint8) * 255

    for i, img in enumerate(resized):
        r = i // cols
        c = i % cols

        y = pad + r * (h + pad)
        x = pad + c * (w + pad)

        grid[y:y+h, x:x+w] = img

    return grid


def main():
    vlmap_dir = "outputs/open_vocab_2d_vlmap_full"
    queries = ["doorway", "table", "chair", "soccer ball"]

    heatmap_images = []
    clean_images = []
    summary = {}

    for query in queries:
        q = safe_name(query)
        qdir = os.path.join(vlmap_dir, "queries", q)

        heatmap_path = os.path.join(qdir, f"query_{q}_goal.png")
        clean_path = os.path.join(qdir, f"query_{q}_clean_goal.png")
        result_path = os.path.join(qdir, f"query_{q}_result.json")

        if not os.path.exists(heatmap_path):
            print("Missing heatmap image:", heatmap_path)
            continue

        if not os.path.exists(clean_path):
            print("Missing clean image:", clean_path)
            continue

        heatmap = add_label(load_image(heatmap_path), f'Query: "{query}" heatmap')
        clean = add_label(load_image(clean_path), f'Query: "{query}" clean result')

        heatmap_images.append(heatmap)
        clean_images.append(clean)

        if os.path.exists(result_path):
            data = json.load(open(result_path, "r"))
            summary[query] = {
                "goal": data.get("goal", {}),
                "semantic_target": data.get("semantic_target", {}),
                "navigation_constraints": data.get("navigation_constraints", {})
            }

    heatmap_grid = make_grid(heatmap_images, cols=2, pad=12)
    clean_grid = make_grid(clean_images, cols=2, pad=12)

    heatmap_out = os.path.join(vlmap_dir, "exp1_query_overview.png")
    clean_out = os.path.join(vlmap_dir, "exp1_query_clean_overview.png")
    summary_out = os.path.join(vlmap_dir, "exp1_query_summary.json")

    cv2.imwrite(heatmap_out, heatmap_grid)
    cv2.imwrite(clean_out, clean_grid)

    with open(summary_out, "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved:", heatmap_out)
    print("Saved:", clean_out)
    print("Saved:", summary_out)


if __name__ == "__main__":
    main()
