#!/usr/bin/env python3
import os
import re
import json
import shutil
import argparse

import cv2
import numpy as np


def parse_map_yaml(yaml_path):
    with open(yaml_path, "r") as f:
        text = f.read()

    image_match = re.search(r"image:\s*(.+)", text)
    resolution_match = re.search(r"resolution:\s*([0-9eE\.\+\-]+)", text)

    if image_match is None or resolution_match is None:
        raise RuntimeError(f"Failed to parse map yaml: {yaml_path}")

    image_name = image_match.group(1).strip()
    resolution = float(resolution_match.group(1))

    yaml_dir = os.path.dirname(os.path.abspath(yaml_path))

    if os.path.isabs(image_name):
        image_path = image_name
    else:
        image_path = os.path.join(yaml_dir, image_name)

    return image_path, resolution


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--semantic_dir", required=True)
    parser.add_argument("--map_yaml", required=True)
    parser.add_argument("--out_dir", required=True)

    parser.add_argument("--grow_radius", type=float, default=0.35)
    parser.add_argument("--occupied_gray_threshold", type=int, default=100)
    parser.add_argument("--object_id", type=int, default=247)

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    semantic_grid = np.load(os.path.join(args.semantic_dir, "semantic_grid.npy"))
    object_id_grid = np.load(os.path.join(args.semantic_dir, "object_id_grid.npy"))

    with open(os.path.join(args.semantic_dir, "semantic_label_legend.json"), "r") as f:
        legend = json.load(f)

    label_to_id = legend["label_to_id"]

    if "ball" not in label_to_id:
        raise RuntimeError("No ball label in semantic_label_legend.json")

    ball_id = int(label_to_id["ball"])

    map_img_path, resolution = parse_map_yaml(args.map_yaml)
    map_img = cv2.imread(map_img_path, cv2.IMREAD_GRAYSCALE)

    if map_img is None:
        raise RuntimeError(f"Failed to read map image: {map_img_path}")

    if map_img.shape != semantic_grid.shape:
        raise RuntimeError(
            f"Shape mismatch: map_img={map_img.shape}, semantic_grid={semantic_grid.shape}"
        )

    # ------------------------------------------------------------
    # 关键修正：
    # map_img 是图像坐标：row=0 在上
    # semantic_grid 是地图栅格坐标：row=0 在下
    # 所以 occupancy mask 进入 semantic_grid 前必须上下翻转
    # ------------------------------------------------------------
    occupied_img = map_img < args.occupied_gray_threshold
    occupied_grid = np.flipud(occupied_img)

    ball_mask_grid = semantic_grid == ball_id

    if int(ball_mask_grid.sum()) == 0:
        raise RuntimeError("Ball mask is empty.")

    radius_cells = max(1, int(round(args.grow_radius / resolution)))
    kernel_size = radius_cells * 2 + 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    dilated_ball_grid = cv2.dilate(
        ball_mask_grid.astype(np.uint8),
        kernel,
        iterations=1
    ).astype(bool)

    # 只吸收足球附近的 occupied 栅格，不把大面积 free space 变成 ball
    grown_grid = dilated_ball_grid & occupied_grid

    patched_semantic = semantic_grid.copy()
    patched_object_id = object_id_grid.copy()

    patched_semantic[grown_grid] = ball_id
    patched_object_id[grown_grid] = args.object_id

    np.save(os.path.join(args.out_dir, "semantic_grid.npy"), patched_semantic)
    np.save(os.path.join(args.out_dir, "object_id_grid.npy"), patched_object_id)

    for name in [
        "semantic_label_legend.json",
        "semantic_objects_2d.json",
        "summary.json"
    ]:
        src = os.path.join(args.semantic_dir, name)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(args.out_dir, name))

    # ------------------------------------------------------------
    # 可视化时再从 semantic_grid 坐标翻回 image 坐标
    # ------------------------------------------------------------
    original_ball_img = np.flipud(ball_mask_grid)
    grown_img = np.flipud(grown_grid & (~ball_mask_grid))
    final_ball_img = np.flipud(patched_semantic == ball_id)

    vis = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)

    # 最终 ball 覆盖区域底色
    vis[final_ball_img] = (180, 80, 180)

    # 原始 ball 区域：紫色
    vis[original_ball_img] = (255, 0, 255)

    # 扩张出来的 occupied 区域：绿色
    vis[grown_img] = (0, 255, 0)

    out_img = os.path.join(args.out_dir, "semantic_map_overlay.png")
    cv2.imwrite(out_img, vis)

    patch_summary = {
        "input_semantic_dir": args.semantic_dir,
        "map_yaml": args.map_yaml,
        "out_dir": args.out_dir,
        "ball_id": ball_id,
        "object_id": args.object_id,
        "grow_radius_m": args.grow_radius,
        "grow_radius_cells": radius_cells,
        "original_ball_cells": int(ball_mask_grid.sum()),
        "grown_occupied_cells": int(grown_grid.sum()),
        "final_ball_cells": int((patched_semantic == ball_id).sum()),
        "note": "Fixed y-axis flip between ROS grid coordinates and image coordinates. Purple=original ball, green=grown occupied cells."
    }

    with open(os.path.join(args.out_dir, "grow_ball_summary.json"), "w") as f:
        json.dump(patch_summary, f, indent=2)

    print("Done.")
    print("Input semantic dir:", args.semantic_dir)
    print("Output dir:", args.out_dir)
    print("Resolution:", resolution)
    print("Grow radius:", args.grow_radius, "m")
    print("Grow radius cells:", radius_cells)
    print("Original ball cells:", int(ball_mask_grid.sum()))
    print("Grown occupied cells:", int(grown_grid.sum()))
    print("Final ball cells:", int((patched_semantic == ball_id).sum()))
    print("Saved overlay:", out_img)


if __name__ == "__main__":
    main()
