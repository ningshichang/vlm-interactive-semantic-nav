#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
save_exp3_navigation_trajectory_plot_clean.py

生成实验三 clean 版导航轨迹图。

特点：
  1. 高分辨率输出。
  2. 不显示顶部红色标题。
  3. 不显示底部红色图例。
  4. 显示 planned path、executed trajectory。
  5. 显示 movable soccer ball 区域和 interaction zone。
  6. 显示 path-centered safety corridor。
"""

import os
import cv2
import csv
import yaml
import math
import argparse
import numpy as np


def load_map_yaml(map_yaml):
    data = yaml.safe_load(open(map_yaml, "r"))
    image_name = data["image"]
    resolution = float(data["resolution"])
    origin = data["origin"]

    yaml_dir = os.path.dirname(os.path.abspath(map_yaml))
    image_path = image_name if os.path.isabs(image_name) else os.path.join(yaml_dir, image_name)

    return image_path, resolution, float(origin[0]), float(origin[1])


def xy_to_grid(x, y, resolution, origin_x, origin_y):
    c = int(math.floor((x - origin_x) / resolution))
    r = int(math.floor((y - origin_y) / resolution))
    return r, c


def rc_to_img_xy(r, c, map_h, scale):
    return int(c * scale), int((map_h - 1 - r) * scale)


def xy_to_img_xy(x, y, resolution, origin_x, origin_y, map_h, scale):
    r, c = xy_to_grid(x, y, resolution, origin_x, origin_y)
    return rc_to_img_xy(r, c, map_h, scale)


def load_selected_path(path_yaml):
    data = yaml.safe_load(open(path_yaml, "r"))
    waypoints = []

    for wp in data["waypoints"]:
        waypoints.append({
            "x": float(wp["x"]),
            "y": float(wp["y"]),
            "target_speed": float(wp.get("target_speed", 0.0)),
            "speed_zone": str(wp.get("speed_zone", "unknown")),
            "corridor_radius_m": float(wp.get("corridor_radius_m", 0.0))
        })

    return data, waypoints


def load_execution_log(log_csv):
    points = []

    with open(log_csv, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                points.append({
                    "x": float(row["x"]),
                    "y": float(row["y"]),
                    "speed_zone": row.get("speed_zone", "unknown"),
                    "status": row.get("status", "unknown")
                })
            except Exception:
                continue

    return points


def draw_polyline_xy(img, points, resolution, origin_x, origin_y, color, thickness, scale):
    if len(points) < 2:
        return

    map_h = img.shape[0] // scale

    for a, b in zip(points[:-1], points[1:]):
        p1 = xy_to_img_xy(a["x"], a["y"], resolution, origin_x, origin_y, map_h, scale)
        p2 = xy_to_img_xy(b["x"], b["y"], resolution, origin_x, origin_y, map_h, scale)
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def overlay_mask(img, mask_grid, color, alpha, scale):
    """
    mask_grid 是 grid 坐标，显示到图像上需要上下翻转并放大。
    """
    mask_img = np.flipud(mask_grid.astype(np.uint8)) * 255
    mask_img = cv2.resize(mask_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    mask_bool = mask_img > 0

    colored = np.zeros_like(img)
    colored[:, :] = color

    img[mask_bool] = cv2.addWeighted(
        img[mask_bool],
        1.0 - alpha,
        colored[mask_bool],
        alpha,
        0
    )


def draw_start_goal(img, waypoints, resolution, origin_x, origin_y, scale):
    if len(waypoints) < 2:
        return

    map_h = img.shape[0] // scale

    start = waypoints[0]
    goal = waypoints[-1]

    ps = xy_to_img_xy(start["x"], start["y"], resolution, origin_x, origin_y, map_h, scale)
    pg = xy_to_img_xy(goal["x"], goal["y"], resolution, origin_x, origin_y, map_h, scale)

    cv2.circle(img, ps, 8 * scale // 2, (0, 255, 255), -1)
    cv2.putText(
        img,
        "START",
        (ps[0] + 8 * scale, ps[1] - 8 * scale),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45 * scale,
        (0, 180, 180),
        max(1, scale),
        cv2.LINE_AA
    )

    cv2.circle(img, pg, 8 * scale // 2, (0, 255, 0), -1)
    cv2.putText(
        img,
        "GOAL",
        (pg[0] + 8 * scale, pg[1] - 8 * scale),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45 * scale,
        (0, 150, 0),
        max(1, scale),
        cv2.LINE_AA
    )


def draw_movable_label(img, movable_mask, scale):
    """
    在 movable soccer ball 区域附近标注一个小的 MOVABLE，不放大标题。
    """
    ys, xs = np.where(np.flipud(movable_mask.astype(bool)))
    if len(xs) == 0:
        return

    cx = int(np.mean(xs) * scale)
    cy = int(np.mean(ys) * scale)

    cv2.circle(img, (cx, cy), 9 * scale // 2, (0, 80, 255), 2 * scale)

    cv2.putText(
        img,
        "movable",
        (cx + 10 * scale, cy - 5 * scale),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34 * scale,
        (0, 80, 255),
        max(1, scale),
        cv2.LINE_AA
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--map_yaml",
        default="../outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml"
    )

    parser.add_argument(
        "--selected_path",
        default="outputs/exp3_path_centered_corridor/selected_path_with_speed.yaml"
    )

    parser.add_argument(
        "--execution_log",
        default="outputs/exp3_path_centered_corridor/fixed_path_execution_log_cost15_detour.csv"
    )

    parser.add_argument(
        "--movable_mask",
        default="../exp2_simple_affordance_ws/outputs/exp2_simple_soccer_movable_astar/soccer_ball_movable_mask.npy"
    )

    parser.add_argument(
        "--interaction_zone_mask",
        default="outputs/exp3_path_centered_corridor/interaction_zone_mask.npy"
    )

    parser.add_argument(
        "--corridor_mask",
        default="outputs/exp3_path_centered_corridor/selected_path_centered_corridor_mask.npy"
    )

    parser.add_argument(
        "--out_png",
        default="outputs/exp3_path_centered_corridor/exp3_navigation_trajectory_clean_cost15_detour.png"
    )

    parser.add_argument("--scale", type=int, default=4)

    args = parser.parse_args()

    for p in [args.selected_path, args.execution_log, args.movable_mask]:
        if not os.path.exists(p):
            raise RuntimeError("File not found: " + p)

    image_path, resolution, origin_x, origin_y = load_map_yaml(args.map_yaml)

    map_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if map_img is None:
        raise RuntimeError("Failed to read map image: " + image_path)

    scale = int(args.scale)

    # 放大地图，使用 nearest 保持栅格清楚
    map_big = cv2.resize(map_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    canvas = cv2.cvtColor(map_big, cv2.COLOR_GRAY2BGR)

    path_data, waypoints = load_selected_path(args.selected_path)
    exec_points = load_execution_log(args.execution_log)

    movable_mask = np.load(args.movable_mask).astype(bool)

    interaction_zone = None
    if os.path.exists(args.interaction_zone_mask):
        interaction_zone = np.load(args.interaction_zone_mask).astype(bool)

    corridor_mask = None
    if os.path.exists(args.corridor_mask):
        corridor_mask = np.load(args.corridor_mask).astype(bool)

    # 先画 path-centered corridor，绿色半透明
    if corridor_mask is not None:
        overlay_mask(canvas, corridor_mask, (0, 180, 0), 0.22, scale)

    # 再画 interaction zone，浅橙色半透明
    if interaction_zone is not None:
        overlay_mask(canvas, interaction_zone, (0, 220, 255), 0.18, scale)

    # 再画 movable soccer ball，橙色更明显
    overlay_mask(canvas, movable_mask, (0, 90, 255), 0.85, scale)

    # planned path：蓝色
    draw_polyline_xy(
        canvas,
        waypoints,
        resolution,
        origin_x,
        origin_y,
        color=(255, 0, 0),
        thickness=2 * scale,
        scale=scale
    )

    # executed trajectory：红色
    draw_polyline_xy(
        canvas,
        exec_points,
        resolution,
        origin_x,
        origin_y,
        color=(0, 0, 255),
        thickness=2 * scale,
        scale=scale
    )

    draw_start_goal(canvas, waypoints, resolution, origin_x, origin_y, scale)
    draw_movable_label(canvas, movable_mask, scale)

    os.makedirs(os.path.dirname(args.out_png), exist_ok=True)
    cv2.imwrite(args.out_png, canvas)

    print("Saved clean navigation trajectory plot:")
    print(args.out_png)
    print("selected_strategy:", path_data.get("selected_strategy", "unknown"))
    print("waypoints:", len(waypoints))
    print("execution samples:", len(exec_points))


if __name__ == "__main__":
    main()
