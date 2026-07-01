#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
save_exp3_navigation_trajectory_plot.py

作用：
  将实验三固定路径执行结果保存成导航轨迹图。

显示内容：
  1. ROS occupancy map 背景
  2. selected planned path
  3. Gazebo 实际执行轨迹
  4. START / GOAL
  5. interaction low-speed waypoints
  6. normal-speed waypoints

输入：
  selected_path_with_speed.yaml
  fixed_path_execution_log.csv
  map yaml

输出：
  exp3_navigation_trajectory_plot.png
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

    if os.path.isabs(image_name):
        image_path = image_name
    else:
        image_path = os.path.join(yaml_dir, image_name)

    return image_path, resolution, float(origin[0]), float(origin[1])


def xy_to_grid(x, y, resolution, origin_x, origin_y):
    c = int(math.floor((x - origin_x) / resolution))
    r = int(math.floor((y - origin_y) / resolution))
    return r, c


def rc_to_img_xy(r, c, map_h):
    return int(c), int(map_h - 1 - r)


def xy_to_img_xy(x, y, resolution, origin_x, origin_y, map_h):
    r, c = xy_to_grid(x, y, resolution, origin_x, origin_y)
    return rc_to_img_xy(r, c, map_h)


def load_selected_path(path_yaml):
    data = yaml.safe_load(open(path_yaml, "r"))

    waypoints = []
    for wp in data["waypoints"]:
        waypoints.append({
            "x": float(wp["x"]),
            "y": float(wp["y"]),
            "target_speed": float(wp.get("target_speed", 0.0)),
            "speed_zone": str(wp.get("speed_zone", "unknown"))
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
                    "tracking_error": float(row.get("tracking_error", 0.0)),
                    "speed_zone": row.get("speed_zone", "unknown"),
                    "status": row.get("status", "unknown")
                })
            except Exception:
                continue

    return points


def draw_polyline_xy(img, points, resolution, origin_x, origin_y, color, thickness):
    if len(points) < 2:
        return

    h = img.shape[0]

    for a, b in zip(points[:-1], points[1:]):
        p1 = xy_to_img_xy(a["x"], a["y"], resolution, origin_x, origin_y, h)
        p2 = xy_to_img_xy(b["x"], b["y"], resolution, origin_x, origin_y, h)

        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def draw_waypoints_by_zone(img, waypoints, resolution, origin_x, origin_y):
    h = img.shape[0]

    for wp in waypoints:
        p = xy_to_img_xy(wp["x"], wp["y"], resolution, origin_x, origin_y, h)

        if wp["speed_zone"] == "interaction_low_speed_zone":
            color = (0, 165, 255)   # orange
            radius = 3
        else:
            color = (0, 255, 0)     # green
            radius = 2

        cv2.circle(img, p, radius, color, -1)


def put_text(img, text, org, scale=0.55, color=(0, 0, 255), thickness=2):
    cv2.putText(
        img,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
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
        default="outputs/exp3_path_centered_corridor/fixed_path_execution_log.csv"
    )

    parser.add_argument(
        "--out_png",
        default="outputs/exp3_path_centered_corridor/exp3_navigation_trajectory_plot.png"
    )

    args = parser.parse_args()

    if not os.path.exists(args.selected_path):
        raise RuntimeError("selected_path not found: " + args.selected_path)

    if not os.path.exists(args.execution_log):
        raise RuntimeError("execution_log not found: " + args.execution_log)

    image_path, resolution, origin_x, origin_y = load_map_yaml(args.map_yaml)

    map_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if map_img is None:
        raise RuntimeError("failed to read map image: " + image_path)

    # 背景转成 BGR
    canvas = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)

    path_data, waypoints = load_selected_path(args.selected_path)
    exec_points = load_execution_log(args.execution_log)

    selected_strategy = path_data.get("selected_strategy", "unknown")

    # 规划路径：蓝色
    draw_polyline_xy(
        canvas,
        waypoints,
        resolution,
        origin_x,
        origin_y,
        color=(255, 0, 0),
        thickness=2
    )

    # 实际执行轨迹：红色
    draw_polyline_xy(
        canvas,
        exec_points,
        resolution,
        origin_x,
        origin_y,
        color=(0, 0, 255),
        thickness=2
    )

    # waypoint speed zone 点
    draw_waypoints_by_zone(
        canvas,
        waypoints,
        resolution,
        origin_x,
        origin_y
    )

    # START / GOAL
    if len(waypoints) > 0:
        start = waypoints[0]
        goal = waypoints[-1]

        ps = xy_to_img_xy(start["x"], start["y"], resolution, origin_x, origin_y, canvas.shape[0])
        pg = xy_to_img_xy(goal["x"], goal["y"], resolution, origin_x, origin_y, canvas.shape[0])

        cv2.circle(canvas, ps, 7, (0, 255, 255), -1)
        put_text(canvas, "START", (ps[0] + 8, ps[1] - 8), color=(0, 255, 255))

        cv2.circle(canvas, pg, 7, (0, 255, 0), -1)
        put_text(canvas, "GOAL", (pg[0] + 8, pg[1] - 8), color=(0, 255, 0))

    # 标题和图例
    put_text(
        canvas,
        f"Exp3 fixed-path execution trajectory | selected: {selected_strategy}",
        (10, 25),
        scale=0.58,
        color=(0, 0, 255),
        thickness=2
    )

    put_text(
        canvas,
        "Blue=planned path, Red=executed trajectory, Orange=interaction low-speed waypoints, Green=normal waypoints",
        (10, canvas.shape[0] - 10),
        scale=0.42,
        color=(0, 0, 255),
        thickness=1
    )

    os.makedirs(os.path.dirname(args.out_png), exist_ok=True)
    cv2.imwrite(args.out_png, canvas)

    print("Saved navigation trajectory plot:")
    print(args.out_png)
    print("")
    print("Selected strategy:", selected_strategy)
    print("Waypoints:", len(waypoints))
    print("Execution samples:", len(exec_points))


if __name__ == "__main__":
    main()
