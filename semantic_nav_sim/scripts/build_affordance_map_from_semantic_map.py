#!/usr/bin/env python3
import os
import re
import json
import argparse
from collections import Counter

import cv2
import numpy as np


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def parse_simple_map_yaml(yaml_path):
    """
    读取 ROS map 的 yaml 文件。

    需要读取：
      image      : 地图图片
      resolution : 地图分辨率
      origin     : 地图左下角在 map/world 坐标系中的位置
    """
    with open(yaml_path, "r") as f:
        text = f.read()

    image_match = re.search(r"image:\s*(.+)", text)
    resolution_match = re.search(r"resolution:\s*([0-9eE\.\+\-]+)", text)
    origin_match = re.search(r"origin:\s*\[([^\]]+)\]", text)

    if image_match is None:
        raise RuntimeError("Cannot find image field in map yaml.")
    if resolution_match is None:
        raise RuntimeError("Cannot find resolution field in map yaml.")
    if origin_match is None:
        raise RuntimeError("Cannot find origin field in map yaml.")

    image_name = image_match.group(1).strip()
    resolution = float(resolution_match.group(1))
    origin_values = [float(v.strip()) for v in origin_match.group(1).split(",")]

    yaml_dir = os.path.dirname(os.path.abspath(yaml_path))

    if os.path.isabs(image_name):
        image_path = image_name
    else:
        image_path = os.path.join(yaml_dir, image_name)

    return {
        "image_path": image_path,
        "resolution": resolution,
        "origin_x": origin_values[0],
        "origin_y": origin_values[1],
        "origin_yaw": origin_values[2]
    }


def get_affordance_for_label(label, rules):
    """
    根据语义类别返回 affordance。

    例如：
      ball -> movable
      chair -> default_affordance -> obstacle
    """
    label_rules = rules.get("labels", {})
    default_affordance = rules.get("default_affordance", "obstacle")
    return label_rules.get(label, default_affordance)


def class_color_bgr(class_name):
    """
    OpenCV 使用 BGR 颜色。

    free     : 不额外上色
    movable  : 橙色
    obstacle : 红色
    unknown  : 紫色
    """
    colors = {
        "free": (255, 255, 255),
        "movable": (0, 165, 255),
        "obstacle": (0, 0, 255),
        "unknown": (255, 0, 255)
    }
    return colors.get(class_name, (255, 0, 255))


def grid_row_to_image_row(row, height):
    """
    semantic_grid 的 row=0 对应地图 y 最小处，也就是图像底部。
    OpenCV 图像 row=0 在顶部。
    所以显示时需要上下翻转。
    """
    return height - 1 - row


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--semantic_dir",
        default="outputs/gazebo_fetch_2d_semantic_map_filtered",
        help="semantic map output directory"
    )

    parser.add_argument(
        "--map_yaml",
        default="/home/nsc/fetch_ws/maps/gazebo_fetch_rgbd/gazebo_fetch_z120.yaml",
        help="ROS map yaml"
    )

    parser.add_argument(
        "--rules",
        default="data/affordance_rules_soccer_only.json",
        help="affordance rule json"
    )

    parser.add_argument(
        "--out_dir",
        default="outputs/gazebo_fetch_affordance_map_soccer_only",
        help="output directory"
    )

    parser.add_argument(
        "--occupied_pixel_thresh",
        type=int,
        default=100,
        help="ROS map image pixel below this value is treated as occupied"
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.50,
        help="overlay transparency"
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    semantic_grid_path = os.path.join(args.semantic_dir, "semantic_grid.npy")
    object_id_grid_path = os.path.join(args.semantic_dir, "object_id_grid.npy")
    legend_path = os.path.join(args.semantic_dir, "semantic_label_legend.json")
    semantic_objects_path = os.path.join(args.semantic_dir, "semantic_objects_2d.json")

    semantic_grid = np.load(semantic_grid_path)
    object_id_grid = np.load(object_id_grid_path)
    legend = load_json(legend_path)
    rules = load_json(args.rules)

    semantic_objects = load_json(semantic_objects_path)

    id_to_label = {
        int(k): v
        for k, v in legend["id_to_label"].items()
    }

    meta = parse_simple_map_yaml(args.map_yaml)

    map_img = cv2.imread(meta["image_path"], cv2.IMREAD_GRAYSCALE)
    if map_img is None:
        raise RuntimeError(f"Failed to read map image: {meta['image_path']}")

    height, width = map_img.shape[:2]

    if semantic_grid.shape != (height, width):
        raise RuntimeError(
            f"semantic_grid shape {semantic_grid.shape} does not match map shape {(height, width)}"
        )

    class_values = rules["class_values"]
    cost_values = rules["cost_values"]

    free_value = class_values["free"]
    movable_value = class_values["movable"]
    obstacle_value = class_values["obstacle"]
    unknown_value = class_values["unknown"]

    affordance_class_grid = np.full(
        semantic_grid.shape,
        free_value,
        dtype=np.uint8
    )

    affordance_cost_grid = np.full(
        semantic_grid.shape,
        cost_values["free"],
        dtype=np.uint8
    )

    # ROS map 图片是图像坐标，需要 flipud 转成 grid 坐标。
    # 黑色像素代表原始地图障碍，先标成 obstacle。
    map_grid_img = np.flipud(map_img)
    base_obstacle_mask = map_grid_img < args.occupied_pixel_thresh

    affordance_class_grid[base_obstacle_mask] = obstacle_value
    affordance_cost_grid[base_obstacle_mask] = cost_values["obstacle"]

    label_affordance = {}
    label_cell_counts = Counter()

    # 再用 semantic_grid 覆盖物体区域。
    # 足球会从 obstacle 改成 movable；
    # 其他语义物体默认还是 obstacle。
    for label_id, label in id_to_label.items():
        if label_id == 0:
            continue

        mask = semantic_grid == label_id
        count = int(np.count_nonzero(mask))

        if count == 0:
            continue

        affordance = get_affordance_for_label(label, rules)

        label_affordance[label] = affordance
        label_cell_counts[label] = count

        if affordance == "free":
            class_value = free_value
            cost_value = cost_values["free"]
        elif affordance == "movable":
            class_value = movable_value
            cost_value = cost_values["movable"]
        elif affordance == "obstacle":
            class_value = obstacle_value
            cost_value = cost_values["obstacle"]
        else:
            class_value = unknown_value
            cost_value = cost_values["unknown"]

        affordance_class_grid[mask] = class_value
        affordance_cost_grid[mask] = cost_value

    # 给每个 object 也增加 affordance 字段
    affordance_objects = []

    for obj in semantic_objects:
        obj2 = dict(obj)
        label = obj2["label"]
        affordance = get_affordance_for_label(label, rules)

        obj2["affordance"] = affordance
        obj2["cost_value"] = cost_values.get(affordance, cost_values["unknown"])

        affordance_objects.append(obj2)

    # 保存数组
    np.save(
        os.path.join(args.out_dir, "affordance_class_grid.npy"),
        affordance_class_grid
    )

    np.save(
        os.path.join(args.out_dir, "affordance_cost_grid.npy"),
        affordance_cost_grid
    )

    np.save(
        os.path.join(args.out_dir, "object_id_grid.npy"),
        object_id_grid
    )

    with open(os.path.join(args.out_dir, "affordance_objects_2d.json"), "w") as f:
        json.dump(affordance_objects, f, indent=2)

    with open(os.path.join(args.out_dir, "affordance_rules_used.json"), "w") as f:
        json.dump(rules, f, indent=2)

    # 可视化 overlay
    base_bgr = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)
    overlay = base_bgr.copy()

    class_img = np.flipud(affordance_class_grid)

    value_to_name = {
        free_value: "free",
        movable_value: "movable",
        obstacle_value: "obstacle",
        unknown_value: "unknown"
    }

    for value, name in value_to_name.items():
        if name == "free":
            continue

        mask_img = class_img == value
        overlay[mask_img] = class_color_bgr(name)

    vis = cv2.addWeighted(
        overlay,
        args.alpha,
        base_bgr,
        1.0 - args.alpha,
        0
    )

    # 画 object bbox 和 affordance 标签
    for obj in affordance_objects:
        grid_bbox = obj["grid_bbox"]

        rmin = int(grid_bbox["row_min"])
        rmax = int(grid_bbox["row_max"])
        cmin = int(grid_bbox["col_min"])
        cmax = int(grid_bbox["col_max"])

        img_r1 = grid_row_to_image_row(rmin, height)
        img_r2 = grid_row_to_image_row(rmax, height)

        rr_min = min(img_r1, img_r2)
        rr_max = max(img_r1, img_r2)

        affordance = obj["affordance"]
        color = class_color_bgr(affordance)

        cv2.rectangle(
            vis,
            (cmin, rr_min),
            (cmax, rr_max),
            color,
            thickness=1
        )

        cv2.putText(
            vis,
            f"{obj['id']}:{obj['label']}:{affordance}",
            (cmin, max(12, rr_min - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            color,
            1,
            cv2.LINE_AA
        )

    cv2.imwrite(
        os.path.join(args.out_dir, "affordance_map_overlay.png"),
        vis
    )

    # costmap 可视化
    cost_img = np.flipud(affordance_cost_grid)
    cv2.imwrite(
        os.path.join(args.out_dir, "affordance_costmap.png"),
        cost_img
    )

    object_affordance_counts = Counter(
        obj["affordance"]
        for obj in affordance_objects
    )

    class_counts = Counter(affordance_class_grid.flatten().tolist())

    class_summary = {}
    cell_area = meta["resolution"] * meta["resolution"]

    for value, name in value_to_name.items():
        cells = int(class_counts.get(value, 0))
        class_summary[name] = {
            "class_value": int(value),
            "cost_value": int(cost_values[name]),
            "cells": cells,
            "area_m2": cells * cell_area
        }

    summary = {
        "semantic_dir": args.semantic_dir,
        "map_yaml": args.map_yaml,
        "rules": args.rules,
        "label_affordance": label_affordance,
        "label_cell_counts": dict(label_cell_counts),
        "num_affordance_objects": len(affordance_objects),
        "object_affordance_counts": dict(object_affordance_counts),
        "class_summary": class_summary,
        "outputs": {
            "affordance_class_grid": os.path.join(args.out_dir, "affordance_class_grid.npy"),
            "affordance_cost_grid": os.path.join(args.out_dir, "affordance_cost_grid.npy"),
            "affordance_objects_2d": os.path.join(args.out_dir, "affordance_objects_2d.json"),
            "affordance_map_overlay": os.path.join(args.out_dir, "affordance_map_overlay.png"),
            "affordance_costmap": os.path.join(args.out_dir, "affordance_costmap.png")
        }
    }

    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Done.")
    print("Semantic dir:", args.semantic_dir)
    print("Rules:", args.rules)
    print("Output dir:", args.out_dir)
    print("Label affordance:", label_affordance)
    print("Object affordance counts:", dict(object_affordance_counts))
    print("Class summary:")

    for name, item in class_summary.items():
        print(
            f"  {name:8s}: "
            f"cells={item['cells']:6d}, "
            f"area={item['area_m2']:.2f} m^2, "
            f"class={item['class_value']}, "
            f"cost={item['cost_value']}"
        )


if __name__ == "__main__":
    main()
