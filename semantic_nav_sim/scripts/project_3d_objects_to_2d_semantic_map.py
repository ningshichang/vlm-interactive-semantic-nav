#!/usr/bin/env python3
import os
import re
import json
import argparse
from collections import defaultdict

import cv2
import numpy as np


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def parse_simple_map_yaml(yaml_path):
    """
    读取 ROS map 的 yaml 文件。

    需要的信息：
      image      : 地图图片路径
      resolution : 每个栅格多少米
      origin     : 地图左下角在 world/map 坐标系里的位置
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
        "origin_yaw": origin_values[2],
    }


def world_to_grid(x, y, origin_x, origin_y, resolution):
    """
    world/map 坐标转 grid 坐标。

    注意：
    ROS map 的 origin 是地图左下角。
    grid row=0 表示 y 最小的位置。
    图像显示时 row 方向需要上下翻转。
    """
    col = int(np.floor((x - origin_x) / resolution))
    row = int(np.floor((y - origin_y) / resolution))
    return row, col


def grid_to_image(row, col, height):
    """
    grid 坐标转图像坐标。

    图像 row=0 在最上方；
    grid row=0 在地图 y 最小处，也就是图像最下方。
    所以需要 height - 1 - row。
    """
    img_row = height - 1 - row
    img_col = col
    return img_row, img_col


def label_color(label_id):
    """
    根据 label_id 生成稳定颜色。

    OpenCV 使用 BGR 颜色顺序。
    """
    rng = np.random.default_rng(label_id * 9973 + 13)
    color = rng.integers(60, 255, size=3, dtype=np.uint8)
    return int(color[0]), int(color[1]), int(color[2])


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--objects",
        default="outputs/gazebo_fetch_semantic_object_map/objects_3d_yolo.json",
        help="input 3D object map json"
    )

    parser.add_argument(
        "--map_yaml",
        default="/home/nsc/fetch_ws/maps/gazebo_fetch_rgbd/gazebo_fetch_z120.yaml",
        help="ROS map yaml"
    )

    parser.add_argument(
        "--out_dir",
        default="outputs/gazebo_fetch_2d_semantic_map",
        help="output directory"
    )

    parser.add_argument(
        "--min_conf",
        type=float,
        default=0.15,
        help="minimum mean confidence"
    )

    parser.add_argument(
        "--min_detections",
        type=int,
        default=1,
        help="minimum merged detections per object"
    )

    parser.add_argument(
        "--z_min",
        type=float,
        default=0.03,
        help="minimum object center z"
    )

    parser.add_argument(
        "--z_max",
        type=float,
        default=1.80,
        help="maximum object center z"
    )

    parser.add_argument(
        "--footprint_padding",
        type=float,
        default=0.05,
        help="expand object footprint in meters"
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.45,
        help="overlay transparency"
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    objects = load_json(args.objects)
    meta = parse_simple_map_yaml(args.map_yaml)

    map_img = cv2.imread(meta["image_path"], cv2.IMREAD_GRAYSCALE)
    if map_img is None:
        raise RuntimeError(f"Failed to read map image: {meta['image_path']}")

    height, width = map_img.shape[:2]

    # semantic_grid:
    #   0 = background
    #   1,2,3... = chair/table/cabinet 等类别
    semantic_grid = np.zeros((height, width), dtype=np.int32)

    # object_id_grid:
    #   -1 = 没有物体
    #   其他值 = objects_3d_yolo.json 里的 object id
    object_id_grid = np.full((height, width), -1, dtype=np.int32)

    label_to_id = {"background": 0}
    id_to_label = {0: "background"}

    projected_objects = []
    label_counts = defaultdict(int)

    for obj in objects:
        label = obj["label"]
        mean_conf = float(obj.get("mean_confidence", 0.0))
        num_det = int(obj.get("num_detections", 1))
        center_z = float(obj["center_3d"][2])

        # 过滤低置信度物体
        if mean_conf < args.min_conf:
            continue

        # 过滤只出现很少次数的物体
        if num_det < args.min_detections:
            continue

        # 过滤高度异常物体
        if not (args.z_min <= center_z <= args.z_max):
            continue

        if label not in label_to_id:
            new_id = len(label_to_id)
            label_to_id[label] = new_id
            id_to_label[new_id] = label

        label_id = label_to_id[label]

        bbox_min = obj["bbox_3d"]["min"]
        bbox_max = obj["bbox_3d"]["max"]

        # 只投影 x-y 平面，也就是物体在地面上的 footprint
        x_min = float(bbox_min[0]) - args.footprint_padding
        y_min = float(bbox_min[1]) - args.footprint_padding
        x_max = float(bbox_max[0]) + args.footprint_padding
        y_max = float(bbox_max[1]) + args.footprint_padding

        row1, col1 = world_to_grid(
            x_min,
            y_min,
            meta["origin_x"],
            meta["origin_y"],
            meta["resolution"]
        )

        row2, col2 = world_to_grid(
            x_max,
            y_max,
            meta["origin_x"],
            meta["origin_y"],
            meta["resolution"]
        )

        rmin = max(0, min(height - 1, min(row1, row2)))
        rmax = max(0, min(height - 1, max(row1, row2)))
        cmin = max(0, min(width - 1, min(col1, col2)))
        cmax = max(0, min(width - 1, max(col1, col2)))

        if rmax <= rmin or cmax <= cmin:
            continue

        semantic_grid[rmin:rmax + 1, cmin:cmax + 1] = label_id
        object_id_grid[rmin:rmax + 1, cmin:cmax + 1] = int(obj["id"])

        projected = {
            "id": int(obj["id"]),
            "label": label,
            "raw_label": obj.get("raw_label", label),
            "mean_confidence": mean_conf,
            "num_detections": num_det,
            "bbox_3d": obj["bbox_3d"],
            "center_3d": obj["center_3d"],
            "size_3d": obj["size_3d"],
            "grid_bbox": {
                "row_min": int(rmin),
                "row_max": int(rmax),
                "col_min": int(cmin),
                "col_max": int(cmax),
            },
            "world_footprint": {
                "x_min": x_min,
                "x_max": x_max,
                "y_min": y_min,
                "y_max": y_max,
            }
        }

        projected_objects.append(projected)
        label_counts[label] += 1

    # 可视化：在 ROS map 上叠加语义物体 footprint
    base_bgr = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)
    overlay = base_bgr.copy()

    for obj in projected_objects:
        label_id = label_to_id[obj["label"]]
        color = label_color(label_id)

        rmin = obj["grid_bbox"]["row_min"]
        rmax = obj["grid_bbox"]["row_max"]
        cmin = obj["grid_bbox"]["col_min"]
        cmax = obj["grid_bbox"]["col_max"]

        img_r1, _ = grid_to_image(rmin, cmin, height)
        img_r2, _ = grid_to_image(rmax, cmax, height)

        rr_min = min(img_r1, img_r2)
        rr_max = max(img_r1, img_r2)

        cv2.rectangle(
            overlay,
            (cmin, rr_min),
            (cmax, rr_max),
            color,
            thickness=-1
        )

    vis = cv2.addWeighted(overlay, args.alpha, base_bgr, 1.0 - args.alpha, 0)

    # 再画边框和文字
    for obj in projected_objects:
        label_id = label_to_id[obj["label"]]
        color = label_color(label_id)

        rmin = obj["grid_bbox"]["row_min"]
        rmax = obj["grid_bbox"]["row_max"]
        cmin = obj["grid_bbox"]["col_min"]
        cmax = obj["grid_bbox"]["col_max"]

        img_r1, _ = grid_to_image(rmin, cmin, height)
        img_r2, _ = grid_to_image(rmax, cmax, height)

        rr_min = min(img_r1, img_r2)
        rr_max = max(img_r1, img_r2)

        cv2.rectangle(
            vis,
            (cmin, rr_min),
            (cmax, rr_max),
            color,
            thickness=1
        )

        cv2.putText(
            vis,
            f"{obj['id']}:{obj['label']}",
            (cmin, max(12, rr_min - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA
        )

    np.save(os.path.join(args.out_dir, "semantic_grid.npy"), semantic_grid)
    np.save(os.path.join(args.out_dir, "object_id_grid.npy"), object_id_grid)

    with open(os.path.join(args.out_dir, "semantic_objects_2d.json"), "w") as f:
        json.dump(projected_objects, f, indent=2)

    legend = {
        "label_to_id": label_to_id,
        "id_to_label": {str(k): v for k, v in id_to_label.items()},
        "label_counts": dict(label_counts),
    }

    with open(os.path.join(args.out_dir, "semantic_label_legend.json"), "w") as f:
        json.dump(legend, f, indent=2)

    cv2.imwrite(os.path.join(args.out_dir, "semantic_map_overlay.png"), vis)

    summary = {
        "input_objects": args.objects,
        "map_yaml": args.map_yaml,
        "num_input_objects": len(objects),
        "num_projected_objects": len(projected_objects),
        "label_counts": dict(label_counts),
        "min_conf": args.min_conf,
        "min_detections": args.min_detections,
        "z_min": args.z_min,
        "z_max": args.z_max,
        "footprint_padding": args.footprint_padding,
        "outputs": {
            "semantic_grid": os.path.join(args.out_dir, "semantic_grid.npy"),
            "object_id_grid": os.path.join(args.out_dir, "object_id_grid.npy"),
            "semantic_objects_2d": os.path.join(args.out_dir, "semantic_objects_2d.json"),
            "semantic_label_legend": os.path.join(args.out_dir, "semantic_label_legend.json"),
            "semantic_map_overlay": os.path.join(args.out_dir, "semantic_map_overlay.png"),
        }
    }

    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Done.")
    print("Input objects:", len(objects))
    print("Projected objects:", len(projected_objects))
    print("Labels:", dict(label_counts))
    print("Saved to:", args.out_dir)


if __name__ == "__main__":
    main()
