#!/usr/bin/env python3
import os
import re
import argparse

import cv2
import numpy as np


def parse_simple_map_yaml(yaml_path):
    """
    读取 ROS map yaml 文件。

    这里不用额外依赖 PyYAML，直接解析 image、resolution、origin。
    """
    data = {}

    with open(yaml_path, "r") as f:
        text = f.read()

    image_match = re.search(r"image:\s*(.+)", text)
    resolution_match = re.search(r"resolution:\s*([0-9eE\.\+\-]+)", text)
    origin_match = re.search(r"origin:\s*\[([^\]]+)\]", text)

    if image_match is None:
        raise RuntimeError("Cannot find image field in yaml.")

    if resolution_match is None:
        raise RuntimeError("Cannot find resolution field in yaml.")

    if origin_match is None:
        raise RuntimeError("Cannot find origin field in yaml.")

    image_name = image_match.group(1).strip()
    resolution = float(resolution_match.group(1))

    origin_values = [
        float(v.strip())
        for v in origin_match.group(1).split(",")
    ]

    yaml_dir = os.path.dirname(os.path.abspath(yaml_path))

    if os.path.isabs(image_name):
        image_path = image_name
    else:
        image_path = os.path.join(yaml_dir, image_name)

    data["image_path"] = image_path
    data["resolution"] = resolution
    data["origin_x"] = origin_values[0]
    data["origin_y"] = origin_values[1]
    data["origin_yaw"] = origin_values[2]

    return data


def load_traj(traj_path):
    """
    读取 traj.txt。

    每一行是一个 4x4 camera-to-world 矩阵，row-major 展平。
    """
    poses = []

    with open(traj_path, "r") as f:
        for line in f:
            values = list(map(float, line.split()))
            if len(values) != 16:
                continue

            T = np.array(values, dtype=np.float64).reshape(4, 4)
            poses.append(T)

    return poses


def world_to_image_xy(x, y, origin_x, origin_y, resolution, height):
    """
    世界坐标 x,y 转 ROS map 图像像素坐标。

    map 的物理坐标：
      col = (x - origin_x) / resolution
      row_grid = (y - origin_y) / resolution

    但是图像保存时 y 轴是向下的，所以需要：
      row_img = height - 1 - row_grid
    """
    col = int(round((x - origin_x) / resolution))
    row_grid = int(round((y - origin_y) / resolution))
    row_img = height - 1 - row_grid

    return col, row_img


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--map_yaml",
        default="/home/nsc/fetch_ws/maps/gazebo_fetch_rgbd/gazebo_fetch_z120.yaml",
        help="ROS map yaml path"
    )

    parser.add_argument(
        "--traj",
        default="/home/nsc/ConceptGraphs_data/GazeboFetch/small_house_rgbd/traj.txt",
        help="camera trajectory txt"
    )

    parser.add_argument(
        "--out",
        default="outputs/gazebo_fetch_ros_map/trajectory_overlay.png",
        help="output overlay image"
    )

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    meta = parse_simple_map_yaml(args.map_yaml)
    poses = load_traj(args.traj)

    map_img = cv2.imread(meta["image_path"], cv2.IMREAD_GRAYSCALE)

    if map_img is None:
        raise RuntimeError(f"Failed to read map image: {meta['image_path']}")

    height, width = map_img.shape[:2]

    print("Map yaml:", args.map_yaml)
    print("Map image:", meta["image_path"])
    print("Map size:", width, "x", height)
    print("Resolution:", meta["resolution"])
    print("Origin x,y:", meta["origin_x"], meta["origin_y"])
    print("Trajectory poses:", len(poses))

    vis = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)

    inside_count = 0
    free_count = 0
    occupied_count = 0
    outside_count = 0

    prev_pt = None

    for i, T in enumerate(poses):
        x = float(T[0, 3])
        y = float(T[1, 3])

        col, row = world_to_image_xy(
            x,
            y,
            meta["origin_x"],
            meta["origin_y"],
            meta["resolution"],
            height
        )

        if 0 <= col < width and 0 <= row < height:
            inside_count += 1

            pixel = int(map_img[row, col])

            if pixel > 200:
                free_count += 1
            else:
                occupied_count += 1

            pt = (col, row)

            if prev_pt is not None:
                cv2.line(vis, prev_pt, pt, (255, 0, 0), 1)

            cv2.circle(vis, pt, 2, (255, 0, 0), -1)
            prev_pt = pt
        else:
            outside_count += 1

    # 起点和终点单独标出来
    if len(poses) > 0:
        start = poses[0]
        end = poses[-1]

        for T, color, radius, name in [
            (start, (0, 255, 0), 4, "start"),
            (end, (0, 0, 255), 4, "end")
        ]:
            x = float(T[0, 3])
            y = float(T[1, 3])

            col, row = world_to_image_xy(
                x,
                y,
                meta["origin_x"],
                meta["origin_y"],
                meta["resolution"],
                height
            )

            if 0 <= col < width and 0 <= row < height:
                cv2.circle(vis, (col, row), radius, color, -1)
                cv2.putText(
                    vis,
                    name,
                    (col + 5, row - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    color,
                    1,
                    cv2.LINE_AA
                )

    cv2.imwrite(args.out, vis)

    print("\nAlignment statistics:")
    print("  inside map:", inside_count)
    print("  outside map:", outside_count)
    print("  on free pixels:", free_count)
    print("  on occupied pixels:", occupied_count)
    print("\nSaved overlay:", args.out)


if __name__ == "__main__":
    main()
