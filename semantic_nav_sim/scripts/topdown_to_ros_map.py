#!/usr/bin/env python3
import os
import json
import argparse

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--in_dir",
        default="outputs/gazebo_fetch_topdown_z120",
        help="input topdown map directory"
    )

    parser.add_argument(
        "--out_dir",
        default="outputs/gazebo_fetch_ros_map",
        help="output ROS map directory"
    )

    parser.add_argument(
        "--map_name",
        default="gazebo_fetch_z120",
        help="output map base name"
    )

    parser.add_argument(
        "--inflate_radius",
        type=float,
        default=0.10,
        help="extra obstacle inflation radius in meters"
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    grid_path = os.path.join(args.in_dir, "occupancy_grid.npy")
    meta_path = os.path.join(args.in_dir, "map_meta.json")

    if not os.path.exists(grid_path):
        raise FileNotFoundError(grid_path)

    if not os.path.exists(meta_path):
        raise FileNotFoundError(meta_path)

    occupancy = np.load(grid_path)

    with open(meta_path, "r") as f:
        meta = json.load(f)

    resolution = float(meta["resolution"])
    x_min = float(meta["x_min"])
    y_min = float(meta["y_min"])

    print("Input occupancy:", grid_path)
    print("Input meta:", meta_path)
    print("Grid shape:", occupancy.shape)
    print("Resolution:", resolution)
    print("Origin:", x_min, y_min)

    # occupancy_grid.npy 中：
    # 255 表示障碍，0 表示空闲
    occupied = occupancy > 0

    # 根据 inflate_radius 对障碍物做额外膨胀
    inflate_cells = int(round(args.inflate_radius / resolution))

    if inflate_cells > 0:
        kernel_size = 2 * inflate_cells + 1
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        occupied = cv2.dilate(
            occupied.astype(np.uint8),
            kernel,
            iterations=1
        ).astype(bool)

    # ROS map_server 常用颜色：
    # 0   = occupied，黑色障碍
    # 254 = free，白色空闲
    ros_img = np.full(occupied.shape, 254, dtype=np.uint8)
    ros_img[occupied] = 0

    # occupancy_grid.npy 的 row=0 对应 y_min；
    # 保存成图像给 ROS map_server 时需要上下翻转。
    ros_img_save = np.flipud(ros_img)

    pgm_path = os.path.join(args.out_dir, args.map_name + ".pgm")
    yaml_path = os.path.join(args.out_dir, args.map_name + ".yaml")

    cv2.imwrite(pgm_path, ros_img_save)

    yaml_text = f"""image: {args.map_name}.pgm
resolution: {resolution}
origin: [{x_min}, {y_min}, 0.0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.196
"""

    with open(yaml_path, "w") as f:
        f.write(yaml_text)

    print("\nDone.")
    print("Saved ROS map:")
    print(" ", pgm_path)
    print(" ", yaml_path)
    print("\nYAML content:")
    print(yaml_text)


if __name__ == "__main__":
    main()
