#!/usr/bin/env python3
import os
import re
import argparse

import cv2
import numpy as np


MOVABLE = 1


def parse_map_yaml(yaml_path):
    text = open(yaml_path, "r").read()

    image_match = re.search(r"image:\s*(.+)", text)
    resolution_match = re.search(r"resolution:\s*([0-9eE\.\+\-]+)", text)
    origin_match = re.search(r"origin:\s*\[([^\]]+)\]", text)

    if image_match is None or resolution_match is None or origin_match is None:
        raise RuntimeError("Failed to parse map yaml: {}".format(yaml_path))

    image_name = image_match.group(1).strip()
    resolution = float(resolution_match.group(1))
    origin_text = origin_match.group(1)

    yaml_dir = os.path.dirname(os.path.abspath(yaml_path))

    if os.path.isabs(image_name):
        image_path = image_name
    else:
        image_path = os.path.join(yaml_dir, image_name)

    return image_path, resolution, origin_text


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--map_yaml",
        default=os.path.expanduser("~/concept-graphs/semantic_nav_sim/outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml")
    )

    parser.add_argument(
        "--affordance_dir",
        default=os.path.expanduser("~/concept-graphs/semantic_nav_sim/outputs/final_soccer_affordance_map")
    )

    parser.add_argument(
        "--out_dir",
        default=os.path.expanduser("~/fetch_ws/src/fetch_semantic_nav/maps")
    )

    parser.add_argument(
        "--out_name",
        default="gazebo_fetch_soccer_nav_clear_movable"
    )

    parser.add_argument(
        "--clear_radius",
        type=float,
        default=0.10,
        help="extra radius around movable cells to clear in static map, meters"
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    map_img_path, resolution, origin_text = parse_map_yaml(args.map_yaml)

    map_img = cv2.imread(map_img_path, cv2.IMREAD_GRAYSCALE)

    if map_img is None:
        raise RuntimeError("Failed to read map image: {}".format(map_img_path))

    class_grid = np.load(
        os.path.join(args.affordance_dir, "affordance_class_grid.npy")
    )

    if class_grid.shape != map_img.shape:
        raise RuntimeError(
            "Shape mismatch: class_grid={}, map_img={}".format(
                class_grid.shape, map_img.shape
            )
        )

    movable_grid = class_grid == MOVABLE

    # semantic/affordance grid 的 row=0 在地图底部；
    # PGM 图像 row=0 在图像顶部，所以要上下翻转。
    movable_img = np.flipud(movable_grid)

    clear_cells = max(0, int(round(args.clear_radius / resolution)))

    if clear_cells > 0:
        k = clear_cells * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        movable_img = cv2.dilate(
            movable_img.astype(np.uint8),
            kernel,
            iterations=1
        ).astype(bool)

    nav_img = map_img.copy()

    # ROS map 中白色表示 free，黑色表示 occupied。
    nav_img[movable_img] = 254

    out_pgm = os.path.join(args.out_dir, args.out_name + ".pgm")
    out_yaml = os.path.join(args.out_dir, args.out_name + ".yaml")

    cv2.imwrite(out_pgm, nav_img)

    with open(out_yaml, "w") as f:
        f.write("image: {}\n".format(os.path.basename(out_pgm)))
        f.write("resolution: {}\n".format(resolution))
        f.write("origin: [{}]\n".format(origin_text))
        f.write("negate: 0\n")
        f.write("occupied_thresh: 0.65\n")
        f.write("free_thresh: 0.196\n")

    print("Done.")
    print("Input map:", args.map_yaml)
    print("Input affordance:", args.affordance_dir)
    print("Output map:", out_yaml)
    print("Resolution:", resolution)
    print("Clear radius:", args.clear_radius)
    print("Clear cells:", clear_cells)
    print("Movable cells:", int(movable_grid.sum()))


if __name__ == "__main__":
    main()
