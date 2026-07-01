#!/usr/bin/env python3
import os
import json
import argparse

import cv2
import numpy as np
import open3d as o3d


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pcd",
        default="/home/nsc/concept-graphs/semantic_nav_sim/outputs/gazebo_fetch_pointcloud/fused_rgbd_gt_pointcloud.ply",
        help="input fused point cloud"
    )

    parser.add_argument(
        "--out_dir",
        default="/home/nsc/concept-graphs/semantic_nav_sim/outputs/gazebo_fetch_topdown",
        help="output directory"
    )

    parser.add_argument(
        "--resolution",
        type=float,
        default=0.05,
        help="grid resolution in meters per cell"
    )

    parser.add_argument(
        "--z_min",
        type=float,
        default=0.10,
        help="points lower than this are ignored"
    )

    parser.add_argument(
        "--z_max",
        type=float,
        default=1.80,
        help="points higher than this are ignored"
    )

    parser.add_argument(
        "--margin",
        type=float,
        default=0.5,
        help="map boundary margin in meters"
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    pcd = o3d.io.read_point_cloud(args.pcd)
    points = np.asarray(pcd.points)

    if points.shape[0] == 0:
        raise RuntimeError("Empty point cloud.")

    print("Input point cloud:", args.pcd)
    print("Total points:", points.shape[0])

    # 只保留可能是家具、墙、障碍物高度范围内的点
    z = points[:, 2]
    valid = np.logical_and(z >= args.z_min, z <= args.z_max)
    obs_points = points[valid]

    print("Obstacle-height points:", obs_points.shape[0])
    print("z filter:", args.z_min, "to", args.z_max)

    x_min = float(np.min(points[:, 0]) - args.margin)
    x_max = float(np.max(points[:, 0]) + args.margin)
    y_min = float(np.min(points[:, 1]) - args.margin)
    y_max = float(np.max(points[:, 1]) + args.margin)

    width = int(np.ceil((x_max - x_min) / args.resolution))
    height = int(np.ceil((y_max - y_min) / args.resolution))

    print("Map size:", width, "x", height)
    print("Map bounds:")
    print("  x:", x_min, x_max)
    print("  y:", y_min, y_max)

    occupancy = np.zeros((height, width), dtype=np.uint8)
    height_map = np.zeros((height, width), dtype=np.float32)

    # world x,y -> grid col,row
    cols = ((obs_points[:, 0] - x_min) / args.resolution).astype(np.int32)
    rows = ((obs_points[:, 1] - y_min) / args.resolution).astype(np.int32)

    in_map = (
        (cols >= 0) & (cols < width) &
        (rows >= 0) & (rows < height)
    )

    cols = cols[in_map]
    rows = rows[in_map]
    zs = obs_points[:, 2][in_map]

    occupancy[rows, cols] = 255

    for r, c, zz in zip(rows, cols, zs):
        if zz > height_map[r, c]:
            height_map[r, c] = zz

    # 做一点膨胀，让稀疏点云变成连续障碍区域
    kernel = np.ones((3, 3), np.uint8)
    occupancy_dilated = cv2.dilate(occupancy, kernel, iterations=1)

    # 图像显示时翻转 y 轴，更像地图视角
    occ_vis = np.flipud(occupancy_dilated)

    # 高度图归一化可视化
    height_vis = height_map.copy()
    if np.max(height_vis) > 0:
        height_vis = height_vis / np.max(height_vis) * 255.0
    height_vis = np.flipud(height_vis.astype(np.uint8))
    height_vis_color = cv2.applyColorMap(height_vis, cv2.COLORMAP_JET)

    occ_path = os.path.join(args.out_dir, "occupancy_topdown.png")
    height_path = os.path.join(args.out_dir, "height_topdown.png")
    npy_path = os.path.join(args.out_dir, "occupancy_grid.npy")
    meta_path = os.path.join(args.out_dir, "map_meta.json")

    cv2.imwrite(occ_path, occ_vis)
    cv2.imwrite(height_path, height_vis_color)
    np.save(npy_path, occupancy_dilated)

    meta = {
        "pcd": args.pcd,
        "resolution": args.resolution,
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "width": width,
        "height": height,
        "z_min": args.z_min,
        "z_max": args.z_max,
        "margin": args.margin,
        "note": "occupancy_grid.npy uses row=y, col=x before visualization flip"
    }

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print("\nDone.")
    print("Saved:")
    print(" ", occ_path)
    print(" ", height_path)
    print(" ", npy_path)
    print(" ", meta_path)


if __name__ == "__main__":
    main()
