#!/usr/bin/env python3
import os
import json
import argparse
from glob import glob

import cv2
import numpy as np
import open3d as o3d


def load_poses(traj_path):
    poses = []
    with open(traj_path, "r") as f:
        for line in f:
            values = list(map(float, line.split()))
            if len(values) != 16:
                continue
            poses.append(np.array(values, dtype=np.float64).reshape(4, 4))
    return poses


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="/home/nsc/ConceptGraphs_data/GazeboFetch/small_house_rgbd",
        help="Gazebo RGB-D dataset directory"
    )

    parser.add_argument(
        "--out_dir",
        default="/home/nsc/concept-graphs/semantic_nav_sim/outputs/gazebo_fetch_pointcloud",
        help="output directory"
    )

    parser.add_argument(
        "--frame_stride",
        type=int,
        default=5,
        help="use every N frames"
    )

    parser.add_argument(
        "--pixel_stride",
        type=int,
        default=4,
        help="sample every N pixels to reduce point count"
    )

    parser.add_argument(
        "--max_depth_m",
        type=float,
        default=6.0,
        help="ignore points farther than this depth"
    )

    parser.add_argument(
        "--voxel_size",
        type=float,
        default=0.03,
        help="voxel downsample size in meters"
    )

    args = parser.parse_args()

    rgb_dir = os.path.join(args.dataset, "rgb")
    depth_dir = os.path.join(args.dataset, "depth")
    intr_path = os.path.join(args.dataset, "camera_intrinsics.json")
    traj_path = os.path.join(args.dataset, "traj.txt")

    os.makedirs(args.out_dir, exist_ok=True)

    rgb_files = sorted(glob(os.path.join(rgb_dir, "*.png")))
    depth_files = sorted(glob(os.path.join(depth_dir, "*.png")))

    poses = load_poses(traj_path)

    with open(intr_path, "r") as f:
        intr = json.load(f)

    fx = intr["fx"]
    fy = intr["fy"]
    cx = intr["cx"]
    cy = intr["cy"]

    n = min(len(rgb_files), len(depth_files), len(poses))

    print("Dataset:", args.dataset)
    print("RGB frames:", len(rgb_files))
    print("Depth frames:", len(depth_files))
    print("Pose frames:", len(poses))
    print("Using frames:", n)
    print("fx fy cx cy:", fx, fy, cx, cy)

    all_points = []
    all_colors = []

    for idx in range(0, n, args.frame_stride):
        rgb_path = rgb_files[idx]
        depth_path = depth_files[idx]
        T_world_camera = poses[idx]

        rgb_bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        depth_mm = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

        if rgb_bgr is None:
            print("[WARN] skip bad rgb:", rgb_path)
            continue

        if depth_mm is None:
            print("[WARN] skip bad depth:", depth_path)
            continue

        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)

        h, w = depth_mm.shape[:2]

        ys, xs = np.mgrid[0:h:args.pixel_stride, 0:w:args.pixel_stride]

        z = depth_mm[ys, xs].astype(np.float64) / 1000.0

        valid = np.logical_and(z > 0.05, z < args.max_depth_m)

        xs_valid = xs[valid].astype(np.float64)
        ys_valid = ys[valid].astype(np.float64)
        z_valid = z[valid]

        x_valid = (xs_valid - cx) * z_valid / fx
        y_valid = (ys_valid - cy) * z_valid / fy

        points_camera = np.stack(
            [x_valid, y_valid, z_valid, np.ones_like(z_valid)],
            axis=1
        )

        points_world = (T_world_camera @ points_camera.T).T[:, :3]

        colors = rgb[ys[valid], xs[valid], :].astype(np.float64) / 255.0

        all_points.append(points_world)
        all_colors.append(colors)

        print(f"Processed frame {idx:06d}, points: {points_world.shape[0]}")

    if len(all_points) == 0:
        raise RuntimeError("No valid points generated.")

    points = np.concatenate(all_points, axis=0)
    colors = np.concatenate(all_colors, axis=0)

    print("Raw points:", points.shape[0])

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    if args.voxel_size > 0:
        pcd = pcd.voxel_down_sample(args.voxel_size)
        print("Downsampled points:", np.asarray(pcd.points).shape[0])

    ply_path = os.path.join(args.out_dir, "fused_rgbd_gt_pointcloud.ply")
    o3d.io.write_point_cloud(ply_path, pcd)

    print("\nDone.")
    print("Saved point cloud:", ply_path)


if __name__ == "__main__":
    main()
