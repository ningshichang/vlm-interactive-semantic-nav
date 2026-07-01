#!/usr/bin/env python3
import os
import shutil
import argparse
import cv2
# from natsort import natsorted


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--src",
        default="/home/nsc/ConceptGraphs_data/GazeboFetch/small_house_rgbd",
        help="source Gazebo RGB-D dataset directory"
    )

    parser.add_argument(
        "--dst",
        default="/home/nsc/ConceptGraphs_data/GazeboFetch/small_house_replica_format",
        help="output directory in ReplicaDataset-compatible format"
    )

    args = parser.parse_args()

    src_rgb_dir = os.path.join(args.src, "rgb")
    src_depth_dir = os.path.join(args.src, "depth")
    src_traj = os.path.join(args.src, "traj.txt")

    dst_results_dir = os.path.join(args.dst, "results")
    os.makedirs(dst_results_dir, exist_ok=True)

    rgb_files = sorted([
        f for f in os.listdir(src_rgb_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    depth_files = sorted([
        f for f in os.listdir(src_depth_dir)
        if f.lower().endswith(".png")
    ])

    if len(rgb_files) != len(depth_files):
        raise RuntimeError(
            f"RGB and depth count mismatch: "
            f"{len(rgb_files)} vs {len(depth_files)}"
        )

    if not os.path.exists(src_traj):
        raise RuntimeError(f"traj.txt not found: {src_traj}")

    print("Source:", args.src)
    print("Destination:", args.dst)
    print("Number of frames:", len(rgb_files))

    for i, (rgb_name, depth_name) in enumerate(zip(rgb_files, depth_files)):
        src_rgb_path = os.path.join(src_rgb_dir, rgb_name)
        src_depth_path = os.path.join(src_depth_dir, depth_name)

        dst_rgb_path = os.path.join(dst_results_dir, f"frame{i:06d}.jpg")
        dst_depth_path = os.path.join(dst_results_dir, f"depth{i:06d}.png")

        # RGB: ReplicaDataset 要求 frame*.jpg，所以这里转成 jpg
        rgb = cv2.imread(src_rgb_path, cv2.IMREAD_COLOR)
        if rgb is None:
            raise RuntimeError(f"Failed to read RGB image: {src_rgb_path}")

        cv2.imwrite(dst_rgb_path, rgb, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        # Depth: 保持 uint16 PNG，不改变单位
        depth = cv2.imread(src_depth_path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise RuntimeError(f"Failed to read depth image: {src_depth_path}")

        cv2.imwrite(dst_depth_path, depth)

        if (i + 1) % 20 == 0:
            print(f"Converted {i + 1} frames...")

    # 复制 traj.txt
    shutil.copy(src_traj, os.path.join(args.dst, "traj.txt"))

    # 复制辅助文件，方便后续查看
    for name in [
        "camera_intrinsics.json",
        "dataset_meta.json",
        "timestamps.txt",
        "T_head_tilt_to_rgb_optical.txt"
    ]:
        src_file = os.path.join(args.src, name)
        if os.path.exists(src_file):
            shutil.copy(src_file, os.path.join(args.dst, name))

    print("\nDone.")
    print("Replica-style dataset saved to:", args.dst)
    print("Expected structure:")
    print("  traj.txt")
    print("  results/frame000000.jpg")
    print("  results/depth000000.png")


if __name__ == "__main__":
    main()
