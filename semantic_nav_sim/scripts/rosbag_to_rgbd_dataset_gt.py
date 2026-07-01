#!/usr/bin/env python3
import os
import json
import argparse
import numpy as np
import cv2
import rosbag

from cv_bridge import CvBridge
from tf.transformations import quaternion_matrix


def clean_frame_name(name):
    """
    去掉 TF frame 名字开头的 /
    """
    if name.startswith("/"):
        return name[1:]
    return name


def transform_to_matrix(translation, quaternion):
    """
    根据平移和四元数生成 4x4 齐次变换矩阵。

    quaternion 顺序为 ROS 标准：
    [x, y, z, w]
    """
    mat = quaternion_matrix(quaternion)
    mat[0:3, 3] = np.array(translation, dtype=np.float64)
    return mat


def pose_to_matrix(pose):
    """
    gazebo_msgs/LinkStates 中的 Pose 转 4x4 矩阵。
    这里表示：
    T_world_link
    """
    t = [
        pose.position.x,
        pose.position.y,
        pose.position.z
    ]

    q = [
        pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
        pose.orientation.w
    ]

    return transform_to_matrix(t, q)


def transform_msg_to_matrix(transform):
    """
    geometry_msgs/Transform 转 4x4 矩阵。
    """
    t = [
        transform.translation.x,
        transform.translation.y,
        transform.translation.z
    ]

    q = [
        transform.rotation.x,
        transform.rotation.y,
        transform.rotation.z,
        transform.rotation.w
    ]

    return transform_to_matrix(t, q)


def find_static_transform_from_bag(bag_path, parent_frame, child_frame):
    """
    从 /tf_static 或 /tf 中寻找 parent_frame -> child_frame 的固定变换。

    如果找到反方向 child_frame -> parent_frame，则取逆。
    """

    parent_frame = clean_frame_name(parent_frame)
    child_frame = clean_frame_name(child_frame)

    with rosbag.Bag(bag_path, "r") as bag:
        for topic, msg, t in bag.read_messages(topics=["/tf_static", "/tf"]):
            for tf_msg in msg.transforms:
                parent = clean_frame_name(tf_msg.header.frame_id)
                child = clean_frame_name(tf_msg.child_frame_id)

                mat = transform_msg_to_matrix(tf_msg.transform)

                if parent == parent_frame and child == child_frame:
                    print(f"[OK] Found TF: {parent_frame} -> {child_frame}")
                    return mat

                if parent == child_frame and child == parent_frame:
                    print(f"[OK] Found inverse TF: {child_frame} -> {parent_frame}, using inverse")
                    return np.linalg.inv(mat)

    print(f"[WARN] Could not find TF: {parent_frame} -> {child_frame}")
    return None


def get_first_camera_info(bag_path, camera_info_topic):
    """
    读取第一条 CameraInfo，得到相机内参。
    """
    with rosbag.Bag(bag_path, "r") as bag:
        for topic, msg, t in bag.read_messages(topics=[camera_info_topic]):
            K = msg.K
            info = {
                "width": int(msg.width),
                "height": int(msg.height),
                "fx": float(K[0]),
                "fy": float(K[4]),
                "cx": float(K[2]),
                "cy": float(K[5]),
                "camera_info_frame_id": msg.header.frame_id
            }
            return info

    raise RuntimeError(f"No CameraInfo found on topic: {camera_info_topic}")


def convert_depth_to_uint16_mm(depth_img):
    """
    将 ROS depth image 转成 16-bit PNG 可保存格式。

    Gazebo depth 常见格式是 float32，单位为米。
    这里转换成 uint16，单位为毫米。
    """

    if depth_img.dtype == np.float32 or depth_img.dtype == np.float64:
        depth = np.nan_to_num(depth_img, nan=0.0, posinf=0.0, neginf=0.0)
        depth_mm = depth * 1000.0
        depth_mm = np.clip(depth_mm, 0, 65535)
        return depth_mm.astype(np.uint16)

    if depth_img.dtype == np.uint16:
        return depth_img

    if depth_img.dtype == np.uint8:
        return depth_img.astype(np.uint16)

    depth = depth_img.astype(np.float32)
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    depth_mm = np.clip(depth, 0, 65535)
    return depth_mm.astype(np.uint16)


def save_matrix_txt(path, mat):
    """
    保存 4x4 矩阵。
    """
    np.savetxt(path, mat, fmt="%.8f")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--bag",
        default="/home/nsc/fetch_ws/bags/gazebo_rgbd_gt_mapping.bag",
        help="input rosbag path"
    )

    parser.add_argument(
        "--out_dir",
        default="/home/nsc/ConceptGraphs_data/GazeboFetch/small_house_rgbd",
        help="output RGB-D dataset directory"
    )

    parser.add_argument(
        "--rgb_topic",
        default="/head_camera/rgb/image_raw"
    )

    parser.add_argument(
        "--depth_topic",
        default="/head_camera/depth_registered/image_raw"
    )

    parser.add_argument(
        "--camera_info_topic",
        default="/head_camera/rgb/camera_info"
    )

    parser.add_argument(
        "--link_states_topic",
        default="/gazebo/link_states"
    )

    parser.add_argument(
        "--gazebo_link_name",
        default="fetch::head_tilt_link",
        help="Gazebo link used as ground truth pose source"
    )

    parser.add_argument(
        "--tf_parent",
        default="head_tilt_link",
        help="TF parent frame for camera static transform"
    )

    parser.add_argument(
        "--tf_child",
        default="head_camera_rgb_optical_frame",
        help="TF child camera optical frame"
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=10,
        help="save every N RGB frames. 10 means about 1.5Hz for 15Hz input"
    )

    parser.add_argument(
        "--max_depth_dt",
        type=float,
        default=0.08,
        help="max allowed time difference between RGB and depth"
    )

    parser.add_argument(
        "--max_pose_dt",
        type=float,
        default=0.05,
        help="max allowed time difference between RGB and latest Gazebo link pose"
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    rgb_dir = os.path.join(args.out_dir, "rgb")
    depth_dir = os.path.join(args.out_dir, "depth")
    poses_dir = os.path.join(args.out_dir, "poses")

    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)
    os.makedirs(poses_dir, exist_ok=True)

    print("Input bag:", args.bag)
    print("Output dataset:", args.out_dir)

    # 1. 读取相机内参
    camera_info = get_first_camera_info(args.bag, args.camera_info_topic)

    print("\nCamera intrinsics:")
    print(json.dumps(camera_info, indent=2))

    with open(os.path.join(args.out_dir, "camera_intrinsics.json"), "w", encoding="utf-8") as f:
        json.dump(camera_info, f, indent=2)

    # 2. 查找 head_tilt_link -> camera optical frame 的固定变换
    T_head_camera = find_static_transform_from_bag(
        args.bag,
        args.tf_parent,
        args.tf_child
    )

    # 如果 bag 中没有找到，就使用你刚刚 tf_echo 得到的固定变换作为兜底
    if T_head_camera is None:
        print("[WARN] Use fallback static TF from your tf_echo result.")
        T_head_camera = transform_to_matrix(
            [0.055, 0.020, 0.022],
            [-0.500, 0.500, -0.500, 0.500]
        )

    np.savetxt(
        os.path.join(args.out_dir, "T_head_tilt_to_rgb_optical.txt"),
        T_head_camera,
        fmt="%.8f"
    )

    # 3. 遍历 rosbag，同步 RGB、Depth、Gazebo link pose
    bridge = CvBridge()

    latest_depth_msg = None
    latest_depth_time = None

    latest_link_T = None
    latest_link_time = None
    link_index = None

    rgb_seen = 0
    saved = 0
    skipped_no_depth = 0
    skipped_depth_dt = 0
    skipped_no_pose = 0
    skipped_pose_dt = 0

    traj_lines = []
    timestamp_lines = []

    topics = [
        args.rgb_topic,
        args.depth_topic,
        args.link_states_topic
    ]

    print("\nStart converting...")

    with rosbag.Bag(args.bag, "r") as bag:
        for topic, msg, bag_time in bag.read_messages(topics=topics):

            current_time = bag_time.to_sec()

            # 记录最新 depth
            if topic == args.depth_topic:
                latest_depth_msg = msg

                if msg.header.stamp.to_sec() > 0:
                    latest_depth_time = msg.header.stamp.to_sec()
                else:
                    latest_depth_time = current_time

            # 记录最新 Gazebo head_tilt_link 真值位姿
            elif topic == args.link_states_topic:
                if link_index is None:
                    if args.gazebo_link_name not in msg.name:
                        print(f"[ERROR] Cannot find link: {args.gazebo_link_name}")
                        print("Available links containing fetch/head/camera:")
                        for name in msg.name:
                            if "fetch" in name.lower() or "head" in name.lower() or "camera" in name.lower():
                                print(" ", name)
                        raise RuntimeError("Gazebo link not found.")

                    link_index = msg.name.index(args.gazebo_link_name)
                    print(f"[OK] Gazebo link index: {link_index}, name: {args.gazebo_link_name}")

                latest_link_T = pose_to_matrix(msg.pose[link_index])
                latest_link_time = current_time

            # RGB 到来时保存一帧
            elif topic == args.rgb_topic:
                rgb_seen += 1

                if (rgb_seen - 1) % args.stride != 0:
                    continue

                if msg.header.stamp.to_sec() > 0:
                    rgb_time = msg.header.stamp.to_sec()
                else:
                    rgb_time = current_time

                if latest_depth_msg is None:
                    skipped_no_depth += 1
                    continue

                depth_dt = abs(rgb_time - latest_depth_time)

                if depth_dt > args.max_depth_dt:
                    skipped_depth_dt += 1
                    continue

                if latest_link_T is None:
                    skipped_no_pose += 1
                    continue

                pose_dt = abs(rgb_time - latest_link_time)

                if pose_dt > args.max_pose_dt:
                    skipped_pose_dt += 1
                    continue

                # 最终相机位姿：T_world_camera = T_world_head_tilt_link * T_head_tilt_link_camera
                T_world_camera = latest_link_T @ T_head_camera

                # 保存 RGB
                rgb_img = bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
                rgb_bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)

                # 保存 Depth
                depth_img = bridge.imgmsg_to_cv2(latest_depth_msg, desired_encoding="passthrough")
                depth_mm = convert_depth_to_uint16_mm(depth_img)

                frame_name = f"{saved:06d}.png"

                rgb_path = os.path.join(rgb_dir, frame_name)
                depth_path = os.path.join(depth_dir, frame_name)

                cv2.imwrite(rgb_path, rgb_bgr)
                cv2.imwrite(depth_path, depth_mm)

                # 保存单帧 pose
                pose_txt_path = os.path.join(poses_dir, f"{saved:06d}.txt")
                save_matrix_txt(pose_txt_path, T_world_camera)

                # traj.txt 每行保存一个 4x4 矩阵，row-major 展平
                flat = T_world_camera.reshape(-1)
                traj_lines.append(" ".join([f"{v:.8f}" for v in flat]))

                timestamp_lines.append(
                    f"{saved:06d} rgb_time={rgb_time:.6f} "
                    f"depth_time={latest_depth_time:.6f} "
                    f"pose_time={latest_link_time:.6f} "
                    f"depth_dt={depth_dt:.6f} "
                    f"pose_dt={pose_dt:.6f}"
                )

                saved += 1

                if saved % 20 == 0:
                    print(f"Saved {saved} frames...")

    # 4. 保存 traj 和 timestamps
    with open(os.path.join(args.out_dir, "traj.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(traj_lines) + "\n")

    with open(os.path.join(args.out_dir, "timestamps.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(timestamp_lines) + "\n")

    meta = {
        "bag": args.bag,
        "rgb_topic": args.rgb_topic,
        "depth_topic": args.depth_topic,
        "camera_info_topic": args.camera_info_topic,
        "link_states_topic": args.link_states_topic,
        "gazebo_link_name": args.gazebo_link_name,
        "tf_parent": args.tf_parent,
        "tf_child": args.tf_child,
        "stride": args.stride,
        "saved_frames": saved,
        "rgb_seen": rgb_seen,
        "skipped_no_depth": skipped_no_depth,
        "skipped_depth_dt": skipped_depth_dt,
        "skipped_no_pose": skipped_no_pose,
        "skipped_pose_dt": skipped_pose_dt
    }

    with open(os.path.join(args.out_dir, "dataset_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("\nDone.")
    print("Saved frames:", saved)
    print("RGB frames seen:", rgb_seen)
    print("Skipped no depth:", skipped_no_depth)
    print("Skipped depth dt:", skipped_depth_dt)
    print("Skipped no pose:", skipped_no_pose)
    print("Skipped pose dt:", skipped_pose_dt)
    print("Output:", args.out_dir)


if __name__ == "__main__":
    main()
