#!/usr/bin/env python3
import os
import re
import json
import argparse
from glob import glob
from collections import Counter, defaultdict

import cv2
import numpy as np
from ultralytics import YOLO


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def load_poses(traj_path):
    poses = []
    with open(traj_path, "r") as f:
        for line in f:
            values = list(map(float, line.split()))
            if len(values) != 16:
                continue
            poses.append(np.array(values, dtype=np.float64).reshape(4, 4))
    return poses


def normalize_label(label):
    label = label.lower().strip()

    aliases = {
        "couch": "sofa",
        "sofa chair": "chair",
        "armchair": "chair",
        "dining table": "table",
        "coffee table": "table",
        "potted plant": "plant",
        "tv": "screen",
        "television": "screen",
        "basketball": "ball",
        "sports ball": "ball",
        "soccer ball": "ball",
        "football": "ball",
        "cupboard": "cabinet",
        "drawer": "cabinet",
        "dresser": "cabinet",
        "bookshelf": "shelf",
    }

    return aliases.get(label, label)


def parse_simple_map_yaml(yaml_path):
    with open(yaml_path, "r") as f:
        text = f.read()

    image_match = re.search(r"image:\s*(.+)", text)
    resolution_match = re.search(r"resolution:\s*([0-9eE\.\+\-]+)", text)
    origin_match = re.search(r"origin:\s*\[([^\]]+)\]", text)

    if image_match is None or resolution_match is None or origin_match is None:
        raise RuntimeError(f"Failed to parse map yaml: {yaml_path}")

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


def world_to_image_xy(x, y, origin_x, origin_y, resolution, height):
    col = int(round((x - origin_x) / resolution))
    row_grid = int(round((y - origin_y) / resolution))
    row_img = height - 1 - row_grid
    return col, row_img


def extract_3d_points_from_box(depth_mm, box_xyxy, T_world_camera, intr, args):
    x1, y1, x2, y2 = box_xyxy

    h, w = depth_mm.shape[:2]

    x1 = max(0, min(w - 1, int(x1)))
    x2 = max(0, min(w - 1, int(x2)))
    y1 = max(0, min(h - 1, int(y1)))
    y2 = max(0, min(h - 1, int(y2)))

    if x2 <= x1 or y2 <= y1:
        return None

    # 稍微收缩 bbox，减少背景点和地面点混入
    bw = x2 - x1
    bh = y2 - y1
    sx = int(bw * args.box_shrink)
    sy = int(bh * args.box_shrink)

    x1s = x1 + sx
    x2s = x2 - sx
    y1s = y1 + sy
    y2s = y2 - sy

    if x2s <= x1s or y2s <= y1s:
        x1s, y1s, x2s, y2s = x1, y1, x2, y2

    ys, xs = np.mgrid[y1s:y2s:args.pixel_stride, x1s:x2s:args.pixel_stride]

    if xs.size == 0:
        return None

    z = depth_mm[ys, xs].astype(np.float64) / 1000.0

    valid = np.logical_and(z > args.min_depth_m, z < args.max_depth_m)

    if np.count_nonzero(valid) < args.min_points:
        return None

    z_valid_all = z[valid]

    # 用深度中值过滤背景。
    # 检测框内经常会混入后方墙面，保留接近中值深度的一层点。
    med_z = float(np.median(z_valid_all))
    depth_near = np.abs(z - med_z) < args.depth_window_m
    valid = np.logical_and(valid, depth_near)

    if np.count_nonzero(valid) < args.min_points:
        return None

    xs_valid = xs[valid].astype(np.float64)
    ys_valid = ys[valid].astype(np.float64)
    z_valid = z[valid]

    fx = intr["fx"]
    fy = intr["fy"]
    cx = intr["cx"]
    cy = intr["cy"]

    x_cam = (xs_valid - cx) * z_valid / fx
    y_cam = (ys_valid - cy) * z_valid / fy

    points_camera = np.stack(
        [x_cam, y_cam, z_valid, np.ones_like(z_valid)],
        axis=1
    )

    points_world = (T_world_camera @ points_camera.T).T[:, :3]

    # 世界坐标高度过滤，去掉地面和太高的点
    z_world = points_world[:, 2]
    valid_world = np.logical_and(
        z_world >= args.world_z_min,
        z_world <= args.world_z_max
    )

    points_world = points_world[valid_world]

    if points_world.shape[0] < args.min_points:
        return None

    return points_world


def points_to_bbox(points):
    bbox_min = np.min(points, axis=0)
    bbox_max = np.max(points, axis=0)
    center = (bbox_min + bbox_max) / 2.0
    size = bbox_max - bbox_min
    return bbox_min, bbox_max, center, size


def xy_iou(box_a_min, box_a_max, box_b_min, box_b_max):
    ax1, ay1 = box_a_min[0], box_a_min[1]
    ax2, ay2 = box_a_max[0], box_a_max[1]

    bx1, by1 = box_b_min[0], box_b_min[1]
    bx2, by2 = box_b_max[0], box_b_max[1]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - inter

    if union <= 1e-8:
        return 0.0

    return inter / union


def merge_detections(raw_detections, merge_dist, merge_xy_iou):
    objects = []

    for det in raw_detections:
        label = det["label"]
        center = np.array(det["center_3d"], dtype=np.float64)
        bbox_min = np.array(det["bbox_3d"]["min"], dtype=np.float64)
        bbox_max = np.array(det["bbox_3d"]["max"], dtype=np.float64)

        best_idx = None
        best_score = -1.0

        for i, obj in enumerate(objects):
            if obj["label"] != label:
                continue

            obj_center = np.array(obj["center_3d"], dtype=np.float64)
            obj_min = np.array(obj["bbox_3d"]["min"], dtype=np.float64)
            obj_max = np.array(obj["bbox_3d"]["max"], dtype=np.float64)

            dist = float(np.linalg.norm(center - obj_center))
            iou = xy_iou(bbox_min, bbox_max, obj_min, obj_max)

            if dist <= merge_dist or iou >= merge_xy_iou:
                score = iou - 0.1 * dist
                if score > best_score:
                    best_score = score
                    best_idx = i

        if best_idx is None:
            objects.append({
                "id": len(objects),
                "label": label,
                "raw_label_counter": Counter([det["raw_label"]]),
                "bbox_3d": {
                    "min": det["bbox_3d"]["min"],
                    "max": det["bbox_3d"]["max"],
                },
                "center_3d": det["center_3d"],
                "size_3d": det["size_3d"],
                "num_detections": 1,
                "frames": [det["frame_index"]],
                "confidences": [det["confidence"]],
            })
        else:
            obj = objects[best_idx]

            old_min = np.array(obj["bbox_3d"]["min"], dtype=np.float64)
            old_max = np.array(obj["bbox_3d"]["max"], dtype=np.float64)

            new_min = np.minimum(old_min, bbox_min)
            new_max = np.maximum(old_max, bbox_max)
            new_center = (new_min + new_max) / 2.0
            new_size = new_max - new_min

            obj["bbox_3d"]["min"] = new_min.tolist()
            obj["bbox_3d"]["max"] = new_max.tolist()
            obj["center_3d"] = new_center.tolist()
            obj["size_3d"] = new_size.tolist()
            obj["num_detections"] += 1
            obj["frames"].append(det["frame_index"])
            obj["confidences"].append(det["confidence"])
            obj["raw_label_counter"].update([det["raw_label"]])

    # 整理输出格式
    final_objects = []
    for obj in objects:
        raw_counter = obj["raw_label_counter"]
        raw_label = raw_counter.most_common(1)[0][0]

        final_objects.append({
            "id": obj["id"],
            "label": obj["label"],
            "raw_label": raw_label,
            "bbox_3d": obj["bbox_3d"],
            "center_3d": obj["center_3d"],
            "size_3d": obj["size_3d"],
            "num_detections": obj["num_detections"],
            "frames": sorted(list(set(obj["frames"]))),
            "mean_confidence": float(np.mean(obj["confidences"])),
            "raw_label_votes": dict(raw_counter),
        })

    return final_objects


def draw_debug_image(img_bgr, detections_2d, out_path):
    vis = img_bgr.copy()

    for det in detections_2d:
        x1, y1, x2, y2 = map(int, det["xyxy"])
        label = det["label"]
        conf = det["confidence"]

        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            vis,
            f"{label} {conf:.2f}",
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA
        )

    cv2.imwrite(out_path, vis)


def draw_topdown_overlay(map_yaml, objects, out_path):
    meta = parse_simple_map_yaml(map_yaml)

    map_img = cv2.imread(meta["image_path"], cv2.IMREAD_GRAYSCALE)

    if map_img is None:
        print("[WARN] Failed to read map image for overlay:", meta["image_path"])
        return

    h, w = map_img.shape[:2]
    vis = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)

    for obj in objects:
        bbox_min = obj["bbox_3d"]["min"]
        bbox_max = obj["bbox_3d"]["max"]

        x1, y1 = bbox_min[0], bbox_min[1]
        x2, y2 = bbox_max[0], bbox_max[1]

        c1, r1 = world_to_image_xy(
            x1, y1,
            meta["origin_x"],
            meta["origin_y"],
            meta["resolution"],
            h
        )

        c2, r2 = world_to_image_xy(
            x2, y2,
            meta["origin_x"],
            meta["origin_y"],
            meta["resolution"],
            h
        )

        cmin = max(0, min(w - 1, min(c1, c2)))
        cmax = max(0, min(w - 1, max(c1, c2)))
        rmin = max(0, min(h - 1, min(r1, r2)))
        rmax = max(0, min(h - 1, max(r1, r2)))

        if cmax <= cmin or rmax <= rmin:
            continue

        cv2.rectangle(vis, (cmin, rmin), (cmax, rmax), (0, 0, 255), 1)
        cv2.putText(
            vis,
            f"{obj['id']}:{obj['label']}",
            (cmin, max(12, rmin - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 0, 255),
            1,
            cv2.LINE_AA
        )

    cv2.imwrite(out_path, vis)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="/home/nsc/ConceptGraphs_data/GazeboFetch/small_house_rgbd",
        help="Gazebo RGB-D dataset directory"
    )

    parser.add_argument(
        "--model",
        default="/home/nsc/concept-graphs/yolov8l-world.pt",
        help="YOLO or YOLO-World model path"
    )

    parser.add_argument(
        "--out_dir",
        default="outputs/gazebo_fetch_semantic_object_map",
        help="output directory"
    )

    parser.add_argument(
        "--map_yaml",
        default="/home/nsc/fetch_ws/maps/gazebo_fetch_rgbd/gazebo_fetch_z120.yaml",
        help="optional ROS map yaml for topdown object overlay"
    )

    parser.add_argument("--frame_stride", type=int, default=10)
    parser.add_argument("--pixel_stride", type=int, default=3)
    parser.add_argument("--conf", type=float, default=0.15)

    parser.add_argument("--min_depth_m", type=float, default=0.10)
    parser.add_argument("--max_depth_m", type=float, default=6.0)
    parser.add_argument("--depth_window_m", type=float, default=0.45)

    parser.add_argument("--world_z_min", type=float, default=0.03)
    parser.add_argument("--world_z_max", type=float, default=1.80)

    parser.add_argument("--min_points", type=int, default=80)
    parser.add_argument("--box_shrink", type=float, default=0.08)

    parser.add_argument("--merge_dist", type=float, default=0.60)
    parser.add_argument("--merge_xy_iou", type=float, default=0.05)

    parser.add_argument("--debug_images", type=int, default=5)

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    debug_dir = os.path.join(args.out_dir, "debug_detections")
    os.makedirs(debug_dir, exist_ok=True)

    rgb_dir = os.path.join(args.dataset, "rgb")
    depth_dir = os.path.join(args.dataset, "depth")
    intr_path = os.path.join(args.dataset, "camera_intrinsics.json")
    traj_path = os.path.join(args.dataset, "traj.txt")

    rgb_files = sorted(glob(os.path.join(rgb_dir, "*.png")))
    depth_files = sorted(glob(os.path.join(depth_dir, "*.png")))

    intr = load_json(intr_path)
    poses = load_poses(traj_path)

    n = min(len(rgb_files), len(depth_files), len(poses))

    print("Dataset:", args.dataset)
    print("RGB:", len(rgb_files))
    print("Depth:", len(depth_files))
    print("Poses:", len(poses))
    print("Using:", n)
    print("Model:", args.model)

    model = YOLO(args.model)

    if "world" in os.path.basename(args.model).lower():
        classes = [
            "soccer ball", "football", "ball", "sports ball", "basketball",
            "chair", "table", "sofa", "couch", "bed",
            "cabinet", "drawer", "dresser", "plant",
            "lamp", "door", "box",
            "tv", "screen", "shelf", "counter", "stool"
        ]
        model.set_classes(classes)
        print("YOLO-World classes:")
        print(classes)

    raw_detections = []
    label_counter = Counter()
    debug_saved = 0

    for frame_idx in range(0, n, args.frame_stride):
        rgb_path = rgb_files[frame_idx]
        depth_path = depth_files[frame_idx]
        T_world_camera = poses[frame_idx]

        img_bgr = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        depth_mm = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

        if img_bgr is None or depth_mm is None:
            print("[WARN] skip bad frame:", frame_idx)
            continue

        results = model.predict(
            source=rgb_path,
            conf=args.conf,
            verbose=False
        )

        result = results[0]
        frame_dets_2d = []

        if result.boxes is None or len(result.boxes) == 0:
            print(f"Frame {frame_idx:06d}: no detections")
            continue

        for box in result.boxes:
            xyxy = box.xyxy[0].cpu().numpy().astype(float)
            cls_id = int(box.cls[0].cpu().item())
            conf = float(box.conf[0].cpu().item())
            raw_label = result.names[cls_id]
            label = normalize_label(raw_label)

            points_world = extract_3d_points_from_box(
                depth_mm,
                xyxy,
                T_world_camera,
                intr,
                args
            )

            frame_dets_2d.append({
                "label": label,
                "raw_label": raw_label,
                "confidence": conf,
                "xyxy": xyxy.tolist()
            })

            if points_world is None:
                continue

            bbox_min, bbox_max, center, size = points_to_bbox(points_world)

            det = {
                "frame_index": frame_idx,
                "rgb_path": rgb_path,
                "depth_path": depth_path,
                "label": label,
                "raw_label": raw_label,
                "confidence": conf,
                "xyxy": xyxy.tolist(),
                "bbox_3d": {
                    "min": bbox_min.tolist(),
                    "max": bbox_max.tolist(),
                },
                "center_3d": center.tolist(),
                "size_3d": size.tolist(),
                "num_points": int(points_world.shape[0]),
            }

            raw_detections.append(det)
            label_counter[label] += 1

        if debug_saved < args.debug_images:
            debug_path = os.path.join(debug_dir, f"debug_frame_{frame_idx:06d}.jpg")
            draw_debug_image(img_bgr, frame_dets_2d, debug_path)
            debug_saved += 1

        print(
            f"Frame {frame_idx:06d}: "
            f"2D detections={len(frame_dets_2d)}, "
            f"valid 3D detections total={len(raw_detections)}"
        )

    objects = merge_detections(
        raw_detections,
        merge_dist=args.merge_dist,
        merge_xy_iou=args.merge_xy_iou
    )

    raw_path = os.path.join(args.out_dir, "raw_detections_3d.json")
    obj_path = os.path.join(args.out_dir, "objects_3d_yolo.json")
    summary_path = os.path.join(args.out_dir, "summary.json")

    with open(raw_path, "w") as f:
        json.dump(raw_detections, f, indent=2)

    with open(obj_path, "w") as f:
        json.dump(objects, f, indent=2)

    summary = {
        "dataset": args.dataset,
        "model": args.model,
        "num_frames_total": n,
        "frame_stride": args.frame_stride,
        "num_raw_detections_3d": len(raw_detections),
        "num_objects": len(objects),
        "label_counter_raw_3d": dict(label_counter),
        "output_objects": obj_path,
        "output_raw_detections": raw_path
    }

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    if args.map_yaml and os.path.exists(args.map_yaml):
        overlay_path = os.path.join(args.out_dir, "objects_topdown_overlay.png")
        draw_topdown_overlay(args.map_yaml, objects, overlay_path)
        print("Saved topdown overlay:", overlay_path)

    print("\nDone.")
    print("Raw 3D detections:", len(raw_detections))
    print("Merged objects:", len(objects))
    print("Labels:", dict(label_counter))
    print("Saved:", obj_path)
    print("Saved:", raw_path)
    print("Saved:", summary_path)


if __name__ == "__main__":
    main()
