#!/usr/bin/env python3
import os
import re
import cv2
import json
import math
import argparse
import numpy as np
from pathlib import Path


def natural_key(path):
    name = os.path.basename(str(path))
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", name)]


def parse_map_yaml(yaml_path):
    text = open(yaml_path, "r").read()

    image_match = re.search(r"image:\s*(.+)", text)
    resolution_match = re.search(r"resolution:\s*([0-9eE\.\+\-]+)", text)
    origin_match = re.search(r"origin:\s*\[([^\]]+)\]", text)

    if image_match is None or resolution_match is None or origin_match is None:
        raise RuntimeError(f"Failed to parse map yaml: {yaml_path}")

    image_name = image_match.group(1).strip()
    resolution = float(resolution_match.group(1))
    origin = [float(x.strip()) for x in origin_match.group(1).split(",")]

    yaml_dir = os.path.dirname(os.path.abspath(yaml_path))
    if os.path.isabs(image_name):
        image_path = image_name
    else:
        image_path = os.path.join(yaml_dir, image_name)

    return image_path, resolution, origin[0], origin[1]


def load_intrinsics(path):
    data = json.load(open(path, "r"))

    # 兼容不同字段名
    fx = data.get("fx", None)
    fy = data.get("fy", None)
    cx = data.get("cx", None)
    cy = data.get("cy", None)

    if fx is None and "camera_matrix" in data:
        k = data["camera_matrix"]
        fx = k[0][0]
        fy = k[1][1]
        cx = k[0][2]
        cy = k[1][2]

    if fx is None:
        raise RuntimeError(f"Cannot parse intrinsics from {path}")

    return float(fx), float(fy), float(cx), float(cy)


def load_depth_m(depth_path, depth_scale):
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)

    if depth is None:
        raise RuntimeError(f"Failed to read depth: {depth_path}")

    depth = depth.astype(np.float32)

    # uint16 depth 通常是毫米或按 depth_scale 存储
    if depth.max() > 20.0:
        depth = depth / float(depth_scale)

    return depth


def pixel_to_camera_points(us, vs, zs, fx, fy, cx, cy):
    xs = (us - cx) * zs / fx
    ys = (vs - cy) * zs / fy
    pts = np.stack([xs, ys, zs], axis=1)
    return pts


def transform_points(T, pts):
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    pts_h = np.concatenate([pts, ones], axis=1)
    out = (T @ pts_h.T).T
    return out[:, :3]


def xy_to_grid(x, y, resolution, origin_x, origin_y):
    c = np.floor((x - origin_x) / resolution).astype(np.int32)
    r = np.floor((y - origin_y) / resolution).astype(np.int32)
    return r, c


def normalize_score(score_grid):
    if score_grid.max() <= 1e-6:
        return score_grid.copy()
    return score_grid / score_grid.max()


def make_heatmap_overlay(map_img, score_grid, out_path, title=None):
    # score_grid: map坐标行，即 row=0 在地图底部
    # map_img: 图像坐标行，即 row=0 在图像顶部
    score_img = np.flipud(score_grid)
    score_norm = normalize_score(score_img)

    heat_u8 = np.uint8(np.clip(score_norm * 255, 0, 255))
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    base = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)
    mask = heat_u8 > 0

    overlay = base.copy()
    overlay[mask] = cv2.addWeighted(base[mask], 0.45, heat_color[mask], 0.55, 0)

    if title is not None:
        cv2.putText(
            overlay,
            title,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

    cv2.imwrite(out_path, overlay)


def connected_components_instances(score_grid, label, threshold, min_area_cells, resolution, origin_x, origin_y):
    score_norm = normalize_score(score_grid)
    mask = score_norm >= threshold

    mask_u8 = mask.astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)

    instances = []

    for comp_id in range(1, num_labels):
        area = int(stats[comp_id, cv2.CC_STAT_AREA])
        if area < min_area_cells:
            continue

        ys, xs = np.where(labels == comp_id)

        if len(xs) == 0:
            continue

        mean_r = float(np.mean(ys))
        mean_c = float(np.mean(xs))
        max_score = float(score_norm[ys, xs].max())
        mean_score = float(score_norm[ys, xs].mean())

        x = origin_x + (mean_c + 0.5) * resolution
        y = origin_y + (mean_r + 0.5) * resolution

        x0 = origin_x + (float(xs.min()) + 0.5) * resolution
        y0 = origin_y + (float(ys.min()) + 0.5) * resolution
        x1 = origin_x + (float(xs.max()) + 0.5) * resolution
        y1 = origin_y + (float(ys.max()) + 0.5) * resolution

        instances.append({
            "label": label,
            "component_id": int(comp_id),
            "area_cells": area,
            "area_m2": float(area * resolution * resolution),
            "center_grid_rc": [mean_r, mean_c],
            "center_xy": [x, y],
            "bbox_xy": [x0, y0, x1, y1],
            "max_score": max_score,
            "mean_score": mean_score
        })

    instances.sort(key=lambda d: d["max_score"], reverse=True)
    return instances


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset_dir",
        default="/home/nsc/ConceptGraphs_data/GazeboFetch/small_house_soccer_full_rgbd"
    )

    parser.add_argument(
        "--map_yaml",
        default="outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml"
    )

    parser.add_argument(
        "--classes_json",
        default="data/vlmap_lite_exp1_classes.json"
    )

    parser.add_argument(
        "--model",
        default="/home/nsc/concept-graphs/yolov8l-world.pt"
    )

    parser.add_argument(
        "--out_dir",
        default="outputs/exp1_vlmap_lite_semantic_map"
    )

    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--max_frames", type=int, default=-1)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--depth_scale", type=float, default=1000.0)
    parser.add_argument("--min_depth", type=float, default=0.20)
    parser.add_argument("--max_depth", type=float, default=6.00)
    parser.add_argument("--sample_step", type=int, default=6)
    parser.add_argument("--score_threshold", type=float, default=0.25)
    parser.add_argument("--min_area_cells", type=int, default=8)

    args = parser.parse_args()

    from ultralytics import YOLO

    dataset_dir = Path(args.dataset_dir)
    rgb_dir = dataset_dir / "rgb"
    depth_dir = dataset_dir / "depth"
    traj_path = dataset_dir / "traj.txt"
    intr_path = dataset_dir / "camera_intrinsics.json"

    out_dir = Path(args.out_dir)
    layer_dir = out_dir / "semantic_layers"
    overlay_dir = out_dir / "overlays"
    debug_dir = out_dir / "debug_detections"

    layer_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    map_img_path, resolution, origin_x, origin_y = parse_map_yaml(args.map_yaml)
    map_img = cv2.imread(map_img_path, cv2.IMREAD_GRAYSCALE)

    if map_img is None:
        raise RuntimeError(f"Failed to read map image: {map_img_path}")

    map_h, map_w = map_img.shape

    fx, fy, cx, cy = load_intrinsics(intr_path)

    rgb_paths = sorted(list(rgb_dir.glob("*.png")) + list(rgb_dir.glob("*.jpg")), key=natural_key)
    depth_paths = sorted(list(depth_dir.glob("*.png")) + list(depth_dir.glob("*.npy")), key=natural_key)

    if len(rgb_paths) == 0 or len(depth_paths) == 0:
        raise RuntimeError("No RGB or depth images found.")

    poses = np.loadtxt(traj_path).reshape(-1, 4, 4)

    n = min(len(rgb_paths), len(depth_paths), poses.shape[0])

    indices = list(range(0, n, args.stride))
    if args.max_frames > 0:
        indices = indices[:args.max_frames]

    class_config = json.load(open(args.classes_json, "r"))
    semantic_groups = class_config["semantic_groups"]

    raw_to_group = {}
    flat_classes = []

    for group, names in semantic_groups.items():
        for name in names:
            raw_to_group[name] = group
            flat_classes.append(name)

    # 去重但保持顺序
    flat_classes = list(dict.fromkeys(flat_classes))

    print("Dataset:", dataset_dir)
    print("Frames total:", n)
    print("Frames used:", len(indices))
    print("Map size:", map_w, "x", map_h)
    print("Resolution:", resolution)
    print("Origin:", origin_x, origin_y)
    print("Model:", args.model)
    print("Classes:", flat_classes)

    model = YOLO(args.model)
    model.set_classes(flat_classes)

    score_grids = {}
    count_grids = {}

    for group in semantic_groups.keys():
        score_grids[group] = np.zeros((map_h, map_w), dtype=np.float32)
        count_grids[group] = np.zeros((map_h, map_w), dtype=np.float32)

    detection_stats = {g: 0 for g in semantic_groups.keys()}
    raw_detection_stats = {c: 0 for c in flat_classes}

    for idx_i, frame_idx in enumerate(indices):
        rgb_path = rgb_paths[frame_idx]
        depth_path = depth_paths[frame_idx]
        T_c2w = poses[frame_idx]

        rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if rgb_bgr is None:
            continue

        depth_m = load_depth_m(depth_path, args.depth_scale)

        results = model.predict(
            source=rgb_bgr,
            conf=args.conf,
            verbose=False
        )

        if len(results) == 0:
            continue

        result = results[0]
        names = result.names

        debug_img = rgb_bgr.copy()
        frame_has_debug = False

        if result.boxes is None:
            continue

        for box in result.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())

            raw_label = names[cls_id]
            group = raw_to_group.get(raw_label, None)

            if group is None:
                continue

            xyxy = box.xyxy[0].detach().cpu().numpy()
            x1, y1, x2, y2 = xyxy

            h, w = depth_m.shape

            x1 = max(0, int(math.floor(x1)))
            y1 = max(0, int(math.floor(y1)))
            x2 = min(w - 1, int(math.ceil(x2)))
            y2 = min(h - 1, int(math.ceil(y2)))

            if x2 <= x1 or y2 <= y1:
                continue

            us = []
            vs = []
            zs = []

            for v in range(y1, y2 + 1, args.sample_step):
                for u in range(x1, x2 + 1, args.sample_step):
                    z = float(depth_m[v, u])
                    if not np.isfinite(z):
                        continue
                    if z < args.min_depth or z > args.max_depth:
                        continue
                    us.append(float(u))
                    vs.append(float(v))
                    zs.append(z)

            if len(zs) < 5:
                continue

            us = np.array(us, dtype=np.float32)
            vs = np.array(vs, dtype=np.float32)
            zs = np.array(zs, dtype=np.float32)

            pts_cam = pixel_to_camera_points(us, vs, zs, fx, fy, cx, cy)
            pts_world = transform_points(T_c2w, pts_cam)

            rs, cs = xy_to_grid(
                pts_world[:, 0],
                pts_world[:, 1],
                resolution,
                origin_x,
                origin_y
            )

            valid = (rs >= 0) & (rs < map_h) & (cs >= 0) & (cs < map_w)

            rs = rs[valid]
            cs = cs[valid]

            if len(rs) == 0:
                continue

            # 同一个 detection 内，对相同 cell 只更新一次，减少大框过度累计
            cells = np.unique(np.stack([rs, cs], axis=1), axis=0)

            rr = cells[:, 0]
            cc = cells[:, 1]

            score_grids[group][rr, cc] += conf
            count_grids[group][rr, cc] += 1.0

            detection_stats[group] += 1
            raw_detection_stats[raw_label] = raw_detection_stats.get(raw_label, 0) + 1

            cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                debug_img,
                f"{group}:{raw_label}:{conf:.2f}",
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1,
                cv2.LINE_AA
            )
            frame_has_debug = True

        if frame_has_debug and idx_i < 30:
            cv2.imwrite(str(debug_dir / f"det_{frame_idx:06d}.jpg"), debug_img)

        if (idx_i + 1) % 20 == 0:
            print(f"Processed {idx_i + 1}/{len(indices)} frames")

    semantic_instances = []
    summary_layers = {}

    for group in semantic_groups.keys():
        score_sum = score_grids[group]
        count = count_grids[group]

        avg_score = np.zeros_like(score_sum)
        mask = count > 0
        avg_score[mask] = score_sum[mask] / count[mask]

        # 归一化用于查询和可视化
        norm_score = normalize_score(avg_score)

        np.save(layer_dir / f"{group}_score_grid.npy", norm_score)
        np.save(layer_dir / f"{group}_count_grid.npy", count)

        overlay_path = overlay_dir / f"{group}_heatmap_overlay.png"
        make_heatmap_overlay(
            map_img,
            norm_score,
            str(overlay_path),
            title=f"{group} semantic heatmap"
        )

        instances = connected_components_instances(
            norm_score,
            group,
            args.score_threshold,
            args.min_area_cells,
            resolution,
            origin_x,
            origin_y
        )

        semantic_instances.extend(instances)

        summary_layers[group] = {
            "detections": int(detection_stats.get(group, 0)),
            "observed_cells": int((count > 0).sum()),
            "max_score": float(norm_score.max()),
            "num_instances": len(instances),
            "score_grid": str(layer_dir / f"{group}_score_grid.npy"),
            "heatmap_overlay": str(overlay_path)
        }

    instances_path = out_dir / "semantic_instances.json"
    with open(instances_path, "w") as f:
        json.dump(semantic_instances, f, indent=2)

    summary = {
        "dataset_dir": str(dataset_dir),
        "map_yaml": args.map_yaml,
        "map_image": map_img_path,
        "model": args.model,
        "frames_total": n,
        "frames_used": len(indices),
        "stride": args.stride,
        "conf": args.conf,
        "classes_json": args.classes_json,
        "semantic_groups": semantic_groups,
        "raw_detection_stats": raw_detection_stats,
        "layers": summary_layers,
        "outputs": {
            "semantic_layers": str(layer_dir),
            "overlays": str(overlay_dir),
            "debug_detections": str(debug_dir),
            "semantic_instances": str(instances_path)
        }
    }

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("")
    print("Done.")
    print("Output dir:", out_dir)
    print("")
    print("Detection stats:")
    for k, v in detection_stats.items():
        print(f"  {k:10s}: {v}")
    print("")
    print("Saved:")
    print("  semantic layers:", layer_dir)
    print("  overlays:", overlay_dir)
    print("  instances:", instances_path)
    print("  summary:", out_dir / "summary.json")


if __name__ == "__main__":
    main()
