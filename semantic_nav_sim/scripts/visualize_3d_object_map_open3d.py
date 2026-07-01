#!/usr/bin/env python3
import argparse
import json
import numpy as np
import open3d as o3d


def load_objects(path):
    with open(path, "r") as f:
        return json.load(f)


def label_color(label):
    """
    根据 label 生成稳定颜色。
    Open3D 使用 RGB，取值 0~1。
    """
    seed = abs(hash(label)) % (2**32)
    rng = np.random.default_rng(seed)
    color = rng.uniform(0.2, 1.0, size=3)
    return color.tolist()


def make_bbox_lineset(bbox_min, bbox_max, color):
    """
    用 3D bbox 的 min/max 生成 Open3D 线框。

    bbox_min = [x_min, y_min, z_min]
    bbox_max = [x_max, y_max, z_max]
    """
    x0, y0, z0 = bbox_min
    x1, y1, z1 = bbox_max

    points = np.array([
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ], dtype=np.float64)

    lines = np.array([
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ], dtype=np.int32)

    colors = np.tile(np.array(color, dtype=np.float64), (lines.shape[0], 1))

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector(colors)

    return line_set


def make_center_sphere(center, color, radius=0.05):
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    sphere.translate(center)
    sphere.paint_uniform_color(color)
    return sphere


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pcd",
        default="outputs/gazebo_fetch_pointcloud/fused_rgbd_gt_pointcloud.ply",
        help="fused RGB-D point cloud"
    )

    parser.add_argument(
        "--objects",
        default="outputs/gazebo_fetch_semantic_object_map/objects_3d_yolo.json",
        help="3D object map json"
    )

    parser.add_argument(
        "--min_conf",
        type=float,
        default=0.15,
        help="minimum mean confidence to visualize"
    )

    parser.add_argument(
        "--min_detections",
        type=int,
        default=1,
        help="minimum detections to visualize"
    )

    args = parser.parse_args()

    print("Loading point cloud:", args.pcd)
    pcd = o3d.io.read_point_cloud(args.pcd)

    if pcd.is_empty():
        raise RuntimeError("Point cloud is empty or failed to load.")

    objects = load_objects(args.objects)

    geometries = [pcd]

    print("Objects shown:")
    shown = 0

    for obj in objects:
        conf = float(obj.get("mean_confidence", 0.0))
        dets = int(obj.get("num_detections", 1))

        if conf < args.min_conf:
            continue

        if dets < args.min_detections:
            continue

        label = obj["label"]
        color = label_color(label)

        bbox_min = np.array(obj["bbox_3d"]["min"], dtype=np.float64)
        bbox_max = np.array(obj["bbox_3d"]["max"], dtype=np.float64)
        center = np.array(obj["center_3d"], dtype=np.float64)

        box = make_bbox_lineset(bbox_min, bbox_max, color)
        sphere = make_center_sphere(center, color, radius=0.04)

        geometries.append(box)
        geometries.append(sphere)

        print(
            f"id={obj['id']:02d} "
            f"label={label:10s} "
            f"dets={dets:2d} "
            f"conf={conf:.3f} "
            f"center={[round(v, 2) for v in center.tolist()]}"
        )

        shown += 1

    print("Total objects:", len(objects))
    print("Shown objects:", shown)
    print()
    print("Open3D controls:")
    print("  left mouse: rotate")
    print("  right mouse / wheel: zoom")
    print("  Ctrl + left mouse: pan")

    o3d.visualization.draw_geometries(geometries)


if __name__ == "__main__":
    main()
