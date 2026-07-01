import json
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt


def world_to_grid(x, y, origin_x, origin_y, resolution):
    gx = int((x - origin_x) / resolution)
    gy = int((y - origin_y) / resolution)
    return gx, gy


def assign_label_id(labels):
    """
    给不同语义类别分配整数 id。
    0 保留给 free。
    """
    label_to_id = {"free": 0}

    for label in sorted(set(labels)):
        if label not in label_to_id:
            label_to_id[label] = len(label_to_id)

    return label_to_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="outputs/map_build/room1_objects_3d_nav.json",
        help="normalized 3D objects json"
    )
    parser.add_argument(
        "--out_dir",
        default="outputs/map_build",
        help="output directory"
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=0.05,
        help="map resolution, meter per cell"
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=1.0,
        help="map boundary margin in meters"
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.input, "r", encoding="utf-8") as f:
        objects = json.load(f)

    if len(objects) == 0:
        raise ValueError("No objects found.")

    # 1. 根据所有物体 bbox 自动确定地图范围
    xs = []
    ys = []

    for obj in objects:
        mn = obj["bbox_3d"]["min"]
        mx = obj["bbox_3d"]["max"]
        xs.extend([mn[0], mx[0]])
        ys.extend([mn[1], mx[1]])

    min_x = min(xs) - args.margin
    max_x = max(xs) + args.margin
    min_y = min(ys) - args.margin
    max_y = max(ys) + args.margin

    width = int(np.ceil((max_x - min_x) / args.resolution))
    height = int(np.ceil((max_y - min_y) / args.resolution))

    origin_x = min_x
    origin_y = min_y

    print("Map info:")
    print("  origin_x:", origin_x)
    print("  origin_y:", origin_y)
    print("  width:", width)
    print("  height:", height)
    print("  resolution:", args.resolution)

    labels = [obj["label"] for obj in objects]
    label_to_id = assign_label_id(labels)

    semantic_grid = np.zeros((height, width), dtype=np.int32)
    object_id_grid = -np.ones((height, width), dtype=np.int32)

    projected_objects = []

    # 2. 每个 3D bbox 投影到 2D grid
    for obj in objects:
        obj_id = int(obj["id"])
        label = obj["label"]
        label_id = label_to_id[label]

        mn = obj["bbox_3d"]["min"]
        mx = obj["bbox_3d"]["max"]

        x_min, y_min = mn[0], mn[1]
        x_max, y_max = mx[0], mx[1]

        gx_min, gy_min = world_to_grid(x_min, y_min, origin_x, origin_y, args.resolution)
        gx_max, gy_max = world_to_grid(x_max, y_max, origin_x, origin_y, args.resolution)

        gx_min, gx_max = sorted([gx_min, gx_max])
        gy_min, gy_max = sorted([gy_min, gy_max])

        gx_min = max(0, min(width - 1, gx_min))
        gx_max = max(0, min(width - 1, gx_max))
        gy_min = max(0, min(height - 1, gy_min))
        gy_max = max(0, min(height - 1, gy_max))

        # 防止 bbox 太小导致没有面积
        if gx_max <= gx_min:
            gx_max = min(width - 1, gx_min + 1)
        if gy_max <= gy_min:
            gy_max = min(height - 1, gy_min + 1)

        semantic_grid[gy_min:gy_max + 1, gx_min:gx_max + 1] = label_id
        object_id_grid[gy_min:gy_max + 1, gx_min:gx_max + 1] = obj_id

        new_obj = dict(obj)
        new_obj["bbox_2d_projected"] = [gx_min, gy_min, gx_max, gy_max]
        new_obj["label_id"] = label_id

        projected_objects.append(new_obj)

    # 3. 保存 npy 和 json
    np.save(os.path.join(args.out_dir, "semantic_grid.npy"), semantic_grid)
    np.save(os.path.join(args.out_dir, "object_id_grid.npy"), object_id_grid)

    with open(os.path.join(args.out_dir, "objects_2d_projected.json"), "w", encoding="utf-8") as f:
        json.dump(projected_objects, f, indent=2, ensure_ascii=False)

    map_meta = {
        "origin_x": origin_x,
        "origin_y": origin_y,
        "resolution": args.resolution,
        "width": width,
        "height": height,
        "label_to_id": label_to_id
    }

    with open(os.path.join(args.out_dir, "map_meta.json"), "w", encoding="utf-8") as f:
        json.dump(map_meta, f, indent=2, ensure_ascii=False)

    # 4. 保存可视化图片
    plt.figure(figsize=(8, 8))
    plt.imshow(semantic_grid, origin="lower")
    plt.title("2D Semantic Map from 3D Object Map")
    plt.xlabel("grid x")
    plt.ylabel("grid y")

    # 标注前若干个物体的 label，避免图太乱
    for obj in projected_objects:
        gx1, gy1, gx2, gy2 = obj["bbox_2d_projected"]
        cx = (gx1 + gx2) / 2
        cy = (gy1 + gy2) / 2
        plt.text(cx, cy, obj["label"], fontsize=6, ha="center", va="center")

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "semantic_map.png"), dpi=200)
    plt.close()

    print("Saved:")
    print(" ", os.path.join(args.out_dir, "semantic_grid.npy"))
    print(" ", os.path.join(args.out_dir, "object_id_grid.npy"))
    print(" ", os.path.join(args.out_dir, "objects_2d_projected.json"))
    print(" ", os.path.join(args.out_dir, "semantic_map.png"))
    print(" ", os.path.join(args.out_dir, "map_meta.json"))
    print("Number of projected objects:", len(projected_objects))


if __name__ == "__main__":
    main()
