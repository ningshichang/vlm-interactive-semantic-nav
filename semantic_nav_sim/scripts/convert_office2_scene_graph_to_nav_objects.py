import argparse
import json
from pathlib import Path
import numpy as np


LABEL_MAP = {
    "sofa chair": "chair",
    "folded chair": "chair",
    "coffee table": "table",
    "closet door": "door",
    "closet wall": "wall",
    "couch": "sofa",
    "paper bag": "box",
    "tissue box": "box",
    "storage organizer": "cabinet",
}

# 只保留对导航有意义的物体。
# wall / ceiling / poster / outlet / pillow 等视觉物体先忽略，
# 否则 costmap 会非常乱。
KEEP_LABELS = {
    "chair",
    "table",
    "desk",
    "stool",
    "sofa",
    "cabinet",
    "dresser",
    "door",
    "box",
    "floor",
}


def normalize_label(label: str) -> str:
    label = str(label).strip().lower()
    return LABEL_MAP.get(label, label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_graph", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resolution", type=float, default=0.05)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--plane", default="xy", choices=["xy", "xz", "yz"])
    args = parser.parse_args()

    sg_path = Path(args.scene_graph).expanduser()
    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(sg_path, "r", encoding="utf-8") as f:
        sg = json.load(f)

    objects = []
    all_pts = []

    for idx, node in enumerate(sg["nodes"]):
        raw_label = node.get("label", "unknown")
        label = normalize_label(raw_label)

        if label not in KEEP_LABELS:
            continue

        bbox_min = np.asarray(node["bbox_min"], dtype=float)
        bbox_max = np.asarray(node["bbox_max"], dtype=float)

        # 过滤极小/异常 bbox
        size = bbox_max - bbox_min
        if np.any(size <= 0):
            continue

        obj = {
            "id": int(idx),  # 用连续 id，避免原始超大 id 影响后续脚本
            "source_id": str(node.get("id", idx)),
            "label": label,
            "raw_label": raw_label,
            "num_detections": int(node.get("num_detections", 1)),
            "num_points": int(node.get("num_points", 0)),
            "center": node["center"],
            "bbox_3d": {
                "min": bbox_min.tolist(),
                "max": bbox_max.tolist()
            }
        }

        objects.append(obj)
        all_pts.append(bbox_min)
        all_pts.append(bbox_max)

    if len(objects) == 0:
        raise RuntimeError("No navigation-relevant objects were kept.")

    all_pts = np.asarray(all_pts)

    if args.plane == "xy":
        a0, a1 = 0, 1
    elif args.plane == "xz":
        a0, a1 = 0, 2
    else:
        a0, a1 = 1, 2

    min0 = float(all_pts[:, a0].min() - args.margin)
    max0 = float(all_pts[:, a0].max() + args.margin)
    min1 = float(all_pts[:, a1].min() - args.margin)
    max1 = float(all_pts[:, a1].max() + args.margin)

    width = int(np.ceil((max0 - min0) / args.resolution))
    height = int(np.ceil((max1 - min1) / args.resolution))

    # 默认取地图左下角到右上角，后面如果路径不好，再手动调 start/goal
    start_world = [min0 + 0.2 * (max0 - min0), min1 + 0.2 * (max1 - min1)]
    goal_world = [min0 + 0.8 * (max0 - min0), min1 + 0.8 * (max1 - min1)]

    result = {
        "scene_id": sg.get("scene_id", "office2"),
        "source_scene_graph": str(sg_path),
        "projection_plane": args.plane,
        "map_info": {
            "resolution": args.resolution,
            "origin": [min0, min1],
            "width": width,
            "height": height
        },
        "start_world": start_world,
        "goal_world": goal_world,
        "objects": objects
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("Saved:", out_path)
    print("projection_plane:", args.plane)
    print("map width height:", width, height)
    print("num kept objects:", len(objects))

    counts = {}
    for obj in objects:
        counts[obj["label"]] = counts.get(obj["label"], 0) + 1

    print("labels:")
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        print(k, v)

    print("start_world:", start_world)
    print("goal_world:", goal_world)


if __name__ == "__main__":
    main()
