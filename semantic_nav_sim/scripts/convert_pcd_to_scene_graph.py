import argparse
import gzip
import json
import pickle
from pathlib import Path

import numpy as np


def to_np(x):
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x
    try:
        return np.asarray(x)
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pcd", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--scene_id", default="office2")
    parser.add_argument("--edge_dist", type=float, default=1.2)
    args = parser.parse_args()

    pcd_path = Path(args.pcd).expanduser()
    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(pcd_path, "rb") as f:
        data = pickle.load(f)

    objects = data["objects"] if isinstance(data, dict) and "objects" in data else data

    nodes = []
    for i, obj in enumerate(objects):
        label = obj.get("class_name", "unknown")
        if isinstance(label, list):
            label = label[0] if label else "unknown"

        pcd_np = to_np(obj.get("pcd_np", None))

        if pcd_np is None or pcd_np.size == 0:
            bbox_np = to_np(obj.get("bbox_np", None))
            if bbox_np is not None and bbox_np.size > 0:
                pts = bbox_np.reshape(-1, 3)
            else:
                continue
        else:
            pts = pcd_np.reshape(-1, 3)

        bbox_min = pts.min(axis=0)
        bbox_max = pts.max(axis=0)
        center = (bbox_min + bbox_max) / 2.0
        size = bbox_max - bbox_min

        nodes.append({
            "id": int(obj.get("id", i)),
            "label": str(label),
            "num_detections": int(obj.get("num_detections", 1)),
            "num_points": int(obj.get("n_points", len(pts))),
            "center": center.tolist(),
            "bbox_min": bbox_min.tolist(),
            "bbox_max": bbox_max.tolist(),
            "size": size.tolist(),
        })

    edges = []
    for a in range(len(nodes)):
        for b in range(a + 1, len(nodes)):
            ca = np.asarray(nodes[a]["center"])
            cb = np.asarray(nodes[b]["center"])
            dist = float(np.linalg.norm(ca - cb))

            if dist <= args.edge_dist:
                dz = cb[2] - ca[2]
                if abs(dz) > 0.35:
                    relation = "below" if dz > 0 else "above"
                else:
                    relation = "near"

                edges.append({
                    "source": nodes[a]["id"],
                    "target": nodes[b]["id"],
                    "relation": relation,
                    "score": 1.0 / (dist + 1e-6),
                    "distance": dist,
                })

    scene_graph = {
        "scene_id": args.scene_id,
        "source_result": str(pcd_path),
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "nodes": nodes,
        "edges": edges,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(scene_graph, f, indent=2, ensure_ascii=False)

    print("Saved scene graph:", out_path)
    print("num_nodes:", len(nodes))
    print("num_edges:", len(edges))

    labels = {}
    for n in nodes:
        labels[n["label"]] = labels.get(n["label"], 0) + 1

    print("top labels:")
    for k, v in sorted(labels.items(), key=lambda x: -x[1])[:30]:
        print(k, v)


if __name__ == "__main__":
    main()
