import json
import os
import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="/home/nsc/ConceptGraphs_data/Replica/room1/scene_graph_ram_accumu_samvitb.json",
        help="ConceptGraphs scene graph json path"
    )

    parser.add_argument(
        "--output",
        default="outputs/map_build/room1_objects_3d_nav.json",
        help="normalized 3D object output json"
    )

    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    nodes = data["nodes"]

    print("Number of nodes in scene graph:", len(nodes))

    objects = []

    for node in nodes:
        obj_id = node["id"]
        label = str(node.get("label", "unknown")).strip().lower()

        if "bbox_min" not in node or "bbox_max" not in node:
            print(f"[WARN] skip object {obj_id}, label={label}, no bbox_min/bbox_max")
            continue

        bbox_min = np.array(node["bbox_min"], dtype=float)
        bbox_max = np.array(node["bbox_max"], dtype=float)

        # 确保 min/max 顺序正确
        mn = np.minimum(bbox_min, bbox_max)
        mx = np.maximum(bbox_min, bbox_max)

        center = ((mn + mx) / 2.0).tolist()
        size = (mx - mn).tolist()

        obj = {
            "id": int(obj_id),
            "label": label,
            "raw_label": label,

            "bbox_3d": {
                "min": mn.tolist(),
                "max": mx.tolist()
            },

            "center_3d": center,
            "size_3d": size,

            "num_detections": node.get("num_detections", None),
            "num_points": node.get("num_points", None)
        }

        objects.append(obj)

        print(
            f"[OK] id={obj_id:>2}  "
            f"label={label:<15}  "
            f"min={mn.tolist()}  "
            f"max={mx.tolist()}"
        )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(objects, f, indent=2, ensure_ascii=False)

    print("\nSaved:", args.output)
    print("Number of valid objects:", len(objects))


if __name__ == "__main__":
    main()
