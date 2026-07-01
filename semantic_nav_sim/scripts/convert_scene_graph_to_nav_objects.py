import os
import json
import argparse
import numpy as np


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def compute_map_info(nodes, resolution=0.05, margin=0.5):
    """
    根据所有 object bbox 自动确定 2D map 范围。
    注意：这里先用 x-y 平面作为导航平面。
    如果后面发现坐标轴不对，再改成 x-z 平面。
    """

    mins = []
    maxs = []

    for node in nodes:
        bbox_min = np.array(node["bbox_min"], dtype=float)
        bbox_max = np.array(node["bbox_max"], dtype=float)

        mins.append(bbox_min)
        maxs.append(bbox_max)

    mins = np.vstack(mins)
    maxs = np.vstack(maxs)

    x_min = float(np.min(mins[:, 0]) - margin)
    y_min = float(np.min(mins[:, 1]) - margin)

    x_max = float(np.max(maxs[:, 0]) + margin)
    y_max = float(np.max(maxs[:, 1]) + margin)

    width = int(np.ceil((x_max - x_min) / resolution)) + 1
    height = int(np.ceil((y_max - y_min) / resolution)) + 1

    return {
        "width": width,
        "height": height,
        "resolution": resolution,
        "origin": [x_min, y_min],
        "x_range": [x_min, x_max],
        "y_range": [y_min, y_max],
        "projection_plane": "xy"
    }


def choose_start_goal(map_info):
    """
    先自动选一个左侧到右侧的 start/goal。
    这只是为了让导航模块先跑通。
    后面可以改成语义目标，例如 go to plant / go to closet。
    """

    x_min, x_max = map_info["x_range"]
    y_min, y_max = map_info["y_range"]

    y_mid = (y_min + y_max) / 2.0

    start_world = [
        x_min + 0.15 * (x_max - x_min),
        y_mid
    ]

    goal_world = [
        x_min + 0.85 * (x_max - x_min),
        y_mid
    ]

    return start_world, goal_world


def convert_scene_graph(scene_graph_path, output_path, resolution=0.05, margin=0.5):
    sg = load_json(scene_graph_path)

    if "nodes" not in sg:
        raise ValueError("scene graph json 中没有 nodes 字段")

    nodes = sg["nodes"]

    map_info = compute_map_info(
        nodes,
        resolution=resolution,
        margin=margin
    )

    start_world, goal_world = choose_start_goal(map_info)

    objects = []

    for node in nodes:
        label = str(node.get("label", "unknown")).lower()

        bbox_min = [float(v) for v in node["bbox_min"]]
        bbox_max = [float(v) for v in node["bbox_max"]]

        obj = {
            "id": int(node.get("id", len(objects))),
            "label": label,
            "num_detections": int(node.get("num_detections", 0)),
            "num_points": int(node.get("num_points", 0)),
            "center": [float(v) for v in node.get("center", [0, 0, 0])],
            "bbox_3d": {
                "min": bbox_min,
                "max": bbox_max
            },
            "size": [float(v) for v in node.get("size", [0, 0, 0])]
        }

        objects.append(obj)

    nav_data = {
        "scene_id": sg.get("scene_id", "unknown_scene"),
        "source_scene_graph": scene_graph_path,
        "map_info": map_info,
        "start_world": start_world,
        "goal_world": goal_world,
        "objects": objects
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    save_json(nav_data, output_path)

    print("Converted scene graph to nav objects")
    print("source:", scene_graph_path)
    print("output:", output_path)
    print("num objects:", len(objects))
    print("map_info:", map_info)
    print("start_world:", start_world)
    print("goal_world:", goal_world)

    labels = {}
    for obj in objects:
        labels[obj["label"]] = labels.get(obj["label"], 0) + 1

    print("labels:")
    for k, v in sorted(labels.items(), key=lambda x: (-x[1], x[0])):
        print(f"  {k}: {v}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scene_graph",
        default=os.path.expanduser("~/ConceptGraphs_data/Replica/room1/scene_graph_ram_accumu_samvitb.json")
    )
    parser.add_argument(
        "--output",
        default="data/room1_objects_3d.json"
    )
    parser.add_argument("--resolution", type=float, default=0.05)
    parser.add_argument("--margin", type=float, default=0.5)
    args = parser.parse_args()

    convert_scene_graph(
        scene_graph_path=args.scene_graph,
        output_path=args.output,
        resolution=args.resolution,
        margin=args.margin
    )


if __name__ == "__main__":
    main()
