import os
import csv
import json
import copy
import numpy as np
import matplotlib.pyplot as plt

from build_map_from_3d_objects import (
    load_json,
    world_to_grid_xy,
    build_costmaps,
    astar,
    analyze_path
)

from simulate_interactive_navigation import (
    find_crossed_movable_objects
)


def move_objects_aside(scene_data, moved_object_ids):
    """
    模拟复合机器人机械臂把可移动物体移到旁边。
    """
    new_scene = copy.deepcopy(scene_data)

    for obj in new_scene["objects"]:
        if obj["id"] in moved_object_ids:
            label = obj["label"].lower()

            if label == "chair":
                obj["bbox_3d"] = {
                    "min": [1.2, 1.0, 0.0],
                    "max": [2.2, 2.0, 1.0]
                }

            elif label == "box":
                obj["bbox_3d"] = {
                    "min": [8.2, 5.5, 0.0],
                    "max": [8.8, 6.1, 0.6]
                }

    return new_scene


def safe_value(v):
    if v is None:
        return ""
    return v


def run_one_planning(scene_data, rules, robot_type):
    map_info = scene_data["map_info"]

    start = world_to_grid_xy(
        scene_data["start_world"][0],
        scene_data["start_world"][1],
        map_info
    )

    goal = world_to_grid_xy(
        scene_data["goal_world"][0],
        scene_data["goal_world"][1],
        map_info
    )

    occ_map, sem_map, object_infos = build_costmaps(
        scene_data,
        rules,
        robot_type
    )

    path = astar(sem_map, start, goal)
    result = analyze_path(sem_map, path)

    return {
        "path": path,
        "result": result,
        "semantic_map": sem_map,
        "object_infos": object_infos,
        "start": start,
        "goal": goal
    }


def main():
    objects_path = "data/demo_objects_3d.json"
    rules_path = "data/affordance_rules_composite.json"
    out_dir = "outputs/summary"
    os.makedirs(out_dir, exist_ok=True)

    scene_data = load_json(objects_path)
    rules = load_json(rules_path)

    rows = []

    # 1. 普通移动底盘
    base_run = run_one_planning(
        scene_data,
        rules,
        "mobile_base_only"
    )

    base_result = base_run["result"]

    rows.append({
        "method": "Mobile base only",
        "robot_type": "mobile_base_only",
        "stage": "planning",
        "success": base_result["success"],
        "path_length": base_result["path_length"],
        "movable_cells": base_result["movable_cells"],
        "unknown_cells": base_result["unknown_cells"],
        "action_count": 0,
        "moved_objects": ""
    })

    # 2. 复合机器人：交互前语义规划
    manip_run = run_one_planning(
        scene_data,
        rules,
        "mobile_manipulator"
    )

    manip_result = manip_run["result"]

    crossed = find_crossed_movable_objects(
        manip_run["path"],
        manip_run["object_infos"]
    )

    moved_ids = [obj["id"] for obj in crossed]
    moved_labels = [obj["label"] for obj in crossed]

    rows.append({
        "method": "Affordance-aware planning",
        "robot_type": "mobile_manipulator",
        "stage": "before_interaction",
        "success": manip_result["success"],
        "path_length": manip_result["path_length"],
        "movable_cells": manip_result["movable_cells"],
        "unknown_cells": manip_result["unknown_cells"],
        "action_count": len(crossed),
        "moved_objects": ",".join(moved_labels)
    })

    # 3. 复合机器人：移动物体后重规划
    updated_scene = move_objects_aside(scene_data, moved_ids)

    replanning_run = run_one_planning(
        updated_scene,
        rules,
        "mobile_manipulator"
    )

    replanning_result = replanning_run["result"]

    rows.append({
        "method": "Interactive replanning",
        "robot_type": "mobile_manipulator",
        "stage": "after_interaction",
        "success": replanning_result["success"],
        "path_length": replanning_result["path_length"],
        "movable_cells": replanning_result["movable_cells"],
        "unknown_cells": replanning_result["unknown_cells"],
        "action_count": len(crossed),
        "moved_objects": ",".join(moved_labels)
    })

    # 保存 CSV
    csv_path = os.path.join(out_dir, "experiment_summary.csv")
    fieldnames = [
        "method",
        "robot_type",
        "stage",
        "success",
        "path_length",
        "movable_cells",
        "unknown_cells",
        "action_count",
        "moved_objects"
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow({
                k: safe_value(row[k])
                for k in fieldnames
            })

    # 保存 JSON
    json_path = os.path.join(out_dir, "experiment_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    # 画图：路径长度对比
    labels = []
    path_lengths = []
    success_values = []

    for row in rows:
        labels.append(row["stage"])
        success_values.append(1 if row["success"] else 0)

        if row["path_length"] is None:
            path_lengths.append(0)
        else:
            path_lengths.append(row["path_length"])

    plt.figure(figsize=(8, 5))
    x = np.arange(len(labels))
    plt.bar(x, path_lengths)
    plt.xticks(x, labels, rotation=15)
    plt.ylabel("Path length")
    plt.title("Path Length Comparison")
    plt.tight_layout()
    fig_path = os.path.join(out_dir, "experiment_path_length.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()

    # 画图：是否成功
    plt.figure(figsize=(8, 5))
    plt.bar(x, success_values)
    plt.xticks(x, labels, rotation=15)
    plt.ylabel("Success")
    plt.ylim(0, 1.2)
    plt.title("Navigation Success Comparison")
    plt.tight_layout()
    success_fig_path = os.path.join(out_dir, "experiment_success.png")
    plt.savefig(success_fig_path, dpi=200)
    plt.close()

    print("Experiment summary:")
    for row in rows:
        print(row)

    print("\nSaved:")
    print(csv_path)
    print(json_path)
    print(fig_path)
    print(success_fig_path)


if __name__ == "__main__":
    main()
