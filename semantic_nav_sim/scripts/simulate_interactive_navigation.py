import os
import json
import copy
import argparse
import numpy as np
import matplotlib.pyplot as plt

from build_map_from_3d_objects import (
    FREE,
    MOVABLE,
    UNKNOWN_OBSTACLE,
    OBSTACLE,
    load_json,
    world_to_grid_xy,
    build_costmaps,
    astar,
    analyze_path,
    map_to_image
)


def point_in_bbox_2d(point, bbox):
    x, y = point
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def find_crossed_movable_objects(path, object_infos):
    if path is None:
        return []

    crossed = []

    for obj in object_infos:
        if obj["affordance"] != "movable":
            continue

        bbox = obj["bbox_2d_projected"]
        hit_cells = []

        for p in path:
            if point_in_bbox_2d(p, bbox):
                hit_cells.append(p)

        if len(hit_cells) > 0:
            crossed.append({
                "id": obj["id"],
                "label": obj["label"],
                "bbox_2d_projected": bbox,
                "hit_cell_count": len(hit_cells),
                "action": "move_object_out_of_path"
            })

    return crossed


def remove_moved_objects(scene_data, moved_object_ids):
    """
    仿真“移动物体”动作：
    不再直接删除物体，而是把可移动物体移动到旁边的空闲区域。
    这样第二张图中仍然能看到 chair，只是 chair 已经不再阻挡路径。
    """
    new_scene = copy.deepcopy(scene_data)

    for obj in new_scene["objects"]:
        if obj["id"] in moved_object_ids:
            label = obj["label"].lower()

            if label == "chair":
                # 把 chair 从中间通道移动到左上方空闲区域
                obj["bbox_3d"] = {
                    "min": [1.2, 1.0, 0.0],
                    "max": [2.2, 2.0, 1.0]
                }

            elif label == "box":
                # 把 box 移到右下方空闲区域
                obj["bbox_3d"] = {
                    "min": [8.2, 5.5, 0.0],
                    "max": [8.8, 6.1, 0.6]
                }

    return new_scene


def draw_interaction_result(initial_map,
                            initial_path,
                            updated_map,
                            updated_path,
                            start,
                            goal,
                            object_infos,
                            moved_objects,
                            save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    panels = [
        (
            axes[0],
            initial_map,
            initial_path,
            "Step 1: Semantic plan before interaction"
        ),
        (
            axes[1],
            updated_map,
            updated_path,
            "Step 2: Replan after moving object"
        )
    ]

    moved_ids = set(obj["id"] for obj in moved_objects)

    for ax, costmap, path, title in panels:
        img = map_to_image(costmap)
        ax.imshow(img, cmap="gray", origin="upper")

        if path is not None:
            xs = [p[0] for p in path]
            ys = [p[1] for p in path]
            ax.plot(xs, ys, color="red", linewidth=2.5, label="path")
        else:
            ax.text(
                72,
                70,
                "No path",
                fontsize=18,
                color="red",
                bbox=dict(facecolor="white", alpha=0.85)
            )

        for obj in object_infos:
            label = obj["label"]
            if label == "wall":
                continue

            x1, y1, x2, y2 = obj["bbox_2d_projected"]
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            text = label
            if obj["id"] in moved_ids:
                text = label + "\nMOVE"

            ax.text(
                cx,
                cy,
                text,
                fontsize=8,
                ha="center",
                va="center",
                bbox=dict(facecolor="white", alpha=0.75, linewidth=0)
            )

        ax.scatter([start[0]], [start[1]], marker="o", s=90, color="lime", label="start")
        ax.scatter([goal[0]], [goal[1]], marker="*", s=150, color="yellow", label="goal")
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects", default="data/demo_objects_3d.json")
    parser.add_argument("--rules", default="data/affordance_rules.json")
    parser.add_argument("--robot", default="ground_robot")
    parser.add_argument("--out_dir", default="outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    scene_data = load_json(args.objects)
    rules = load_json(args.rules)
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

    # Step 1: 初始语义地图规划
    occ_map, semantic_map, object_infos = build_costmaps(
        scene_data,
        rules,
        args.robot
    )

    initial_path = astar(semantic_map, start, goal)
    initial_result = analyze_path(semantic_map, initial_path)

    crossed_movable_objects = find_crossed_movable_objects(
        initial_path,
        object_infos
    )

    print("Initial semantic planning result:")
    print(initial_result)

    print("\nCrossed movable objects:")
    for obj in crossed_movable_objects:
        print(obj)

    # Step 2: 模拟移动这些物体
    moved_ids = [obj["id"] for obj in crossed_movable_objects]
    updated_scene = remove_moved_objects(scene_data, moved_ids)

    updated_occ_map, updated_semantic_map, updated_object_infos = build_costmaps(
        updated_scene,
        rules,
        args.robot
    )

    updated_path = astar(updated_occ_map, start, goal)
    updated_result = analyze_path(updated_occ_map, updated_path)

    print("\nReplanning result after moving objects:")
    print(updated_result)

    action_plan = {
        "robot_type": args.robot,
        "start_grid": start,
        "goal_grid": goal,
        "initial_semantic_planning": initial_result,
        "crossed_movable_objects": crossed_movable_objects,
        "actions": [
            {
                "action_type": "move_object",
                "object_id": obj["id"],
                "label": obj["label"],
                "reason": "object lies on the planned path and is movable",
                "expected_effect": "clear the path and replan"
            }
            for obj in crossed_movable_objects
        ],
        "replanning_after_interaction": updated_result
    }

    save_json(
        action_plan,
        os.path.join(args.out_dir, "interaction_plan.json")
    )

    draw_interaction_result(
        semantic_map,
        initial_path,
        updated_occ_map,
        updated_path,
        start,
        goal,
        object_infos,
        crossed_movable_objects,
        os.path.join(args.out_dir, "interactive_navigation_result.png")
    )

    print("\nSaved:")
    print(os.path.join(args.out_dir, "interactive_navigation_result.png"))
    print(os.path.join(args.out_dir, "interaction_plan.json"))


if __name__ == "__main__":
    main()
