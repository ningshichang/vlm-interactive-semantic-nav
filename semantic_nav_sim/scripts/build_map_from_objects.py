import os
import json
import heapq
import argparse
import numpy as np
import matplotlib.pyplot as plt


FREE = 0
MOVABLE = 180
OBSTACLE = 254
UNKNOWN_OBSTACLE = 220


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def add_rect(m, x1, y1, x2, y2, value):
    h, w = m.shape

    x1, x2 = sorted([
        max(0, min(w - 1, int(x1))),
        max(0, min(w - 1, int(x2)))
    ])

    y1, y2 = sorted([
        max(0, min(h - 1, int(y1))),
        max(0, min(h - 1, int(y2)))
    ])

    m[y1:y2 + 1, x1:x2 + 1] = value


def normalize_label(label):
    return label.strip().lower().replace("_", " ")


def build_costmaps(scene_data, rules, robot_type):
    width = scene_data["map_size"]["width"]
    height = scene_data["map_size"]["height"]

    semantic_map = np.zeros((height, width), dtype=np.uint8)

    robot_rules = rules[robot_type]
    passable_set = set(normalize_label(x) for x in robot_rules["passable"])
    movable_set = set(normalize_label(x) for x in robot_rules["movable"])
    obstacle_set = set(normalize_label(x) for x in robot_rules["obstacle"])

    object_infos = []

    for obj in scene_data["objects"]:
        label = normalize_label(obj["label"])
        x1, y1, x2, y2 = obj["bbox_2d"]

        if label in passable_set:
            affordance = "passable"
            value = FREE

        elif label in movable_set:
            affordance = "movable"
            value = MOVABLE

        elif label in obstacle_set:
            affordance = "obstacle"
            value = OBSTACLE

        else:
            affordance = "unknown"
            value = UNKNOWN_OBSTACLE

        add_rect(semantic_map, x1, y1, x2, y2, value)

        object_infos.append({
            "id": obj["id"],
            "label": label,
            "bbox_2d": obj["bbox_2d"],
            "affordance": affordance,
            "cost_value": int(value)
        })

    # 普通 occupancy map：只要不是 free，都视为不可通行障碍物
    occupancy_map = np.zeros_like(semantic_map)
    occupancy_map[semantic_map > FREE] = OBSTACLE

    return occupancy_map, semantic_map, object_infos


def cell_cost(v):
    if v >= OBSTACLE:
        return np.inf

    if v >= UNKNOWN_OBSTACLE:
        return 20.0

    if v >= MOVABLE:
        return 10.0

    return 1.0


def heuristic(a, b):
    return np.hypot(a[0] - b[0], a[1] - b[1])


def astar(costmap, start, goal):
    h, w = costmap.shape

    start = tuple(start)
    goal = tuple(goal)

    if costmap[start[1], start[0]] >= OBSTACLE:
        return None

    if costmap[goal[1], goal[0]] >= OBSTACLE:
        return None

    neighbors = [
        (-1, 0, 1.0), (1, 0, 1.0),
        (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.414), (-1, 1, 1.414),
        (1, -1, 1.414), (1, 1, 1.414)
    ]

    open_set = []
    heapq.heappush(open_set, (0.0, start))

    came_from = {}
    g_score = {start: 0.0}
    visited = set()

    while open_set:
        _, cur = heapq.heappop(open_set)

        if cur in visited:
            continue

        visited.add(cur)

        if cur == goal:
            path = [cur]
            while cur in came_from:
                cur = came_from[cur]
                path.append(cur)
            path.reverse()
            return path

        cx, cy = cur

        for dx, dy, move_cost in neighbors:
            nx, ny = cx + dx, cy + dy

            if not (0 <= nx < w and 0 <= ny < h):
                continue

            extra = cell_cost(costmap[ny, nx])

            if np.isinf(extra):
                continue

            ng = g_score[cur] + move_cost * extra
            nb = (nx, ny)

            if ng < g_score.get(nb, np.inf):
                came_from[nb] = cur
                g_score[nb] = ng
                f = ng + heuristic(nb, goal)
                heapq.heappush(open_set, (f, nb))

    return None


def analyze_path(costmap, path):
    if path is None:
        return {
            "success": False,
            "path_length": None,
            "movable_cells": None,
            "unknown_cells": None
        }

    movable_cells = 0
    unknown_cells = 0

    for x, y in path:
        value = costmap[y, x]

        if MOVABLE <= value < UNKNOWN_OBSTACLE:
            movable_cells += 1

        if UNKNOWN_OBSTACLE <= value < OBSTACLE:
            unknown_cells += 1

    return {
        "success": True,
        "path_length": len(path),
        "movable_cells": movable_cells,
        "unknown_cells": unknown_cells
    }


def map_to_image(costmap):
    img = np.ones_like(costmap, dtype=float)

    img[costmap == FREE] = 1.0
    img[costmap == MOVABLE] = 0.55
    img[costmap == UNKNOWN_OBSTACLE] = 0.35
    img[costmap == OBSTACLE] = 0.0

    return img


def draw_result(costmap, path, start, goal, object_infos, title, save_path):
    img = map_to_image(costmap)

    plt.figure(figsize=(8, 6))
    plt.imshow(img, cmap="gray", origin="upper")

    if path is not None:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        plt.plot(xs, ys, linewidth=2, label="path")
    else:
        plt.text(
            75, 70,
            "No path",
            fontsize=18,
            bbox=dict(facecolor="white", alpha=0.85)
        )

    for obj in object_infos:
        x1, y1, x2, y2 = obj["bbox_2d"]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        label = obj["label"]

        if label not in ["wall"]:
            plt.text(
                cx,
                cy,
                label,
                fontsize=8,
                ha="center",
                va="center",
                bbox=dict(facecolor="white", alpha=0.65, linewidth=0)
            )

    plt.scatter([start[0]], [start[1]], marker="o", s=80, label="start")
    plt.scatter([goal[0]], [goal[1]], marker="*", s=140, label="goal")
    plt.title(title)
    plt.axis("off")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def draw_compare(occ_map, occ_path, semantic_map, semantic_path, start, goal, object_infos, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    panels = [
        (axes[0], occ_map, occ_path, "Baseline: Occupancy Map"),
        (axes[1], semantic_map, semantic_path, "Ours: Object Affordance Costmap")
    ]

    for ax, costmap, path, title in panels:
        img = map_to_image(costmap)
        ax.imshow(img, cmap="gray", origin="upper")

        if path is not None:
            xs = [p[0] for p in path]
            ys = [p[1] for p in path]
            ax.plot(xs, ys, linewidth=2)
        else:
            ax.text(
                75, 70,
                "No path",
                fontsize=18,
                bbox=dict(facecolor="white", alpha=0.85)
            )

        for obj in object_infos:
            x1, y1, x2, y2 = obj["bbox_2d"]
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            label = obj["label"]

            if label not in ["wall"]:
                ax.text(
                    cx,
                    cy,
                    label,
                    fontsize=8,
                    ha="center",
                    va="center",
                    bbox=dict(facecolor="white", alpha=0.65, linewidth=0)
                )

        ax.scatter([start[0]], [start[1]], marker="o", s=80)
        ax.scatter([goal[0]], [goal[1]], marker="*", s=140)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_object_report(object_infos, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(object_infos, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects", default="data/demo_objects.json")
    parser.add_argument("--rules", default="data/affordance_rules.json")
    parser.add_argument("--robot", default="ground_robot")
    parser.add_argument("--out_dir", default="outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    scene_data = load_json(args.objects)
    rules = load_json(args.rules)

    start = scene_data["start"]
    goal = scene_data["goal"]

    occ_map, semantic_map, object_infos = build_costmaps(
        scene_data,
        rules,
        args.robot
    )

    print("Object affordance labels:")
    for obj in object_infos:
        print(obj)

    print("\nPlanning on baseline occupancy map...")
    occ_path = astar(occ_map, start, goal)
    occ_result = analyze_path(occ_map, occ_path)

    print("Planning on semantic costmap...")
    semantic_path = astar(semantic_map, start, goal)
    semantic_result = analyze_path(semantic_map, semantic_path)

    print("\nBaseline occupancy result:")
    print(occ_result)

    print("\nSemantic costmap result:")
    print(semantic_result)

    draw_result(
        occ_map,
        occ_path,
        start,
        goal,
        object_infos,
        "Baseline: Occupancy Map",
        os.path.join(args.out_dir, "objects_baseline_occupancy.png")
    )

    draw_result(
        semantic_map,
        semantic_path,
        start,
        goal,
        object_infos,
        "Ours: Object Affordance Costmap",
        os.path.join(args.out_dir, "objects_semantic_costmap.png")
    )

    draw_compare(
        occ_map,
        occ_path,
        semantic_map,
        semantic_path,
        start,
        goal,
        object_infos,
        os.path.join(args.out_dir, "objects_compare.png")
    )

    save_object_report(
        object_infos,
        os.path.join(args.out_dir, "object_affordance_report.json")
    )

    print("\nSaved:")
    print(os.path.join(args.out_dir, "objects_baseline_occupancy.png"))
    print(os.path.join(args.out_dir, "objects_semantic_costmap.png"))
    print(os.path.join(args.out_dir, "objects_compare.png"))
    print(os.path.join(args.out_dir, "object_affordance_report.json"))


if __name__ == "__main__":
    main()
