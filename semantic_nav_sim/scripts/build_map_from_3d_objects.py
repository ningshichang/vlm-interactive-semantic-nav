import os
import json
import heapq
import argparse
import numpy as np
import matplotlib.pyplot as plt


FREE = 0
MOVABLE = 180
UNKNOWN_OBSTACLE = 220
OBSTACLE = 254


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_label(label):
    return label.strip().lower().replace("_", " ")


def world_to_grid_xy(x, y, map_info):
    resolution = map_info["resolution"]
    origin_x, origin_y = map_info["origin"]

    gx = int(round((x - origin_x) / resolution))
    gy = int(round((y - origin_y) / resolution))

    gx = max(0, min(map_info["width"] - 1, gx))
    gy = max(0, min(map_info["height"] - 1, gy))

    return gx, gy


def bbox_3d_to_bbox_2d(obj, map_info):
    bbox = obj["bbox_3d"]
    x1, y1, _ = bbox["min"]
    x2, y2, _ = bbox["max"]

    gx1, gy1 = world_to_grid_xy(x1, y1, map_info)
    gx2, gy2 = world_to_grid_xy(x2, y2, map_info)

    return [
        min(gx1, gx2),
        min(gy1, gy2),
        max(gx1, gx2),
        max(gy1, gy2)
    ]


def add_rect(m, bbox, value):
    x1, y1, x2, y2 = bbox
    h, w = m.shape

    x1 = max(0, min(w - 1, int(x1)))
    x2 = max(0, min(w - 1, int(x2)))
    y1 = max(0, min(h - 1, int(y1)))
    y2 = max(0, min(h - 1, int(y2)))

    x1, x2 = sorted([x1, x2])
    y1, y2 = sorted([y1, y2])

    m[y1:y2 + 1, x1:x2 + 1] = value


def label_to_affordance(label, robot_rules):
    label = normalize_label(label)

    passable = set(normalize_label(x) for x in robot_rules["passable"])
    movable = set(normalize_label(x) for x in robot_rules["movable"])
    obstacle = set(normalize_label(x) for x in robot_rules["obstacle"])

    if label in passable:
        return "passable", FREE

    if label in movable:
        return "movable", MOVABLE

    if label in obstacle:
        return "obstacle", OBSTACLE

    return "unknown", UNKNOWN_OBSTACLE


def build_costmaps(scene_data, rules, robot_type):
    map_info = scene_data["map_info"]
    width = map_info["width"]
    height = map_info["height"]

    semantic_map = np.zeros((height, width), dtype=np.uint8)
    robot_rules = rules[robot_type]

    object_infos = []

    # 先计算所有物体的投影和属性
    for obj in scene_data["objects"]:
        label = normalize_label(obj["label"])
        bbox_2d = bbox_3d_to_bbox_2d(obj, map_info)
        affordance, value = label_to_affordance(label, robot_rules)

        object_infos.append({
            "id": obj["id"],
            "label": label,
            "bbox_3d": obj["bbox_3d"],
            "bbox_2d_projected": bbox_2d,
            "affordance": affordance,
            "cost_value": int(value)
        })

    # 先画不可移动障碍物
    for obj in object_infos:
        if obj["affordance"] == "obstacle":
            add_rect(semantic_map, obj["bbox_2d_projected"], OBSTACLE)

    # 再画未知障碍物
    for obj in object_infos:
        if obj["affordance"] == "unknown":
            add_rect(semantic_map, obj["bbox_2d_projected"], UNKNOWN_OBSTACLE)

    # 最后画可移动物体，确保 chair/box 是高代价可通过区域
    for obj in object_infos:
        if obj["affordance"] == "movable":
            add_rect(semantic_map, obj["bbox_2d_projected"], MOVABLE)

    # 普通 occupancy map：所有非 free 都是绝对障碍物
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
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(costmap, start, goal):
    h, w = costmap.shape
    start = tuple(start)
    goal = tuple(goal)

    if costmap[start[1], start[0]] >= OBSTACLE:
        print("Start is inside obstacle:", start, costmap[start[1], start[0]])
        return None

    if costmap[goal[1], goal[0]] >= OBSTACLE:
        print("Goal is inside obstacle:", goal, costmap[goal[1], goal[0]])
        return None

    # 只用 4 邻域，避免斜穿角
    neighbors = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0)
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
            nx = cx + dx
            ny = cy + dy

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


def draw_compare(occ_map, occ_path, semantic_map, semantic_path, start, goal, object_infos, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    panels = [
        (axes[0], occ_map, occ_path, "Baseline: Occupancy Map"),
        (axes[1], semantic_map, semantic_path, "Ours: 3D Object Affordance Costmap")
    ]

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

            ax.text(
                cx,
                cy,
                label,
                fontsize=8,
                ha="center",
                va="center",
                bbox=dict(facecolor="white", alpha=0.7, linewidth=0)
            )

        ax.scatter([start[0]], [start[1]], marker="o", s=90, color="lime", label="start")
        ax.scatter([goal[0]], [goal[1]], marker="*", s=150, color="yellow", label="goal")
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_report(object_infos, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(object_infos, f, indent=2, ensure_ascii=False)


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

    occ_map, semantic_map, object_infos = build_costmaps(
        scene_data,
        rules,
        args.robot
    )

    print("Projected object affordance labels:")
    for obj in object_infos:
        print(obj)

    print("\nStart grid:", start, "value:", semantic_map[start[1], start[0]])
    print("Goal grid:", goal, "value:", semantic_map[goal[1], goal[0]])

    print("\nPlanning on baseline occupancy map...")
    occ_path = astar(occ_map, start, goal)
    occ_result = analyze_path(occ_map, occ_path)

    print("Planning on 3D-object semantic costmap...")
    semantic_path = astar(semantic_map, start, goal)
    semantic_result = analyze_path(semantic_map, semantic_path)

    print("\nBaseline occupancy result:")
    print(occ_result)

    print("\n3D-object semantic costmap result:")
    print(semantic_result)

    draw_compare(
        occ_map,
        occ_path,
        semantic_map,
        semantic_path,
        start,
        goal,
        object_infos,
        os.path.join(args.out_dir, "objects_3d_compare.png")
    )

    save_report(
        object_infos,
        os.path.join(args.out_dir, "object_affordance_3d_report.json")
    )

    print("\nSaved:")
    print(os.path.join(args.out_dir, "objects_3d_compare.png"))
    print(os.path.join(args.out_dir, "object_affordance_3d_report.json"))


if __name__ == "__main__":
    main()
