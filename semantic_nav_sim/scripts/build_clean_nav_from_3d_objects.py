import os
import json
import heapq
import argparse
from collections import deque

import numpy as np
import matplotlib.pyplot as plt


FREE = 0
MOVABLE = 180
OBSTACLE = 254


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_label(label):
    return str(label).strip().lower().replace("_", " ")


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


def get_affordance(label, rules):
    label = normalize_label(label)

    passable = set(normalize_label(x) for x in rules.get("passable", []))
    movable = set(normalize_label(x) for x in rules.get("movable", []))
    obstacle = set(normalize_label(x) for x in rules.get("obstacle", []))
    ignore = set(normalize_label(x) for x in rules.get("ignore", []))

    if label in passable:
        return "passable", FREE

    if label in movable:
        return "movable", MOVABLE

    if label in obstacle:
        return "obstacle", OBSTACLE

    if label in ignore:
        return "ignore", None

    return "ignore", None


def build_clean_costmap(scene_data, rules, robot_type):
    map_info = scene_data["map_info"]
    h = map_info["height"]
    w = map_info["width"]

    # 关键：默认全部不可通行，只有 mat/floor/rug/carpet 才打开 free 区域
    costmap = np.ones((h, w), dtype=np.uint8) * OBSTACLE

    robot_rules = rules[robot_type]

    object_infos = []

    for obj in scene_data["objects"]:
        label = normalize_label(obj["label"])
        bbox_2d = bbox_3d_to_bbox_2d(obj, map_info)
        aff, value = get_affordance(label, robot_rules)

        object_infos.append({
            "id": obj["id"],
            "label": label,
            "bbox_3d": obj["bbox_3d"],
            "bbox_2d_projected": bbox_2d,
            "affordance": aff,
            "cost_value": None if value is None else int(value)
        })

    # 先画可通行区域
    for obj in object_infos:
        if obj["affordance"] == "passable":
            add_rect(costmap, obj["bbox_2d_projected"], FREE)

    # 再画可移动物体
    for obj in object_infos:
        if obj["affordance"] == "movable":
            add_rect(costmap, obj["bbox_2d_projected"], MOVABLE)

    # 最后画不可移动障碍物，障碍物优先级最高
    for obj in object_infos:
        if obj["affordance"] == "obstacle":
            add_rect(costmap, obj["bbox_2d_projected"], OBSTACLE)

    return costmap, object_infos


def largest_free_component(costmap):
    h, w = costmap.shape
    visited = np.zeros((h, w), dtype=bool)

    best = []

    for y in range(h):
        for x in range(w):
            if visited[y, x]:
                continue

            if costmap[y, x] >= OBSTACLE:
                visited[y, x] = True
                continue

            q = deque()
            q.append((x, y))
            visited[y, x] = True
            comp = []

            while q:
                cx, cy = q.popleft()
                comp.append((cx, cy))

                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nx = cx + dx
                    ny = cy + dy

                    if not (0 <= nx < w and 0 <= ny < h):
                        continue

                    if visited[ny, nx]:
                        continue

                    visited[ny, nx] = True

                    if costmap[ny, nx] < OBSTACLE:
                        q.append((nx, ny))

            if len(comp) > len(best):
                best = comp

    return best


def choose_start_goal_from_free_space(costmap):
    comp = largest_free_component(costmap)

    if len(comp) < 2:
        raise RuntimeError("没有足够大的 free space，无法选择 start/goal")

    # 选最大连通自由区域中 x 最小和 x 最大的两个点
    comp_sorted = sorted(comp, key=lambda p: p[0])
    start = comp_sorted[int(len(comp_sorted) * 0.05)]
    goal = comp_sorted[int(len(comp_sorted) * 0.95)]

    return start, goal, comp


def cell_cost(v):
    if v >= OBSTACLE:
        return np.inf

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
        return None

    if costmap[goal[1], goal[0]] >= OBSTACLE:
        return None

    neighbors = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)]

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
            "movable_cells": None
        }

    movable_cells = 0

    for x, y in path:
        if MOVABLE <= costmap[y, x] < OBSTACLE:
            movable_cells += 1

    return {
        "success": True,
        "path_length": len(path),
        "movable_cells": movable_cells
    }


def map_to_image(costmap):
    img = np.ones_like(costmap, dtype=float)
    img[costmap == FREE] = 1.0
    img[costmap == MOVABLE] = 0.55
    img[costmap == OBSTACLE] = 0.0
    return img


def draw_clean_map(costmap, path, start, goal, object_infos, save_path):
    img = map_to_image(costmap)

    plt.figure(figsize=(8, 6))
    plt.imshow(img, cmap="gray", origin="upper")

    if path is not None:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        plt.plot(xs, ys, color="red", linewidth=2.5, label="path")
    else:
        plt.text(
            costmap.shape[1] * 0.4,
            costmap.shape[0] * 0.5,
            "No path",
            color="red",
            fontsize=18,
            bbox=dict(facecolor="white", alpha=0.85)
        )

    for obj in object_infos:
        if obj["affordance"] == "ignore":
            continue

        label = obj["label"]
        x1, y1, x2, y2 = obj["bbox_2d_projected"]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        plt.text(
            cx,
            cy,
            label,
            fontsize=7,
            ha="center",
            va="center",
            bbox=dict(facecolor="white", alpha=0.7, linewidth=0)
        )

    plt.scatter([start[0]], [start[1]], marker="o", s=90, color="lime", label="start")
    plt.scatter([goal[0]], [goal[1]], marker="*", s=150, color="yellow", label="goal")

    plt.title("Clean navigation map from ConceptGraphs room1")
    plt.axis("off")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_report(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects", default="data/room1_objects_3d.json")
    parser.add_argument("--rules", default="data/affordance_rules_room1_clean.json")
    parser.add_argument("--robot", default="mobile_manipulator")
    parser.add_argument("--out_dir", default="outputs/room1_clean_nav")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    scene_data = load_json(args.objects)
    rules = load_json(args.rules)

    costmap, object_infos = build_clean_costmap(
        scene_data,
        rules,
        args.robot
    )

    start, goal, free_component = choose_start_goal_from_free_space(costmap)

    path = astar(costmap, start, goal)
    result = analyze_path(costmap, path)

    kept_objects = [obj for obj in object_infos if obj["affordance"] != "ignore"]

    print("Clean room1 navigation result:")
    print(result)
    print("start:", start)
    print("goal:", goal)
    print("free_component_size:", len(free_component))

    print("\nKept navigation objects:")
    for obj in kept_objects:
        print(obj)

    save_report(
        {
            "result": result,
            "start": start,
            "goal": goal,
            "free_component_size": len(free_component),
            "objects": object_infos
        },
        os.path.join(args.out_dir, "clean_nav_report.json")
    )

    draw_clean_map(
        costmap,
        path,
        start,
        goal,
        object_infos,
        os.path.join(args.out_dir, "clean_nav_path.png")
    )

    print("\nSaved:")
    print(os.path.join(args.out_dir, "clean_nav_path.png"))
    print(os.path.join(args.out_dir, "clean_nav_report.json"))


if __name__ == "__main__":
    main()
