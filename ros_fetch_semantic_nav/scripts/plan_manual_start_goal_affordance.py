#!/usr/bin/env python3
import os
import re
import json
import math
import heapq
import argparse

import cv2
import yaml
import numpy as np


FREE = 0
MOVABLE = 1
OBSTACLE = 2
UNKNOWN = 3


def parse_map_yaml(yaml_path):
    with open(yaml_path, "r") as f:
        text = f.read()

    resolution_match = re.search(r"resolution:\s*([0-9eE\.\+\-]+)", text)
    origin_match = re.search(r"origin:\s*\[([^\]]+)\]", text)

    if resolution_match is None or origin_match is None:
        raise RuntimeError(f"Failed to parse map yaml: {yaml_path}")

    resolution = float(resolution_match.group(1))
    origin = [float(x.strip()) for x in origin_match.group(1).split(",")]

    return resolution, origin[0], origin[1]


def map_xy_to_grid_rc(x, y, resolution, origin_x, origin_y):
    c = int(math.floor((x - origin_x) / resolution))
    r = int(math.floor((y - origin_y) / resolution))
    return r, c


def grid_rc_to_map_xy(r, c, resolution, origin_x, origin_y):
    x = origin_x + (c + 0.5) * resolution
    y = origin_y + (r + 0.5) * resolution
    return x, y


def nearest_passable_cell(target, passable_mask, max_radius=30):
    tr, tc = target
    h, w = passable_mask.shape

    best = None
    best_d2 = None

    for radius in range(max_radius + 1):
        r0 = max(0, tr - radius)
        r1 = min(h - 1, tr + radius)
        c0 = max(0, tc - radius)
        c1 = min(w - 1, tc + radius)

        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if not passable_mask[r, c]:
                    continue

                d2 = (r - tr) ** 2 + (c - tc) ** 2
                if best is None or d2 < best_d2:
                    best = (r, c)
                    best_d2 = d2

        if best is not None:
            return best

    return None


def reconstruct(parent, goal):
    path = [goal]
    cur = goal

    while cur in parent:
        cur = parent[cur]
        path.append(cur)

    path.reverse()
    return path


def astar(class_grid, start, goal, allow_movable=False, movable_extra_cost=1.0):
    h, w = class_grid.shape

    def passable(r, c):
        cls = class_grid[r, c]
        if cls == FREE:
            return True
        if allow_movable and cls == MOVABLE:
            return True
        return False

    if not passable(*start) or not passable(*goal):
        return None, None

    moves = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2)),
        (-1, 1, math.sqrt(2)),
        (1, -1, math.sqrt(2)),
        (1, 1, math.sqrt(2)),
    ]

    def heuristic(a, b):
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

    open_heap = []
    heapq.heappush(open_heap, (heuristic(start, goal), 0.0, start))

    parent = {}
    g_score = {start: 0.0}
    closed = set()

    while open_heap:
        _, g, cur = heapq.heappop(open_heap)

        if cur in closed:
            continue

        if cur == goal:
            return reconstruct(parent, goal), g

        closed.add(cur)
        r, c = cur

        for dr, dc, base_cost in moves:
            nr = r + dr
            nc = c + dc

            if nr < 0 or nr >= h or nc < 0 or nc >= w:
                continue

            if not passable(nr, nc):
                continue

            step_cost = base_cost

            if class_grid[nr, nc] == MOVABLE:
                step_cost += movable_extra_cost

            ng = g + step_cost
            nxt = (nr, nc)

            if nxt not in g_score or ng < g_score[nxt]:
                g_score[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(open_heap, (ng + heuristic(nxt, goal), ng, nxt))

    return None, None


def path_crosses_movable(path, movable_mask, object_id_grid):
    if path is None:
        return False, 0, []

    hit_cells = 0
    object_ids = set()

    for r, c in path:
        if movable_mask[r, c]:
            hit_cells += 1
            oid = int(object_id_grid[r, c])
            object_ids.add(oid)

    return hit_cells > 0, hit_cells, sorted(list(object_ids))


def draw_path(canvas, path, color, thickness=2):
    if path is None or len(path) < 2:
        return

    for p1, p2 in zip(path[:-1], path[1:]):
        r1, c1 = p1
        r2, c2 = p2
        cv2.line(canvas, (c1, r1), (c2, r2), color, thickness, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--poses_yaml",
        default=os.path.expanduser("~/fetch_ws/src/fetch_semantic_nav/config/soccer_start_goal_poses.yaml")
    )

    parser.add_argument(
        "--affordance_dir",
        default=os.path.expanduser("~/concept-graphs/semantic_nav_sim/outputs/final_soccer_affordance_map")
    )

    parser.add_argument(
        "--map_yaml",
        default=os.path.expanduser("~/concept-graphs/semantic_nav_sim/outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml")
    )

    parser.add_argument(
        "--out_dir",
        default=os.path.expanduser("~/fetch_ws/src/fetch_semantic_nav/debug/manual_start_goal_planning")
    )

    parser.add_argument("--movable_extra_cost", type=float, default=1.0)

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    class_grid = np.load(os.path.join(args.affordance_dir, "affordance_class_grid.npy"))

    object_id_path = os.path.join(args.affordance_dir, "object_id_grid.npy")
    if os.path.exists(object_id_path):
        object_id_grid = np.load(object_id_path)
    else:
        object_id_grid = np.full(class_grid.shape, -1, dtype=np.int32)

    with open(args.poses_yaml, "r") as f:
        poses = yaml.safe_load(f)["poses"]

    start_pose = poses["start"]
    goal_pose = poses["goal"]

    resolution, origin_x, origin_y = parse_map_yaml(args.map_yaml)

    start_rc_raw = map_xy_to_grid_rc(
        start_pose["x"],
        start_pose["y"],
        resolution,
        origin_x,
        origin_y
    )

    goal_rc_raw = map_xy_to_grid_rc(
        goal_pose["x"],
        goal_pose["y"],
        resolution,
        origin_x,
        origin_y
    )

    h, w = class_grid.shape

    free_mask = class_grid == FREE
    movable_mask = class_grid == MOVABLE
    obstacle_mask = class_grid == OBSTACLE
    unknown_mask = class_grid == UNKNOWN

    baseline_passable = free_mask
    affordance_passable = free_mask | movable_mask

    start_rc = nearest_passable_cell(start_rc_raw, affordance_passable, max_radius=40)
    goal_rc = nearest_passable_cell(goal_rc_raw, affordance_passable, max_radius=40)

    if start_rc is None:
        raise RuntimeError(f"Cannot find passable start near {start_rc_raw}")

    if goal_rc is None:
        raise RuntimeError(f"Cannot find passable goal near {goal_rc_raw}")

    baseline_path, baseline_cost = astar(
        class_grid,
        start_rc,
        goal_rc,
        allow_movable=False,
        movable_extra_cost=args.movable_extra_cost
    )

    affordance_path, affordance_cost = astar(
        class_grid,
        start_rc,
        goal_rc,
        allow_movable=True,
        movable_extra_cost=args.movable_extra_cost
    )

    baseline_cross, baseline_hit, baseline_oids = path_crosses_movable(
        baseline_path,
        movable_mask,
        object_id_grid
    )

    affordance_cross, affordance_hit, affordance_oids = path_crosses_movable(
        affordance_path,
        movable_mask,
        object_id_grid
    )

    start_xy_adjusted = grid_rc_to_map_xy(start_rc[0], start_rc[1], resolution, origin_x, origin_y)
    goal_xy_adjusted = grid_rc_to_map_xy(goal_rc[0], goal_rc[1], resolution, origin_x, origin_y)

    result = {
        "poses_yaml": args.poses_yaml,
        "map_yaml": args.map_yaml,
        "affordance_dir": args.affordance_dir,
        "resolution": resolution,
        "origin": [origin_x, origin_y],
        "start_pose_map": start_pose,
        "goal_pose_map": goal_pose,
        "start_rc_raw": list(start_rc_raw),
        "goal_rc_raw": list(goal_rc_raw),
        "start_rc_used": list(start_rc),
        "goal_rc_used": list(goal_rc),
        "start_xy_used": list(start_xy_adjusted),
        "goal_xy_used": list(goal_xy_adjusted),
        "baseline_success": baseline_path is not None,
        "baseline_cost": baseline_cost,
        "baseline_path_length_cells": None if baseline_path is None else len(baseline_path),
        "baseline_crosses_movable": baseline_cross,
        "baseline_cross_movable_cells": baseline_hit,
        "baseline_cross_object_ids": baseline_oids,
        "affordance_success": affordance_path is not None,
        "affordance_cost": affordance_cost,
        "affordance_path_length_cells": None if affordance_path is None else len(affordance_path),
        "affordance_crosses_movable": affordance_cross,
        "affordance_cross_movable_cells": affordance_hit,
        "affordance_cross_object_ids": affordance_oids,
        "note": "This result uses manually selected start/goal poses. It does not use Gazebo model_states."
    }

    out_json = os.path.join(args.out_dir, "manual_start_goal_planning_result.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[free_mask] = (255, 255, 255)
    canvas[obstacle_mask] = (0, 0, 0)
    canvas[unknown_mask] = (160, 160, 160)
    canvas[movable_mask] = (0, 255, 0)

    draw_path(canvas, baseline_path, (0, 0, 255), 2)
    draw_path(canvas, affordance_path, (255, 0, 0), 2)

    sr, sc = start_rc
    gr, gc = goal_rc

    cv2.circle(canvas, (sc, sr), 5, (0, 255, 255), -1)
    cv2.circle(canvas, (gc, gr), 5, (255, 255, 0), -1)

    cv2.putText(canvas, "S", (sc + 5, sr + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 150, 150), 1)
    cv2.putText(canvas, "G", (gc + 5, gr + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 0), 1)

    out_img = os.path.join(args.out_dir, "manual_start_goal_planning.png")
    cv2.imwrite(out_img, np.flipud(canvas))

    print("Done.")
    print("Manual start/goal planning result:")
    print("  start_rc_raw:", start_rc_raw)
    print("  goal_rc_raw :", goal_rc_raw)
    print("  start_rc_used:", start_rc)
    print("  goal_rc_used :", goal_rc)
    print("")
    print("Baseline:")
    print("  success:", baseline_path is not None)
    print("  cost:", baseline_cost)
    print("  path length:", None if baseline_path is None else len(baseline_path))
    print("  crosses movable:", baseline_cross)
    print("  movable hit cells:", baseline_hit)
    print("")
    print("Affordance:")
    print("  success:", affordance_path is not None)
    print("  cost:", affordance_cost)
    print("  path length:", None if affordance_path is None else len(affordance_path))
    print("  crosses movable:", affordance_cross)
    print("  movable hit cells:", affordance_hit)
    print("  crossed object ids:", affordance_oids)
    print("")
    print("Saved json:", out_json)
    print("Saved image:", out_img)


if __name__ == "__main__":
    main()
