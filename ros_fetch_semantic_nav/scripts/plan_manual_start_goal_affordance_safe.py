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


def make_disk_kernel(radius_cells):
    radius_cells = max(0, int(radius_cells))

    if radius_cells <= 0:
        return np.ones((1, 1), dtype=np.uint8)

    k = radius_cells * 2 + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def inflate_mask(mask, radius_cells):
    kernel = make_disk_kernel(radius_cells)
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def nearest_passable_cell(target, passable_mask, max_radius=80):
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

    if not passable(*start):
        return None, None

    if not passable(*goal):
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
            object_ids.add(int(object_id_grid[r, c]))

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
        default=os.path.expanduser("~/fetch_ws/src/fetch_semantic_nav/debug/manual_start_goal_planning_safe")
    )

    parser.add_argument(
        "--safety_margin",
        type=float,
        default=0.25,
        help="Safety inflation radius around fixed obstacles, in meters."
    )

    parser.add_argument(
        "--movable_extra_cost",
        type=float,
        default=1.0
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    resolution, origin_x, origin_y = parse_map_yaml(args.map_yaml)

    safety_cells = int(round(args.safety_margin / resolution))

    class_grid_raw = np.load(os.path.join(args.affordance_dir, "affordance_class_grid.npy"))

    object_id_path = os.path.join(args.affordance_dir, "object_id_grid.npy")
    if os.path.exists(object_id_path):
        object_id_grid = np.load(object_id_path)
    else:
        object_id_grid = np.full(class_grid_raw.shape, -1, dtype=np.int32)

    with open(args.poses_yaml, "r") as f:
        poses = yaml.safe_load(f)["poses"]

    start_pose = poses["start"]
    goal_pose = poses["goal"]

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

    fixed_obstacle_raw = class_grid_raw == OBSTACLE
    movable_raw = class_grid_raw == MOVABLE
    unknown_raw = class_grid_raw == UNKNOWN

    # ------------------------------------------------------------
    # affordance safe grid:
    #   固定障碍物膨胀 safety_margin
    #   足球 movable 不当成固定障碍膨胀，仍然允许穿过
    # ------------------------------------------------------------
    inflated_fixed_obstacle = inflate_mask(fixed_obstacle_raw | unknown_raw, safety_cells)

    affordance_grid = np.full(class_grid_raw.shape, FREE, dtype=np.uint8)
    affordance_grid[inflated_fixed_obstacle] = OBSTACLE

    # 只有不落在固定障碍安全域里的 movable 才保留为 movable
    valid_movable = movable_raw & (~inflated_fixed_obstacle)
    affordance_grid[valid_movable] = MOVABLE

    # ------------------------------------------------------------
    # baseline safe grid:
    #   固定障碍物 + 足球 都当 obstacle
    #   一起膨胀 safety_margin
    # ------------------------------------------------------------
    baseline_obstacle_raw = fixed_obstacle_raw | unknown_raw | movable_raw
    inflated_baseline_obstacle = inflate_mask(baseline_obstacle_raw, safety_cells)

    baseline_grid = np.full(class_grid_raw.shape, FREE, dtype=np.uint8)
    baseline_grid[inflated_baseline_obstacle] = OBSTACLE

    baseline_passable = baseline_grid == FREE
    affordance_passable = (affordance_grid == FREE) | (affordance_grid == MOVABLE)

    start_rc = nearest_passable_cell(start_rc_raw, affordance_passable, max_radius=80)
    goal_rc = nearest_passable_cell(goal_rc_raw, affordance_passable, max_radius=80)

    if start_rc is None:
        raise RuntimeError(f"Cannot find safe passable start near {start_rc_raw}")

    if goal_rc is None:
        raise RuntimeError(f"Cannot find safe passable goal near {goal_rc_raw}")

    baseline_path, baseline_cost = astar(
        baseline_grid,
        start_rc,
        goal_rc,
        allow_movable=False,
        movable_extra_cost=args.movable_extra_cost
    )

    affordance_path, affordance_cost = astar(
        affordance_grid,
        start_rc,
        goal_rc,
        allow_movable=True,
        movable_extra_cost=args.movable_extra_cost
    )

    baseline_cross, baseline_hit, baseline_oids = path_crosses_movable(
        baseline_path,
        movable_raw,
        object_id_grid
    )

    affordance_cross, affordance_hit, affordance_oids = path_crosses_movable(
        affordance_path,
        movable_raw,
        object_id_grid
    )

    start_xy_used = grid_rc_to_map_xy(start_rc[0], start_rc[1], resolution, origin_x, origin_y)
    goal_xy_used = grid_rc_to_map_xy(goal_rc[0], goal_rc[1], resolution, origin_x, origin_y)

    start_shift_m = math.sqrt(
        (start_xy_used[0] - start_pose["x"]) ** 2 +
        (start_xy_used[1] - start_pose["y"]) ** 2
    )

    goal_shift_m = math.sqrt(
        (goal_xy_used[0] - goal_pose["x"]) ** 2 +
        (goal_xy_used[1] - goal_pose["y"]) ** 2
    )

    result = {
        "poses_yaml": args.poses_yaml,
        "map_yaml": args.map_yaml,
        "affordance_dir": args.affordance_dir,
        "resolution": resolution,
        "origin": [origin_x, origin_y],
        "safety_margin_m": args.safety_margin,
        "safety_margin_cells": safety_cells,
        "start_pose_map": start_pose,
        "goal_pose_map": goal_pose,
        "start_rc_raw": list(start_rc_raw),
        "goal_rc_raw": list(goal_rc_raw),
        "start_rc_used": list(start_rc),
        "goal_rc_used": list(goal_rc),
        "start_xy_used": list(start_xy_used),
        "goal_xy_used": list(goal_xy_used),
        "start_shift_m": start_shift_m,
        "goal_shift_m": goal_shift_m,
        "raw_fixed_obstacle_cells": int(fixed_obstacle_raw.sum()),
        "raw_movable_cells": int(movable_raw.sum()),
        "inflated_fixed_obstacle_cells": int(inflated_fixed_obstacle.sum()),
        "valid_movable_cells_after_safety": int(valid_movable.sum()),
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
        "note": "Safe planning inflates fixed obstacles. It does not use Gazebo model_states."
    }

    out_json = os.path.join(args.out_dir, "manual_start_goal_planning_safe_result.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    # ------------------------------------------------------------
    # 可视化：
    # white = free
    # black = original fixed obstacle
    # gray  = inflated safety zone
    # green = movable soccer ball
    # red   = baseline path
    # blue  = affordance path
    # ------------------------------------------------------------
    canvas = np.zeros((*class_grid_raw.shape, 3), dtype=np.uint8)
    canvas[:] = (255, 255, 255)

    safety_zone_only = inflated_fixed_obstacle & (~fixed_obstacle_raw)
    canvas[safety_zone_only] = (180, 180, 180)
    canvas[fixed_obstacle_raw] = (0, 0, 0)
    canvas[movable_raw] = (0, 255, 0)

    draw_path(canvas, baseline_path, (0, 0, 255), 2)
    draw_path(canvas, affordance_path, (255, 0, 0), 2)

    sr, sc = start_rc
    gr, gc = goal_rc

    cv2.circle(canvas, (sc, sr), 5, (0, 255, 255), -1)
    cv2.circle(canvas, (gc, gr), 5, (255, 255, 0), -1)

    cv2.putText(canvas, "S", (sc + 5, sr + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 150, 150), 1)
    cv2.putText(canvas, "G", (gc + 5, gr + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 0), 1)

    out_img = os.path.join(args.out_dir, "manual_start_goal_planning_safe.png")
    cv2.imwrite(out_img, np.flipud(canvas))

    print("Done.")
    print("Safe manual start/goal planning result:")
    print("  safety_margin_m:", args.safety_margin)
    print("  safety_margin_cells:", safety_cells)
    print("  start_rc_raw:", start_rc_raw)
    print("  goal_rc_raw :", goal_rc_raw)
    print("  start_rc_used:", start_rc, "shift_m:", round(start_shift_m, 4))
    print("  goal_rc_used :", goal_rc, "shift_m:", round(goal_shift_m, 4))
    print("")
    print("Baseline safe:")
    print("  success:", baseline_path is not None)
    print("  cost:", baseline_cost)
    print("  path length:", None if baseline_path is None else len(baseline_path))
    print("  crosses movable:", baseline_cross)
    print("  movable hit cells:", baseline_hit)
    print("")
    print("Affordance safe:")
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
