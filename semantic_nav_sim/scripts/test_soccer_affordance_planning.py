#!/usr/bin/env python3
import os
import json
import math
import heapq
import argparse

import cv2
import numpy as np


FREE = 0
MOVABLE = 1
OBSTACLE = 2
UNKNOWN = 3


def load_grid(path):
    if not os.path.exists(path):
        raise RuntimeError(f"Missing file: {path}")
    return np.load(path)


def nearest_free_cell(target_rc, free_mask, max_radius_cells=20):
    tr, tc = target_rc
    h, w = free_mask.shape

    best = None
    best_d2 = None

    r0 = max(0, tr - max_radius_cells)
    r1 = min(h - 1, tr + max_radius_cells)
    c0 = max(0, tc - max_radius_cells)
    c1 = min(w - 1, tc + max_radius_cells)

    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            if not free_mask[r, c]:
                continue
            d2 = (r - tr) ** 2 + (c - tc) ** 2
            if best is None or d2 < best_d2:
                best = (r, c)
                best_d2 = d2

    return best


def reconstruct_path(parent, goal):
    path = [goal]
    cur = goal

    while cur in parent:
        cur = parent[cur]
        path.append(cur)

    path.reverse()
    return path


def astar(class_grid, start, goal, allow_movable=False, movable_extra_cost=1.0):
    h, w = class_grid.shape

    def is_passable(r, c):
        cls = class_grid[r, c]
        if cls == FREE:
            return True
        if allow_movable and cls == MOVABLE:
            return True
        return False

    if not is_passable(*start):
        return None, None

    if not is_passable(*goal):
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
            return reconstruct_path(parent, goal), g

        closed.add(cur)

        r, c = cur

        for dr, dc, base_cost in moves:
            nr = r + dr
            nc = c + dc

            if nr < 0 or nr >= h or nc < 0 or nc >= w:
                continue

            if not is_passable(nr, nc):
                continue

            step_cost = base_cost

            if class_grid[nr, nc] == MOVABLE:
                step_cost += movable_extra_cost

            ng = g + step_cost
            nxt = (nr, nc)

            if nxt not in g_score or ng < g_score[nxt]:
                g_score[nxt] = ng
                parent[nxt] = cur
                f = ng + heuristic(nxt, goal)
                heapq.heappush(open_heap, (f, ng, nxt))

    return None, None


def path_crosses_movable(path, movable_mask):
    if path is None:
        return False, 0

    count = 0

    for r, c in path:
        if movable_mask[r, c]:
            count += 1

    return count > 0, count


def draw_path(canvas, path, color, thickness=2):
    if path is None or len(path) < 2:
        return

    pts = [(int(c), int(r)) for r, c in path]

    for p1, p2 in zip(pts[:-1], pts[1:]):
        cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--affordance_dir",
        default="outputs/final_soccer_affordance_map"
    )

    parser.add_argument(
        "--out_dir",
        default="outputs/final_soccer_planning_test"
    )

    parser.add_argument(
        "--offset_m",
        type=float,
        default=0.60,
        help="distance from ball center to start/goal, in meters"
    )

    parser.add_argument(
        "--resolution",
        type=float,
        default=0.05
    )

    parser.add_argument(
        "--movable_extra_cost",
        type=float,
        default=1.0,
        help="extra A* cost when crossing movable cells"
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    class_grid = load_grid(
        os.path.join(args.affordance_dir, "affordance_class_grid.npy")
    )

    h, w = class_grid.shape

    free_mask = class_grid == FREE
    movable_mask = class_grid == MOVABLE
    obstacle_mask = class_grid == OBSTACLE
    unknown_mask = class_grid == UNKNOWN

    movable_cells = np.argwhere(movable_mask)

    if len(movable_cells) == 0:
        raise RuntimeError("No movable cells found. Check affordance map.")

    ball_center = movable_cells.mean(axis=0)
    br, bc = int(round(ball_center[0])), int(round(ball_center[1]))

    offset_cells = max(3, int(round(args.offset_m / args.resolution)))

    # 尝试 8 个方向，在足球两侧找 start / goal
    directions = [
        (0, 1),    # left-right
        (1, 0),    # up-down
        (1, 1),
        (1, -1),
        (0, -1),
        (-1, 0),
        (-1, -1),
        (-1, 1),
    ]

    candidates = []

    for dr, dc in directions:
        s_guess = (br - dr * offset_cells, bc - dc * offset_cells)
        g_guess = (br + dr * offset_cells, bc + dc * offset_cells)

        start = nearest_free_cell(s_guess, free_mask, max_radius_cells=15)
        goal = nearest_free_cell(g_guess, free_mask, max_radius_cells=15)

        if start is None or goal is None:
            continue

        baseline_path, baseline_cost = astar(
            class_grid,
            start,
            goal,
            allow_movable=False,
            movable_extra_cost=args.movable_extra_cost
        )

        affordance_path, affordance_cost = astar(
            class_grid,
            start,
            goal,
            allow_movable=True,
            movable_extra_cost=args.movable_extra_cost
        )

        baseline_cross, baseline_cross_cells = path_crosses_movable(
            baseline_path,
            movable_mask
        )

        affordance_cross, affordance_cross_cells = path_crosses_movable(
            affordance_path,
            movable_mask
        )

        candidates.append({
            "start": start,
            "goal": goal,
            "direction": [dr, dc],
            "baseline_path": baseline_path,
            "baseline_cost": baseline_cost,
            "baseline_success": baseline_path is not None,
            "baseline_crosses_movable": baseline_cross,
            "baseline_cross_movable_cells": baseline_cross_cells,
            "affordance_path": affordance_path,
            "affordance_cost": affordance_cost,
            "affordance_success": affordance_path is not None,
            "affordance_crosses_movable": affordance_cross,
            "affordance_cross_movable_cells": affordance_cross_cells
        })

    if not candidates:
        raise RuntimeError("Failed to create planning candidates around ball.")

    # 优先选择：affordance 成功且穿过 movable，baseline 失败或绕路更长
    def score(c):
        s = 0

        if c["affordance_success"]:
            s += 1000

        if c["affordance_crosses_movable"]:
            s += 1000

        if not c["baseline_success"]:
            s += 500
        elif c["baseline_cost"] is not None and c["affordance_cost"] is not None:
            s += max(0, c["baseline_cost"] - c["affordance_cost"])

        return s

    best = sorted(candidates, key=score, reverse=True)[0]

    # 可视化
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[free_mask] = (255, 255, 255)
    canvas[obstacle_mask] = (0, 0, 0)
    canvas[unknown_mask] = (160, 160, 160)
    canvas[movable_mask] = (0, 255, 0)

    draw_path(canvas, best["baseline_path"], (0, 0, 255), thickness=2)
    draw_path(canvas, best["affordance_path"], (255, 0, 0), thickness=2)

    sr, sc = best["start"]
    gr, gc = best["goal"]

    cv2.circle(canvas, (sc, sr), 4, (0, 255, 255), -1)
    cv2.circle(canvas, (gc, gr), 4, (255, 255, 0), -1)

    cv2.putText(
        canvas,
        "S",
        (sc + 4, sr + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (0, 120, 120),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas,
        "G",
        (gc + 4, gr + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (120, 120, 0),
        1,
        cv2.LINE_AA
    )

    # 栅格坐标转图像坐标，上下翻转
    canvas_img = np.flipud(canvas)

    out_img = os.path.join(args.out_dir, "planning_comparison.png")
    cv2.imwrite(out_img, canvas_img)

    result = {
        "affordance_dir": args.affordance_dir,
        "ball_center_grid_rc": [br, bc],
        "movable_cells": int(movable_mask.sum()),
        "start_rc": list(best["start"]),
        "goal_rc": list(best["goal"]),
        "baseline_success": best["baseline_success"],
        "baseline_cost": best["baseline_cost"],
        "baseline_path_length_cells": None if best["baseline_path"] is None else len(best["baseline_path"]),
        "baseline_crosses_movable": best["baseline_crosses_movable"],
        "baseline_cross_movable_cells": best["baseline_cross_movable_cells"],
        "affordance_success": best["affordance_success"],
        "affordance_cost": best["affordance_cost"],
        "affordance_path_length_cells": None if best["affordance_path"] is None else len(best["affordance_path"]),
        "affordance_crosses_movable": best["affordance_crosses_movable"],
        "affordance_cross_movable_cells": best["affordance_cross_movable_cells"],
        "visualization": out_img,
        "legend": {
            "white": "free",
            "black": "obstacle",
            "green": "movable soccer ball",
            "red_path": "baseline path, movable treated as obstacle",
            "blue_path": "affordance path, movable allowed",
            "yellow_dot": "start",
            "cyan_dot": "goal"
        }
    }

    out_json = os.path.join(args.out_dir, "planning_result.json")

    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    print("Done.")
    print("Affordance dir:", args.affordance_dir)
    print("Movable cells:", int(movable_mask.sum()))
    print("Ball center grid rc:", [br, bc])
    print("Start rc:", best["start"])
    print("Goal rc:", best["goal"])
    print()
    print("Baseline:")
    print("  success:", best["baseline_success"])
    print("  cost:", best["baseline_cost"])
    print("  path length:", None if best["baseline_path"] is None else len(best["baseline_path"]))
    print("  crosses movable:", best["baseline_crosses_movable"])
    print("  crossed movable cells:", best["baseline_cross_movable_cells"])
    print()
    print("Affordance:")
    print("  success:", best["affordance_success"])
    print("  cost:", best["affordance_cost"])
    print("  path length:", None if best["affordance_path"] is None else len(best["affordance_path"]))
    print("  crosses movable:", best["affordance_crosses_movable"])
    print("  crossed movable cells:", best["affordance_cross_movable_cells"])
    print()
    print("Saved image:", out_img)
    print("Saved json:", out_json)


if __name__ == "__main__":
    main()
