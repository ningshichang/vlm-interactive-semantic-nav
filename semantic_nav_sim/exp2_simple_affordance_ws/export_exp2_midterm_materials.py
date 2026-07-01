#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
export_exp2_midterm_materials.py

用途：
  整理实验二中期答辩 PPT 材料。

实验二内容：
  在实验一 2D open-vocabulary VLMap 基础上，
  检索 soccer ball 区域，并手动标注 affordance = movable。
  对比 baseline A* 和 movable-affordance A*。

输出：
  ../ppt_midterm_materials/exp2/
    figures/
      fig_exp2_affordance_mask_hd.png
      fig_exp2_astar_comparison_hd.png
    tables/
      exp2_summary_for_ppt.csv
    README_exp2_for_ppt.md
"""

import os
import cv2
import csv
import json
import yaml
import math
import heapq
import shutil
import argparse
import numpy as np
from pathlib import Path


def load_map_yaml(map_yaml):
    data = yaml.safe_load(open(map_yaml, "r"))
    image_name = data["image"]
    resolution = float(data["resolution"])
    origin = data["origin"]

    yaml_dir = os.path.dirname(os.path.abspath(map_yaml))
    image_path = image_name if os.path.isabs(image_name) else os.path.join(yaml_dir, image_name)

    return image_path, resolution, float(origin[0]), float(origin[1])


def xy_to_grid(x, y, resolution, origin_x, origin_y):
    c = int(math.floor((x - origin_x) / resolution))
    r = int(math.floor((y - origin_y) / resolution))
    return r, c


def rc_to_img_xy(rc, map_h, scale=1):
    r, c = rc
    return int(c * scale), int((map_h - 1 - r) * scale)


def nearest_passable_cell(rc, passable, max_radius=120):
    sr, sc = rc
    h, w = passable.shape

    for radius in range(max_radius + 1):
        r0 = max(0, sr - radius)
        r1 = min(h - 1, sr + radius)
        c0 = max(0, sc - radius)
        c1 = min(w - 1, sc + radius)

        best = None
        best_d2 = None

        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if not passable[r, c]:
                    continue

                d2 = (r - sr) ** 2 + (c - sc) ** 2

                if best is None or d2 < best_d2:
                    best = (r, c)
                    best_d2 = d2

        if best is not None:
            return best

    return None


def astar(passable, start, goal):
    if start is None or goal is None:
        return None

    h, w = passable.shape

    if not passable[start[0], start[1]]:
        return None
    if not passable[goal[0], goal[1]]:
        return None

    moves = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
        (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)),
    ]

    def heuristic(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    heap = []
    heapq.heappush(heap, (heuristic(start, goal), 0.0, start))

    parent = {}
    g_score = {start: 0.0}
    closed = set()

    while heap:
        _, g, cur = heapq.heappop(heap)

        if cur in closed:
            continue

        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            path.reverse()
            return path

        closed.add(cur)
        r, c = cur

        for dr, dc, step in moves:
            nr = r + dr
            nc = c + dc

            if nr < 0 or nr >= h or nc < 0 or nc >= w:
                continue

            if not passable[nr, nc]:
                continue

            ng = g + step
            nxt = (nr, nc)

            if nxt not in g_score or ng < g_score[nxt]:
                g_score[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(heap, (ng + heuristic(nxt, goal), ng, nxt))

    return None


def make_canvas(map_img, scale):
    big = cv2.resize(map_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)


def overlay_mask(canvas, mask_grid, color, alpha, scale):
    mask_img = np.flipud(mask_grid.astype(np.uint8)) * 255
    mask_big = cv2.resize(mask_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    mask_bool = mask_big > 0

    color_img = np.zeros_like(canvas)
    color_img[:, :] = color

    canvas[mask_bool] = cv2.addWeighted(
        canvas[mask_bool],
        1.0 - alpha,
        color_img[mask_bool],
        alpha,
        0
    )


def draw_path(canvas, path_rc, map_h, color, thickness, scale):
    if path_rc is None or len(path_rc) < 2:
        return

    pts = [rc_to_img_xy(rc, map_h, scale) for rc in path_rc]

    for p1, p2 in zip(pts[:-1], pts[1:]):
        cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)


def draw_start_goal(canvas, start_rc, goal_rc, map_h, scale):
    ps = rc_to_img_xy(start_rc, map_h, scale)
    pg = rc_to_img_xy(goal_rc, map_h, scale)

    cv2.circle(canvas, ps, max(6, 5 * scale), (0, 255, 255), -1)
    cv2.putText(
        canvas,
        "START",
        (ps[0] + 8 * scale, ps[1] - 6 * scale),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42 * scale,
        (0, 180, 180),
        max(1, int(1.2 * scale)),
        cv2.LINE_AA
    )

    cv2.circle(canvas, pg, max(6, 5 * scale), (0, 255, 0), -1)
    cv2.putText(
        canvas,
        "GOAL",
        (pg[0] + 8 * scale, pg[1] - 6 * scale),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42 * scale,
        (0, 160, 0),
        max(1, int(1.2 * scale)),
        cv2.LINE_AA
    )


def draw_movable_label(canvas, movable_mask, scale):
    ys, xs = np.where(np.flipud(movable_mask.astype(bool)))
    if len(xs) == 0:
        return

    cx = int(np.mean(xs) * scale)
    cy = int(np.mean(ys) * scale)

    cv2.circle(canvas, (cx, cy), 8 * scale, (0, 80, 255), max(2, scale))
    cv2.putText(
        canvas,
        "movable",
        (cx + 12 * scale, cy - 6 * scale),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38 * scale,
        (0, 80, 255),
        max(1, int(1.1 * scale)),
        cv2.LINE_AA
    )


def save_affordance_mask_figure(map_img, object_mask, movable_mask, out_path, scale):
    canvas = make_canvas(map_img, scale)

    # object mask: yellow
    overlay_mask(canvas, object_mask, (0, 255, 255), 0.70, scale)

    # inflated movable area: orange
    overlay_mask(canvas, movable_mask, (0, 120, 255), 0.45, scale)

    draw_movable_label(canvas, movable_mask, scale)

    cv2.imwrite(str(out_path), canvas)


def save_astar_comparison_figure(
    map_img,
    movable_mask,
    baseline_path,
    affordance_path,
    start_rc,
    goal_rc,
    out_path,
    scale
):
    map_h = map_img.shape[0]
    canvas = make_canvas(map_img, scale)

    # movable region
    overlay_mask(canvas, movable_mask, (0, 120, 255), 0.70, scale)

    # baseline path: red
    draw_path(canvas, baseline_path, map_h, (0, 0, 255), max(2, int(2.2 * scale)), scale)

    # movable-affordance path: blue
    draw_path(canvas, affordance_path, map_h, (255, 0, 0), max(2, int(2.2 * scale)), scale)

    draw_start_goal(canvas, start_rc, goal_rc, map_h, scale)

    cv2.imwrite(str(out_path), canvas)


def safe_copy(src, dst):
    src = Path(src)
    dst = Path(dst)
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--exp2_out_dir",
        default="outputs/exp2_simple_soccer_movable_astar"
    )

    parser.add_argument(
        "--map_yaml",
        default="../outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml"
    )

    parser.add_argument(
        "--out_dir",
        default="../ppt_midterm_materials/exp2"
    )

    parser.add_argument("--scale", type=int, default=6)

    args = parser.parse_args()

    exp2_out = Path(args.exp2_out_dir)
    out_dir = Path(args.out_dir)
    out_fig = out_dir / "figures"
    out_tables = out_dir / "tables"
    out_fig.mkdir(parents=True, exist_ok=True)
    out_tables.mkdir(parents=True, exist_ok=True)

    result_json = exp2_out / "exp2_simple_affordance_result.json"
    object_mask_path = exp2_out / "soccer_ball_object_mask.npy"
    movable_mask_path = exp2_out / "soccer_ball_movable_mask.npy"

    if not result_json.exists():
        raise RuntimeError("Missing result json: " + str(result_json))
    if not object_mask_path.exists():
        raise RuntimeError("Missing object mask: " + str(object_mask_path))
    if not movable_mask_path.exists():
        raise RuntimeError("Missing movable mask: " + str(movable_mask_path))

    result = json.load(open(result_json, "r"))

    object_mask = np.load(object_mask_path).astype(bool)
    movable_mask = np.load(movable_mask_path).astype(bool)

    map_img_path, resolution, origin_x, origin_y = load_map_yaml(args.map_yaml)
    map_img = cv2.imread(map_img_path, cv2.IMREAD_GRAYSCALE)

    if map_img is None:
        raise RuntimeError("Failed to read map image: " + map_img_path)

    map_grid = np.flipud(map_img)
    free_mask = map_grid >= 250
    occupied_mask = ~free_mask

    planning = result.get("planning", {})
    start_xy = planning.get("start_xy")
    goal_xy = planning.get("goal_xy")
    safety_margin = float(planning.get("safety_margin_m", 0.0))

    start_rc = xy_to_grid(start_xy[0], start_xy[1], resolution, origin_x, origin_y)
    goal_rc = xy_to_grid(goal_xy[0], goal_xy[1], resolution, origin_x, origin_y)

    # baseline: movable remains obstacle
    baseline_passable_raw = free_mask.copy()

    # affordance: movable region is passable
    affordance_passable_raw = free_mask | movable_mask

    if safety_margin > 0:
        baseline_dist = cv2.distanceTransform(
            baseline_passable_raw.astype(np.uint8),
            cv2.DIST_L2,
            5
        ) * resolution

        baseline_passable = baseline_passable_raw & (baseline_dist >= safety_margin)

        static_obstacle = occupied_mask & (~movable_mask)
        static_free = (~static_obstacle).astype(np.uint8)

        affordance_dist = cv2.distanceTransform(
            static_free,
            cv2.DIST_L2,
            5
        ) * resolution

        affordance_passable = affordance_passable_raw & (affordance_dist >= safety_margin)
    else:
        baseline_passable = baseline_passable_raw
        affordance_passable = affordance_passable_raw

    baseline_start = nearest_passable_cell(start_rc, baseline_passable)
    baseline_goal = nearest_passable_cell(goal_rc, baseline_passable)
    affordance_start = nearest_passable_cell(start_rc, affordance_passable)
    affordance_goal = nearest_passable_cell(goal_rc, affordance_passable)

    baseline_path = astar(baseline_passable, baseline_start, baseline_goal)
    affordance_path = astar(affordance_passable, affordance_start, affordance_goal)

    save_affordance_mask_figure(
        map_img,
        object_mask,
        movable_mask,
        out_fig / "fig_exp2_affordance_mask_hd.png",
        args.scale
    )

    save_astar_comparison_figure(
        map_img,
        movable_mask,
        baseline_path,
        affordance_path,
        affordance_start,
        affordance_goal,
        out_fig / "fig_exp2_astar_comparison_hd.png",
        args.scale
    )

    # summary csv
    csv_path = out_tables / "exp2_summary_for_ppt.csv"

    manual_aff = result.get("manual_affordance", {})
    retrieved = result.get("retrieved_object", {})

    with open(csv_path, "w", newline="") as f:
        fieldnames = [
            "object_name",
            "query",
            "affordance",
            "object_cells",
            "movable_cells_after_inflation",
            "baseline_success",
            "baseline_length_m",
            "baseline_crosses_movable",
            "affordance_success",
            "affordance_length_m",
            "affordance_crosses_movable",
            "affordance_movable_hit_count",
            "safety_margin_m"
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        writer.writerow({
            "object_name": manual_aff.get("object_name"),
            "query": manual_aff.get("query"),
            "affordance": manual_aff.get("affordance"),
            "object_cells": retrieved.get("object_cells"),
            "movable_cells_after_inflation": retrieved.get("movable_cells_after_inflation"),
            "baseline_success": planning.get("baseline_success"),
            "baseline_length_m": planning.get("baseline_length_m"),
            "baseline_crosses_movable": planning.get("baseline_crosses_movable"),
            "affordance_success": planning.get("affordance_success"),
            "affordance_length_m": planning.get("affordance_length_m"),
            "affordance_crosses_movable": planning.get("affordance_crosses_movable"),
            "affordance_movable_hit_count": planning.get("affordance_movable_hit_count"),
            "safety_margin_m": planning.get("safety_margin_m")
        })

    # copy json
    safe_copy(result_json, out_dir / "exp2_simple_affordance_result.json")

    # README
    readme = out_dir / "README_exp2_for_ppt.md"

    with open(readme, "w") as f:
        f.write("# 实验二：Movable Affordance 标注与路径规划\n\n")

        f.write("## 实验目的\n\n")
        f.write("实验二用于验证语义地图中的物体 affordance 标签是否能够影响二维路径规划结果。系统首先在实验一构建的开放词汇二维语义地图中检索 soccer ball 区域，然后根据人工配置文件将该区域标记为 movable。\n\n")

        f.write("## 方法概述\n\n")
        f.write("系统构建两种 A* 规划地图：baseline 地图仍将 soccer ball 区域视为普通障碍物；movable-affordance 地图将 soccer ball 区域视为可通行区域。通过比较两条路径，可以观察 movable affordance 对路径规划的影响。\n\n")

        f.write("## 结果说明\n\n")
        f.write(f"- Movable object: `{manual_aff.get('object_name')}`\n")
        f.write(f"- Query: `{manual_aff.get('query')}`\n")
        f.write(f"- Affordance: `{manual_aff.get('affordance')}`\n")
        f.write(f"- Object cells: `{retrieved.get('object_cells')}`\n")
        f.write(f"- Movable cells after inflation: `{retrieved.get('movable_cells_after_inflation')}`\n")
        f.write(f"- Baseline path length: `{planning.get('baseline_length_m')}` m\n")
        f.write(f"- Movable-affordance path length: `{planning.get('affordance_length_m')}` m\n")
        f.write(f"- Baseline crosses movable: `{planning.get('baseline_crosses_movable')}`\n")
        f.write(f"- Affordance path crosses movable: `{planning.get('affordance_crosses_movable')}`\n\n")

        f.write("## PPT 建议表达\n\n")
        f.write("实验二在实验一的二维开放词汇语义地图基础上，为 soccer ball 手动赋予 movable affordance 标签。结果表明，baseline A* 会绕开 soccer ball 区域，而 movable-affordance A* 可以穿过该区域并得到更短路径。这说明 affordance 标签可以改变语义地图中的可通行性表达，并进一步影响路径规划结果。\n")

    print("Done.")
    print("Exported Exp2 materials to:", out_dir)
    print("")
    print("Check:")
    print("  tree ../ppt_midterm_materials/exp2 -L 3")
    print("  cat ../ppt_midterm_materials/exp2/tables/exp2_summary_for_ppt.csv")
    print("  cat ../ppt_midterm_materials/exp2/README_exp2_for_ppt.md")


if __name__ == "__main__":
    main()
