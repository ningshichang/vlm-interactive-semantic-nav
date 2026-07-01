#!/usr/bin/env python3
import os
import re
import cv2
import yaml
import json
import math
import heapq
import argparse
import numpy as np


def parse_map_yaml(yaml_path):
    text = open(yaml_path, "r").read()

    image_match = re.search(r"image:\s*(.+)", text)
    resolution_match = re.search(r"resolution:\s*([0-9eE\.\+\-]+)", text)
    origin_match = re.search(r"origin:\s*\[([^\]]+)\]", text)

    if image_match is None or resolution_match is None or origin_match is None:
        raise RuntimeError(f"Failed to parse map yaml: {yaml_path}")

    image_name = image_match.group(1).strip()
    resolution = float(resolution_match.group(1))
    origin = [float(x.strip()) for x in origin_match.group(1).split(",")]

    yaml_dir = os.path.dirname(os.path.abspath(yaml_path))
    if os.path.isabs(image_name):
        image_path = image_name
    else:
        image_path = os.path.join(yaml_dir, image_name)

    return image_path, resolution, origin[0], origin[1]


def normalize_score(score):
    score = score.astype(np.float32)
    m = float(score.max())
    if m <= 1e-6:
        return score.copy()
    return score / m


def xy_to_grid(x, y, resolution, origin_x, origin_y):
    c = int(math.floor((x - origin_x) / resolution))
    r = int(math.floor((y - origin_y) / resolution))
    return r, c


def grid_to_xy(r, c, resolution, origin_x, origin_y):
    x = origin_x + (float(c) + 0.5) * resolution
    y = origin_y + (float(r) + 0.5) * resolution
    return x, y


def nearest_free_cell(start_rc, free_safe_mask, max_radius=80):
    sr, sc = start_rc
    h, w = free_safe_mask.shape

    best = None
    best_d2 = None

    for radius in range(max_radius + 1):
        r0 = max(0, sr - radius)
        r1 = min(h - 1, sr + radius)
        c0 = max(0, sc - radius)
        c1 = min(w - 1, sc + radius)

        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if not free_safe_mask[r, c]:
                    continue

                d2 = (r - sr) ** 2 + (c - sc) ** 2
                if best is None or d2 < best_d2:
                    best = (r, c)
                    best_d2 = d2

        if best is not None:
            return best

    return None


def reconstruct(parent, cur):
    path = [cur]
    while cur in parent:
        cur = parent[cur]
        path.append(cur)
    path.reverse()
    return path


def astar(passable, start, goal):
    h, w = passable.shape

    if not passable[start[0], start[1]]:
        return None
    if not passable[goal[0], goal[1]]:
        return None

    moves = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
        (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))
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
            return reconstruct(parent, cur)

        closed.add(cur)
        r, c = cur

        for dr, dc, cost in moves:
            nr = r + dr
            nc = c + dc

            if nr < 0 or nr >= h or nc < 0 or nc >= w:
                continue

            if not passable[nr, nc]:
                continue

            nxt = (nr, nc)
            ng = g + cost

            if nxt not in g_score or ng < g_score[nxt]:
                g_score[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(heap, (ng + heuristic(nxt, goal), ng, nxt))

    return None


def load_start_from_poses_yaml(poses_yaml):
    if poses_yaml is None or not os.path.exists(poses_yaml):
        return None

    data = yaml.safe_load(open(poses_yaml, "r"))
    if data is None or "poses" not in data or "start" not in data["poses"]:
        return None

    p = data["poses"]["start"]
    return float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0))


def select_semantic_component(score_grid, threshold, min_area_cells):
    score_norm = normalize_score(score_grid)
    mask = score_norm >= threshold

    if mask.sum() == 0:
        # 阈值太高时，退化为最高分附近的小区域
        r, c = np.unravel_index(np.argmax(score_norm), score_norm.shape)
        mask[max(0, r - 2):r + 3, max(0, c - 2):c + 3] = True

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8
    )

    best_id = None
    best_score = None

    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area_cells:
            continue

        ys, xs = np.where(labels == i)
        max_score = float(score_norm[ys, xs].max())
        mean_score = float(score_norm[ys, xs].mean())

        # 优先选高置信度区域，同时考虑面积
        rank = max_score + 0.2 * mean_score + 0.0005 * area

        if best_score is None or rank > best_score:
            best_score = rank
            best_id = i

    if best_id is None:
        r, c = np.unravel_index(np.argmax(score_norm), score_norm.shape)
        component_mask = np.zeros_like(mask, dtype=bool)
        component_mask[max(0, r - 2):r + 3, max(0, c - 2):c + 3] = True
    else:
        component_mask = labels == best_id

    ys, xs = np.where(component_mask)
    center_r = float(np.mean(ys))
    center_c = float(np.mean(xs))

    return component_mask, (center_r, center_c), score_norm


def build_visualization(
    map_img,
    score_grid,
    component_mask,
    goal_rc,
    start_rc,
    path,
    out_path
):
    score_img = np.flipud(normalize_score(score_grid))
    heat_u8 = np.uint8(np.clip(score_img * 255, 0, 255))
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    base = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)
    overlay = base.copy()

    mask_img = heat_u8 > 0
    overlay[mask_img] = cv2.addWeighted(
        base[mask_img],
        0.45,
        heat_color[mask_img],
        0.55,
        0
    )

    # component mask: grid row bottom -> image row top
    comp_img = np.flipud(component_mask)
    overlay[comp_img] = (0, 255, 255)

    h, w = map_img.shape

    def rc_to_img_xy(rc):
        r, c = rc
        return int(c), int(h - 1 - r)

    if path is not None and len(path) >= 2:
        pts = [rc_to_img_xy(p) for p in path]
        for p1, p2 in zip(pts[:-1], pts[1:]):
            cv2.line(overlay, p1, p2, (255, 0, 0), 2, cv2.LINE_AA)

    gx, gy = rc_to_img_xy(goal_rc)
    cv2.circle(overlay, (gx, gy), 6, (0, 255, 0), -1)
    cv2.putText(
        overlay,
        "GOAL",
        (gx + 7, gy - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )

    if start_rc is not None:
        sx, sy = rc_to_img_xy(start_rc)
        cv2.circle(overlay, (sx, sy), 6, (0, 255, 255), -1)
        cv2.putText(
            overlay,
            "START",
            (sx + 7, sy - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

    cv2.imwrite(out_path, overlay)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--semantic_dir",
        default="outputs/exp1_vlmap_lite_semantic_map"
    )

    parser.add_argument(
        "--map_yaml",
        default="outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml"
    )

    parser.add_argument("--query", default="doorway")

    parser.add_argument(
        "--poses_yaml",
        default="/home/nsc/fetch_ws/src/fetch_semantic_nav/config/soccer_start_goal_poses.yaml"
    )

    parser.add_argument(
        "--out_dir",
        default="outputs/exp1_vlmap_lite_query_doorway"
    )

    parser.add_argument("--score_threshold", type=float, default=0.25)
    parser.add_argument("--min_area_cells", type=int, default=8)
    parser.add_argument("--safety_margin", type=float, default=0.20)
    parser.add_argument("--min_goal_dist", type=float, default=0.35)
    parser.add_argument("--max_goal_dist", type=float, default=1.30)
    parser.add_argument("--max_candidate_checks", type=int, default=600)

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    map_img_path, resolution, origin_x, origin_y = parse_map_yaml(args.map_yaml)
    map_img = cv2.imread(map_img_path, cv2.IMREAD_GRAYSCALE)

    if map_img is None:
        raise RuntimeError(f"Failed to read map image: {map_img_path}")

    map_h, map_w = map_img.shape

    score_path = os.path.join(
        args.semantic_dir,
        "semantic_layers",
        f"{args.query}_score_grid.npy"
    )

    if not os.path.exists(score_path):
        raise RuntimeError(f"Score grid not found: {score_path}")

    score_grid = np.load(score_path)

    if score_grid.shape != map_img.shape:
        raise RuntimeError(
            f"Shape mismatch: score_grid={score_grid.shape}, map_img={map_img.shape}"
        )

    component_mask, component_center_rc_float, score_norm = select_semantic_component(
        score_grid,
        args.score_threshold,
        args.min_area_cells
    )

    target_r = int(round(component_center_rc_float[0]))
    target_c = int(round(component_center_rc_float[1]))
    target_xy = grid_to_xy(target_r, target_c, resolution, origin_x, origin_y)

    # map image row=top, grid row=bottom
    map_grid = np.flipud(map_img)
    free_mask = map_grid >= 250

    # safety distance to obstacles
    dist_to_obstacle = cv2.distanceTransform(
        free_mask.astype(np.uint8),
        cv2.DIST_L2,
        5
    ) * resolution

    free_safe = free_mask & (dist_to_obstacle >= args.safety_margin)

    # distance to semantic target component
    dist_to_target = cv2.distanceTransform(
        (~component_mask).astype(np.uint8),
        cv2.DIST_L2,
        5
    ) * resolution

    candidate_mask = (
        free_safe &
        (dist_to_target >= args.min_goal_dist) &
        (dist_to_target <= args.max_goal_dist)
    )

    candidates = np.argwhere(candidate_mask)

    if candidates.shape[0] == 0:
        raise RuntimeError(
            "No candidate goal found. Try smaller safety_margin or wider goal distance range."
        )

    start_xy_yaw = load_start_from_poses_yaml(args.poses_yaml)
    start_rc = None

    if start_xy_yaw is not None:
        sx, sy, _ = start_xy_yaw
        start_rc_raw = xy_to_grid(sx, sy, resolution, origin_x, origin_y)
        start_rc = nearest_free_cell(start_rc_raw, free_safe, max_radius=80)
    else:
        start_rc_raw = None

    # 候选点排序：优先靠近语义区域；如果有 start，再轻微考虑离起点不要太远
    ranked = []
    for r, c in candidates:
        d_target = float(dist_to_target[r, c])
        score_term = float(score_norm[target_r, target_c])
        if start_rc is not None:
            d_start = math.hypot(r - start_rc[0], c - start_rc[1]) * resolution
        else:
            d_start = 0.0

        rank = d_target + 0.05 * d_start - 0.05 * score_term
        ranked.append((rank, int(r), int(c)))

    ranked.sort(key=lambda x: x[0])

    selected_goal_rc = None
    selected_path = None

    for _, r, c in ranked[:args.max_candidate_checks]:
        candidate_rc = (r, c)

        if start_rc is None:
            selected_goal_rc = candidate_rc
            selected_path = None
            break

        path = astar(free_safe, start_rc, candidate_rc)

        if path is not None:
            selected_goal_rc = candidate_rc
            selected_path = path
            break

    if selected_goal_rc is None:
        raise RuntimeError(
            "No reachable goal found among candidates. Try smaller safety_margin."
        )

    goal_x, goal_y = grid_to_xy(
        selected_goal_rc[0],
        selected_goal_rc[1],
        resolution,
        origin_x,
        origin_y
    )

    # goal 朝向语义目标区域
    yaw = math.atan2(target_xy[1] - goal_y, target_xy[0] - goal_x)

    selected_goal = {
        "goal": {
            "frame_id": "map",
            "query": args.query,
            "x": float(goal_x),
            "y": float(goal_y),
            "yaw": float(yaw),
            "grid_rc": [int(selected_goal_rc[0]), int(selected_goal_rc[1])]
        },
        "semantic_target": {
            "query": args.query,
            "center_xy": [float(target_xy[0]), float(target_xy[1])],
            "center_grid_rc": [int(target_r), int(target_c)],
            "score_threshold": args.score_threshold
        },
        "navigation_constraints": {
            "safety_margin_m": args.safety_margin,
            "min_goal_dist_m": args.min_goal_dist,
            "max_goal_dist_m": args.max_goal_dist,
            "reachable_from_start": selected_path is not None,
            "path_length_cells": None if selected_path is None else len(selected_path)
        }
    }

    goal_yaml = os.path.join(args.out_dir, f"selected_goal_{args.query}.yaml")
    result_json = os.path.join(args.out_dir, f"query_{args.query}_result.json")
    out_png = os.path.join(args.out_dir, f"query_{args.query}_goal.png")

    with open(goal_yaml, "w") as f:
        yaml.safe_dump(selected_goal, f, sort_keys=False, default_flow_style=False)

    with open(result_json, "w") as f:
        json.dump(selected_goal, f, indent=2)

    build_visualization(
        map_img,
        score_grid,
        component_mask,
        selected_goal_rc,
        start_rc,
        selected_path,
        out_png
    )

    print("Done.")
    print("Query:", args.query)
    print("Semantic target xy:", target_xy)
    print("Selected goal:")
    print("  x:", goal_x)
    print("  y:", goal_y)
    print("  yaw:", yaw)
    print("  grid_rc:", selected_goal_rc)
    print("Safety margin:", args.safety_margin)
    print("Reachable from start:", selected_path is not None)
    print("Saved goal yaml:", goal_yaml)
    print("Saved result json:", result_json)
    print("Saved visualization:", out_png)


if __name__ == "__main__":
    main()
