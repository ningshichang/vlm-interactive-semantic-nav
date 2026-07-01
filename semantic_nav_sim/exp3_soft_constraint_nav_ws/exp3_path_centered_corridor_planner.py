#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
exp3_path_centered_corridor_planner.py

实验三新版：
  基于路径中心安全走廊的区域自适应软约束交互导航。

核心思想：
  1. 不再通过“障碍物膨胀”生成硬安全边界。
  2. passable map 只表示基本可通行性。
  3. 使用 clearance-aware weighted A*，让轨迹中心线尽量远离静态障碍物。
  4. 在 movable 交互区降低期望 clearance，保证狭窄区域能通过。
  5. 对路径做 cost-aware shortcut 和约束梯度平滑。
  6. 以最终 selected path 为中心生成 safety corridor。
  7. 给交互区 waypoint 设置低速。
  8. 保存 selected_path_with_speed.yaml，后续机器人只能固定跟踪，不允许在线重规划。
"""

import os
import cv2
import csv
import json
import yaml
import math
import heapq
import argparse
import numpy as np


# ============================================================
# 基础工具
# ============================================================

def load_map_yaml(map_yaml):
    data = yaml.safe_load(open(map_yaml, "r"))

    image_name = data["image"]
    resolution = float(data["resolution"])
    origin = data["origin"]

    yaml_dir = os.path.dirname(os.path.abspath(map_yaml))

    if os.path.isabs(image_name):
        image_path = image_name
    else:
        image_path = os.path.join(yaml_dir, image_name)

    return image_path, resolution, float(origin[0]), float(origin[1])


def xy_to_grid(x, y, resolution, origin_x, origin_y):
    c = int(math.floor((x - origin_x) / resolution))
    r = int(math.floor((y - origin_y) / resolution))
    return r, c


def grid_to_xy(r, c, resolution, origin_x, origin_y):
    x = origin_x + (float(c) + 0.5) * resolution
    y = origin_y + (float(r) + 0.5) * resolution
    return x, y


def rc_to_img_xy(rc, map_h):
    r, c = rc
    return int(c), int(map_h - 1 - r)


def load_start_goal_from_poses_yaml(poses_yaml):
    if not os.path.exists(poses_yaml):
        return None, None

    data = yaml.safe_load(open(poses_yaml, "r"))

    if data is None or "poses" not in data:
        return None, None

    poses = data["poses"]

    start = None
    goal = None

    if "start" in poses:
        p = poses["start"]
        start = (float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0)))

    if "goal" in poses:
        p = poses["goal"]
        goal = (float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0)))

    return start, goal


def load_goal_from_selected_goal_yaml(goal_yaml):
    if not os.path.exists(goal_yaml):
        return None

    data = yaml.safe_load(open(goal_yaml, "r"))

    if data is None or "goal" not in data:
        return None

    g = data["goal"]
    return (float(g["x"]), float(g["y"]), float(g.get("yaw", 0.0)))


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


# ============================================================
# interaction zone 和 clearance-aware cost map
# ============================================================

def make_interaction_zone(movable_mask, radius_m, resolution):
    radius_cells = max(1, int(math.ceil(radius_m / resolution)))
    k = 2 * radius_cells + 1

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    zone = cv2.dilate(
        movable_mask.astype(np.uint8),
        kernel,
        iterations=1
    ).astype(bool)

    return zone


def make_clearance_cost_map(
    passable,
    obstacle_for_distance,
    interaction_zone,
    resolution,
    normal_desired_clearance,
    interaction_desired_clearance,
    clearance_weight
):
    """
    生成 soft cost map。

    注意：
      这里不是硬膨胀障碍物。
      passable 不因为 clearance 不够而直接变成 False。
      clearance 只作为 A* 代价，鼓励中心线远离障碍物。

    cost = 1 + clearance_weight * penalty

    penalty = max(0, desired_clearance - dist_to_obstacle)^2 / desired_clearance^2
    """
    free_for_dist = (~obstacle_for_distance).astype(np.uint8)

    dist = cv2.distanceTransform(
        free_for_dist,
        cv2.DIST_L2,
        5
    ) * resolution

    desired = np.full_like(dist, float(normal_desired_clearance), dtype=np.float32)
    desired[interaction_zone] = float(interaction_desired_clearance)

    shortage = np.maximum(0.0, desired - dist)
    denom = np.maximum(desired, 1e-6)

    penalty = (shortage / denom) ** 2

    cost_map = 1.0 + float(clearance_weight) * penalty
    cost_map[~passable] = np.inf

    return cost_map.astype(np.float32), dist.astype(np.float32), desired.astype(np.float32)


# ============================================================
# weighted A*
# ============================================================

def reconstruct(parent, cur):
    path = [cur]

    while cur in parent:
        cur = parent[cur]
        path.append(cur)

    path.reverse()
    return path


def weighted_astar(passable, cost_map, start, goal, resolution):
    h, w = passable.shape

    if start is None or goal is None:
        return None

    if not passable[start[0], start[1]]:
        return None

    if not passable[goal[0], goal[1]]:
        return None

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
        return math.hypot(a[0] - b[0], a[1] - b[1]) * resolution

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

        for dr, dc, step_grid in moves:
            nr = r + dr
            nc = c + dc

            if nr < 0 or nr >= h or nc < 0 or nc >= w:
                continue

            if not passable[nr, nc]:
                continue

            if not np.isfinite(cost_map[nr, nc]):
                continue

            step_m = step_grid * resolution
            local_cost = 0.5 * (float(cost_map[r, c]) + float(cost_map[nr, nc]))
            ng = g + step_m * local_cost

            nxt = (nr, nc)

            if nxt not in g_score or ng < g_score[nxt]:
                g_score[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(heap, (ng + heuristic(nxt, goal), ng, nxt))

    return None


# ============================================================
# 路径长度与穿越 mask
# ============================================================

def path_length_rc(path_rc, resolution):
    if path_rc is None or len(path_rc) < 2:
        return None

    total = 0.0

    for a, b in zip(path_rc[:-1], path_rc[1:]):
        total += math.hypot(a[0] - b[0], a[1] - b[1]) * resolution

    return total


def path_length_xy(points_xy):
    if points_xy is None or len(points_xy) < 2:
        return None

    total = 0.0

    for a, b in zip(points_xy[:-1], points_xy[1:]):
        total += math.hypot(a[0] - b[0], a[1] - b[1])

    return total


def path_crosses_mask_xy(points_xy, mask, resolution, origin_x, origin_y, sample_step_m):
    if points_xy is None or len(points_xy) < 2:
        return False, 0

    h, w = mask.shape
    hit = set()

    for a, b in zip(points_xy[:-1], points_xy[1:]):
        ax, ay = a
        bx, by = b

        dist = math.hypot(bx - ax, by - ay)
        n = max(2, int(math.ceil(dist / sample_step_m)))

        for i in range(n + 1):
            t = i / float(n)

            x = ax * (1.0 - t) + bx * t
            y = ay * (1.0 - t) + by * t

            r, c = xy_to_grid(x, y, resolution, origin_x, origin_y)

            if 0 <= r < h and 0 <= c < w and mask[r, c]:
                hit.add((r, c))

    return len(hit) > 0, len(hit)


# ============================================================
# cost-aware shortcut
# ============================================================

def bresenham_cells(a, b):
    r0, c0 = a
    r1, c1 = b

    cells = []

    dr = abs(r1 - r0)
    dc = abs(c1 - c0)

    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1

    err = dr - dc

    r, c = r0, c0

    while True:
        cells.append((r, c))

        if r == r1 and c == c1:
            break

        e2 = 2 * err

        if e2 > -dc:
            err -= dc
            r += sr

        if e2 < dr:
            err += dr
            c += sc

    return cells


def line_is_valid(passable, a, b):
    h, w = passable.shape

    for r, c in bresenham_cells(a, b):
        if r < 0 or r >= h or c < 0 or c >= w:
            return False

        if not passable[r, c]:
            return False

    return True


def segment_cost_rc(a, b, cost_map, resolution):
    cells = bresenham_cells(a, b)

    if len(cells) < 2:
        return 0.0

    total = 0.0

    for p, q in zip(cells[:-1], cells[1:]):
        pr, pc = p
        qr, qc = q

        if not np.isfinite(cost_map[pr, pc]) or not np.isfinite(cost_map[qr, qc]):
            return np.inf

        step = math.hypot(pr - qr, pc - qc) * resolution
        c = 0.5 * (float(cost_map[pr, pc]) + float(cost_map[qr, qc]))
        total += step * c

    return total


def path_cost_rc(path_rc, cost_map, resolution):
    if path_rc is None or len(path_rc) < 2:
        return np.inf

    total = 0.0

    for a, b in zip(path_rc[:-1], path_rc[1:]):
        total += segment_cost_rc(a, b, cost_map, resolution)

    return total


def cost_aware_shortcut(path_rc, passable, cost_map, resolution, shortcut_cost_ratio):
    """
    shortcut 时不只检查能不能直连，还检查直连后的 soft cost 是否明显变差。
    这样可以避免 shortcut 把路径切到贴障碍物的位置。
    """
    if path_rc is None or len(path_rc) <= 2:
        return path_rc

    out = [path_rc[0]]
    i = 0

    while i < len(path_rc) - 1:
        chosen = i + 1
        j = len(path_rc) - 1

        while j > i + 1:
            if line_is_valid(passable, path_rc[i], path_rc[j]):
                old_cost = path_cost_rc(path_rc[i:j + 1], cost_map, resolution)
                new_cost = segment_cost_rc(path_rc[i], path_rc[j], cost_map, resolution)

                if np.isfinite(new_cost) and new_cost <= old_cost * float(shortcut_cost_ratio):
                    chosen = j
                    break

            j -= 1

        out.append(path_rc[chosen])
        i = chosen

    return out


# ============================================================
# 约束梯度平滑
# ============================================================

def rc_path_to_xy(path_rc, resolution, origin_x, origin_y):
    if path_rc is None:
        return None

    return [
        grid_to_xy(r, c, resolution, origin_x, origin_y)
        for r, c in path_rc
    ]


def resample_polyline(points_xy, spacing_m):
    if points_xy is None or len(points_xy) < 2:
        return points_xy

    out = [points_xy[0]]

    for a, b in zip(points_xy[:-1], points_xy[1:]):
        ax, ay = a
        bx, by = b

        length = math.hypot(bx - ax, by - ay)

        if length < 1e-6:
            continue

        n = max(1, int(math.ceil(length / spacing_m)))

        for k in range(1, n + 1):
            t = k / float(n)
            x = ax * (1.0 - t) + bx * t
            y = ay * (1.0 - t) + by * t

            if math.hypot(x - out[-1][0], y - out[-1][1]) > 1e-6:
                out.append((float(x), float(y)))

    return out


def xy_point_to_rc_safe(x, y, shape, resolution, origin_x, origin_y):
    r, c = xy_to_grid(x, y, resolution, origin_x, origin_y)
    h, w = shape

    if r < 0 or r >= h or c < 0 or c >= w:
        return None

    return r, c


def xy_point_is_passable(x, y, passable, resolution, origin_x, origin_y):
    rc = xy_point_to_rc_safe(x, y, passable.shape, resolution, origin_x, origin_y)

    if rc is None:
        return False

    r, c = rc
    return bool(passable[r, c])


def xy_point_cost(x, y, cost_map, resolution, origin_x, origin_y):
    rc = xy_point_to_rc_safe(x, y, cost_map.shape, resolution, origin_x, origin_y)

    if rc is None:
        return np.inf

    r, c = rc
    return float(cost_map[r, c])


def xy_segment_is_valid(a, b, passable, resolution, origin_x, origin_y, sample_step_m):
    ax, ay = a
    bx, by = b

    length = math.hypot(bx - ax, by - ay)
    n = max(2, int(math.ceil(length / sample_step_m)))

    for i in range(n + 1):
        t = i / float(n)
        x = ax * (1.0 - t) + bx * t
        y = ay * (1.0 - t) + by * t

        if not xy_point_is_passable(x, y, passable, resolution, origin_x, origin_y):
            return False

    return True


def xy_path_is_valid(points_xy, passable, resolution, origin_x, origin_y, sample_step_m):
    if points_xy is None or len(points_xy) < 2:
        return False

    for a, b in zip(points_xy[:-1], points_xy[1:]):
        if not xy_segment_is_valid(a, b, passable, resolution, origin_x, origin_y, sample_step_m):
            return False

    return True


def xy_segment_cost(a, b, cost_map, resolution, origin_x, origin_y, sample_step_m):
    ax, ay = a
    bx, by = b

    length = math.hypot(bx - ax, by - ay)
    n = max(2, int(math.ceil(length / sample_step_m)))

    total = 0.0
    prev = None
    prev_cost = None

    for i in range(n + 1):
        t = i / float(n)
        x = ax * (1.0 - t) + bx * t
        y = ay * (1.0 - t) + by * t

        c = xy_point_cost(x, y, cost_map, resolution, origin_x, origin_y)

        if not np.isfinite(c):
            return np.inf

        if prev is not None:
            step = math.hypot(x - prev[0], y - prev[1])
            total += step * 0.5 * (c + prev_cost)

        prev = (x, y)
        prev_cost = c

    return total


def local_two_segment_cost(prev_p, p, next_p, cost_map, resolution, origin_x, origin_y, sample_step_m):
    c1 = xy_segment_cost(prev_p, p, cost_map, resolution, origin_x, origin_y, sample_step_m)
    c2 = xy_segment_cost(p, next_p, cost_map, resolution, origin_x, origin_y, sample_step_m)
    return c1 + c2


def constrained_gradient_smooth(
    points_xy,
    passable,
    cost_map,
    resolution,
    origin_x,
    origin_y,
    iterations,
    alpha,
    w_data,
    w_smooth,
    max_deviation_m,
    allow_cost_increase_ratio
):
    """
    约束梯度平滑。

    约束：
      1. 起点终点固定。
      2. 每个点不能离原始采样点太远。
      3. 点和相邻线段必须在 passable 内。
      4. 局部 soft cost 不能明显增加。
         这能防止平滑把轨迹推到贴障碍物的位置。
    """
    if points_xy is None or len(points_xy) < 3:
        return points_xy, {
            "status": "too_few_points",
            "valid_final": True
        }

    original = np.array(points_xy, dtype=np.float64)
    smooth = original.copy()

    sample_step_m = resolution * 0.5

    accepted = 0
    rejected = 0

    for _ in range(iterations):
        for i in range(1, len(smooth) - 1):
            old_p = (float(smooth[i][0]), float(smooth[i][1]))
            prev_p = (float(smooth[i - 1][0]), float(smooth[i - 1][1]))
            next_p = (float(smooth[i + 1][0]), float(smooth[i + 1][1]))

            old_local_cost = local_two_segment_cost(
                prev_p,
                old_p,
                next_p,
                cost_map,
                resolution,
                origin_x,
                origin_y,
                sample_step_m
            )

            data_term = original[i] - smooth[i]
            smooth_term = smooth[i - 1] + smooth[i + 1] - 2.0 * smooth[i]

            candidate = smooth[i] + alpha * (
                w_data * data_term + w_smooth * smooth_term
            )

            delta = candidate - original[i]
            dev = np.linalg.norm(delta)

            if dev > max_deviation_m:
                candidate = original[i] + delta / dev * max_deviation_m

            cand_p = (float(candidate[0]), float(candidate[1]))

            if not xy_point_is_passable(cand_p[0], cand_p[1], passable, resolution, origin_x, origin_y):
                rejected += 1
                continue

            if not xy_segment_is_valid(prev_p, cand_p, passable, resolution, origin_x, origin_y, sample_step_m):
                rejected += 1
                continue

            if not xy_segment_is_valid(cand_p, next_p, passable, resolution, origin_x, origin_y, sample_step_m):
                rejected += 1
                continue

            new_local_cost = local_two_segment_cost(
                prev_p,
                cand_p,
                next_p,
                cost_map,
                resolution,
                origin_x,
                origin_y,
                sample_step_m
            )

            if new_local_cost > old_local_cost * float(allow_cost_increase_ratio):
                rejected += 1
                continue

            smooth[i] = candidate
            accepted += 1

    smooth_points = [(float(p[0]), float(p[1])) for p in smooth]

    valid = xy_path_is_valid(
        smooth_points,
        passable,
        resolution,
        origin_x,
        origin_y,
        sample_step_m
    )

    info = {
        "status": "gradient_smoothing_valid" if valid else "gradient_smoothing_invalid",
        "iterations": int(iterations),
        "alpha": float(alpha),
        "w_data": float(w_data),
        "w_smooth": float(w_smooth),
        "max_deviation_m": float(max_deviation_m),
        "allow_cost_increase_ratio": float(allow_cost_increase_ratio),
        "accepted_updates": int(accepted),
        "rejected_updates": int(rejected),
        "valid_final": bool(valid)
    }

    return smooth_points, info


def smoothing_pipeline(
    raw_path_rc,
    passable,
    cost_map,
    resolution,
    origin_x,
    origin_y,
    shortcut_cost_ratio,
    resample_spacing,
    smooth_iterations,
    smooth_alpha,
    smooth_w_data,
    smooth_w_smooth,
    max_deviation,
    smooth_allow_cost_increase_ratio
):
    if raw_path_rc is None:
        return None, None, {
            "status": "no_raw_path"
        }

    shortcut_rc = cost_aware_shortcut(
        raw_path_rc,
        passable,
        cost_map,
        resolution,
        shortcut_cost_ratio
    )

    shortcut_xy = rc_path_to_xy(shortcut_rc, resolution, origin_x, origin_y)
    resampled_xy = resample_polyline(shortcut_xy, resample_spacing)

    smooth_xy, smooth_info = constrained_gradient_smooth(
        resampled_xy,
        passable,
        cost_map,
        resolution,
        origin_x,
        origin_y,
        iterations=smooth_iterations,
        alpha=smooth_alpha,
        w_data=smooth_w_data,
        w_smooth=smooth_w_smooth,
        max_deviation_m=max_deviation,
        allow_cost_increase_ratio=smooth_allow_cost_increase_ratio
    )

    valid_smooth = xy_path_is_valid(
        smooth_xy,
        passable,
        resolution,
        origin_x,
        origin_y,
        sample_step_m=resolution * 0.5
    )

    if valid_smooth:
        return shortcut_rc, smooth_xy, {
            "status": "cost_aware_shortcut_plus_constrained_gradient",
            "raw_points": int(len(raw_path_rc)),
            "shortcut_points": int(len(shortcut_rc)),
            "resampled_points": int(len(resampled_xy)),
            "smooth_points": int(len(smooth_xy)),
            "smooth_info": smooth_info
        }

    valid_resampled = xy_path_is_valid(
        resampled_xy,
        passable,
        resolution,
        origin_x,
        origin_y,
        sample_step_m=resolution * 0.5
    )

    if valid_resampled:
        return shortcut_rc, resampled_xy, {
            "status": "shortcut_resampled_fallback",
            "raw_points": int(len(raw_path_rc)),
            "shortcut_points": int(len(shortcut_rc)),
            "resampled_points": int(len(resampled_xy)),
            "smooth_points": int(len(resampled_xy)),
            "smooth_info": smooth_info
        }

    raw_xy = rc_path_to_xy(raw_path_rc, resolution, origin_x, origin_y)

    return raw_path_rc, raw_xy, {
        "status": "raw_astar_fallback",
        "raw_points": int(len(raw_path_rc)),
        "shortcut_points": int(len(shortcut_rc)),
        "smooth_info": smooth_info
    }


# ============================================================
# 路径中心安全走廊和速度标签
# ============================================================

def point_in_mask_xy(x, y, mask, resolution, origin_x, origin_y):
    r, c = xy_to_grid(x, y, resolution, origin_x, origin_y)

    if r < 0 or r >= mask.shape[0] or c < 0 or c >= mask.shape[1]:
        return False

    return bool(mask[r, c])


def draw_path_centered_corridor(
    points_xy,
    interaction_zone,
    resolution,
    origin_x,
    origin_y,
    shape,
    normal_corridor_radius,
    interaction_corridor_radius,
    sample_step_m
):
    """
    以轨迹中心线为中心生成安全走廊。
    注意：这里的安全走廊不是障碍物膨胀得到的。
    """
    h, w = shape
    corridor = np.zeros((h, w), dtype=np.uint8)

    if points_xy is None or len(points_xy) < 2:
        return corridor.astype(bool)

    for a, b in zip(points_xy[:-1], points_xy[1:]):
        ax, ay = a
        bx, by = b

        length = math.hypot(bx - ax, by - ay)
        n = max(2, int(math.ceil(length / sample_step_m)))

        for i in range(n + 1):
            t = i / float(n)
            x = ax * (1.0 - t) + bx * t
            y = ay * (1.0 - t) + by * t

            r, c = xy_to_grid(x, y, resolution, origin_x, origin_y)

            if r < 0 or r >= h or c < 0 or c >= w:
                continue

            in_interaction = bool(interaction_zone[r, c])

            radius_m = interaction_corridor_radius if in_interaction else normal_corridor_radius
            radius_cells = max(1, int(math.ceil(radius_m / resolution)))

            cv2.circle(
                corridor,
                (int(c), int(r)),
                int(radius_cells),
                1,
                thickness=-1
            )

    return corridor.astype(bool)


def compute_yaws(points_xy):
    yaws = []

    for i in range(len(points_xy)):
        if len(points_xy) == 1:
            yaws.append(0.0)
            continue

        if i < len(points_xy) - 1:
            dx = points_xy[i + 1][0] - points_xy[i][0]
            dy = points_xy[i + 1][1] - points_xy[i][1]
        else:
            dx = points_xy[i][0] - points_xy[i - 1][0]
            dy = points_xy[i][1] - points_xy[i - 1][1]

        yaws.append(float(math.atan2(dy, dx)))

    return yaws


def downsample_by_distance(points_xy, spacing_m):
    if points_xy is None or len(points_xy) == 0:
        return []

    out = [points_xy[0]]
    last = points_xy[0]

    for p in points_xy[1:]:
        if math.hypot(p[0] - last[0], p[1] - last[1]) >= spacing_m:
            out.append(p)
            last = p

    if out[-1] != points_xy[-1]:
        out.append(points_xy[-1])

    return out


def save_selected_path_with_speed_yaml(
    path_yaml,
    points_xy,
    selected_strategy,
    costs,
    interaction_zone,
    resolution,
    origin_x,
    origin_y,
    waypoint_spacing,
    normal_speed,
    interaction_speed,
    normal_corridor_radius,
    interaction_corridor_radius
):
    waypoints_xy = downsample_by_distance(points_xy, waypoint_spacing)
    yaws = compute_yaws(waypoints_xy)

    slow_count = 0
    normal_count = 0

    data = {
        "type": "fixed_path_centered_corridor_for_execution",
        "description": "Generated offline by Experiment 3. The robot must track this centerline path without online replanning.",
        "method": "clearance-aware weighted A* + cost-aware shortcut + constrained gradient smoothing + path-centered safety corridor",
        "execution_policy": {
            "allow_online_replanning": False,
            "allow_move_base_global_replanning": False,
            "on_large_tracking_error": "stop_and_report_error",
            "safety_corridor_type": "path_centered_corridor",
            "note": "The safety corridor is expanded from the selected trajectory centerline, not from obstacle boundaries."
        },
        "selected_strategy": selected_strategy,
        "costs": costs,
        "speed_profile": {
            "normal_speed": float(normal_speed),
            "interaction_speed": float(interaction_speed)
        },
        "corridor_profile": {
            "normal_corridor_radius": float(normal_corridor_radius),
            "interaction_corridor_radius": float(interaction_corridor_radius)
        },
        "waypoint_spacing_m": float(waypoint_spacing),
        "num_waypoints": int(len(waypoints_xy)),
        "waypoints": []
    }

    for i, ((x, y), yaw) in enumerate(zip(waypoints_xy, yaws)):
        in_zone = point_in_mask_xy(
            x,
            y,
            interaction_zone,
            resolution,
            origin_x,
            origin_y
        )

        if in_zone:
            target_speed = interaction_speed
            speed_zone = "interaction_low_speed_zone"
            corridor_radius = interaction_corridor_radius
            slow_count += 1
        else:
            target_speed = normal_speed
            speed_zone = "normal_speed_zone"
            corridor_radius = normal_corridor_radius
            normal_count += 1

        data["waypoints"].append({
            "index": int(i),
            "x": float(x),
            "y": float(y),
            "yaw": float(yaw),
            "target_speed": float(target_speed),
            "speed_zone": speed_zone,
            "corridor_radius_m": float(corridor_radius)
        })

    data["speed_profile"]["slow_waypoint_count"] = int(slow_count)
    data["speed_profile"]["normal_waypoint_count"] = int(normal_count)

    with open(path_yaml, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


# ============================================================
# 可视化
# ============================================================

def draw_xy_path(img, points_xy, resolution, origin_x, origin_y, map_h, color, thickness=2):
    if points_xy is None or len(points_xy) < 2:
        return

    pts = []

    for x, y in points_xy:
        r, c = xy_to_grid(x, y, resolution, origin_x, origin_y)
        pts.append(rc_to_img_xy((r, c), map_h))

    for p1, p2 in zip(pts[:-1], pts[1:]):
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def overlay_mask_color(img, mask_grid, color, alpha):
    """
    mask_grid 是 grid 坐标，显示到图像上要上下翻转。
    """
    mask_img = np.flipud(mask_grid.astype(bool))

    colored = img.copy()
    colored[mask_img] = color

    img[mask_img] = cv2.addWeighted(
        img[mask_img],
        1.0 - alpha,
        colored[mask_img],
        alpha,
        0
    )


def save_comparison_image(
    map_img,
    movable_mask,
    interaction_zone,
    corridor_mask,
    detour_xy,
    interaction_xy,
    selected_xy,
    selected_strategy,
    start_rc,
    goal_rc,
    resolution,
    origin_x,
    origin_y,
    out_path
):
    h, w = map_img.shape

    overlay = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)

    # path-centered corridor: green
    overlay_mask_color(overlay, corridor_mask, (0, 180, 0), 0.35)

    # interaction zone: yellow-green
    overlay_mask_color(overlay, interaction_zone, (0, 255, 255), 0.20)

    # movable object: orange
    overlay_mask_color(overlay, movable_mask, (0, 165, 255), 0.80)

    # detour red
    draw_xy_path(
        overlay,
        detour_xy,
        resolution,
        origin_x,
        origin_y,
        h,
        (0, 0, 255),
        thickness=2
    )

    # interaction blue
    draw_xy_path(
        overlay,
        interaction_xy,
        resolution,
        origin_x,
        origin_y,
        h,
        (255, 0, 0),
        thickness=2
    )

    # selected white
    draw_xy_path(
        overlay,
        selected_xy,
        resolution,
        origin_x,
        origin_y,
        h,
        (255, 255, 255),
        thickness=1
    )

    sx, sy = rc_to_img_xy(start_rc, h)
    gx, gy = rc_to_img_xy(goal_rc, h)

    cv2.circle(overlay, (sx, sy), 7, (0, 255, 255), -1)
    cv2.putText(
        overlay,
        "START",
        (sx + 8, sy - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.circle(overlay, (gx, gy), 7, (0, 255, 0), -1)
    cv2.putText(
        overlay,
        "GOAL",
        (gx + 8, gy - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        overlay,
        f"Selected: {selected_strategy}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        overlay,
        "Red=detour Blue=interaction White=selected Green=path-centered corridor Orange=movable",
        (10, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (0, 0, 255),
        1,
        cv2.LINE_AA
    )

    cv2.imwrite(out_path, overlay)


def save_costmap_image(cost_map, out_path):
    finite = np.isfinite(cost_map)

    vis = np.zeros_like(cost_map, dtype=np.float32)

    if finite.any():
        vals = cost_map[finite]
        lo = float(np.percentile(vals, 1))
        hi = float(np.percentile(vals, 98))

        if hi <= lo:
            hi = lo + 1.0

        vis[finite] = np.clip((cost_map[finite] - lo) / (hi - lo), 0.0, 1.0)

    vis_img = (np.flipud(vis) * 255).astype(np.uint8)
    color = cv2.applyColorMap(vis_img, cv2.COLORMAP_JET)

    cv2.imwrite(out_path, color)


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--map_yaml",
        default="../outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml"
    )

    parser.add_argument(
        "--movable_mask",
        default="../exp2_simple_affordance_ws/outputs/exp2_simple_soccer_movable_astar/soccer_ball_movable_mask.npy"
    )

    parser.add_argument(
        "--poses_yaml",
        default="/home/nsc/fetch_ws/src/fetch_semantic_nav/config/soccer_start_goal_poses.yaml"
    )

    parser.add_argument(
        "--fallback_goal_yaml",
        default="../exp1_open_vocab_vlmap_ws/outputs/open_vocab_2d_vlmap_full/queries/doorway/selected_goal_doorway.yaml"
    )

    parser.add_argument("--interaction_cost", type=float, default=5.0)
    parser.add_argument("--interaction_costs", default="0,3,5,8,10,12,15,20")

    parser.add_argument("--interaction_zone_radius", type=float, default=0.80)

    parser.add_argument("--normal_desired_clearance", type=float, default=0.30)
    parser.add_argument("--interaction_desired_clearance", type=float, default=0.10)
    parser.add_argument("--clearance_weight", type=float, default=10.0)

    parser.add_argument("--shortcut_cost_ratio", type=float, default=1.03)

    parser.add_argument("--resample_spacing", type=float, default=0.10)
    parser.add_argument("--smooth_iterations", type=int, default=250)
    parser.add_argument("--smooth_alpha", type=float, default=0.25)
    parser.add_argument("--smooth_w_data", type=float, default=0.12)
    parser.add_argument("--smooth_w_smooth", type=float, default=0.45)
    parser.add_argument("--max_deviation", type=float, default=0.20)
    parser.add_argument("--smooth_allow_cost_increase_ratio", type=float, default=1.02)

    parser.add_argument("--normal_corridor_radius", type=float, default=0.25)
    parser.add_argument("--interaction_corridor_radius", type=float, default=0.12)

    parser.add_argument("--normal_speed", type=float, default=0.20)
    parser.add_argument("--interaction_speed", type=float, default=0.07)

    parser.add_argument("--waypoint_spacing", type=float, default=0.15)

    parser.add_argument(
        "--out_dir",
        default="outputs/exp3_path_centered_corridor"
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ---------- 读取地图 ----------
    map_img_path, resolution, origin_x, origin_y = load_map_yaml(args.map_yaml)

    map_img = cv2.imread(map_img_path, cv2.IMREAD_GRAYSCALE)

    if map_img is None:
        raise RuntimeError(f"Failed to read map image: {map_img_path}")

    map_h, map_w = map_img.shape

    # PGM 图像 row=top，转换为 grid row=bottom。
    map_grid = np.flipud(map_img)

    free_mask = map_grid >= 250
    occupied_mask = ~free_mask

    # ---------- movable mask ----------
    movable_mask = np.load(args.movable_mask).astype(bool)

    if movable_mask.shape != free_mask.shape:
        raise RuntimeError(
            f"movable_mask shape {movable_mask.shape} != map shape {free_mask.shape}"
        )

    interaction_zone = make_interaction_zone(
        movable_mask,
        args.interaction_zone_radius,
        resolution
    )

    np.save(
        os.path.join(args.out_dir, "interaction_zone_mask.npy"),
        interaction_zone.astype(np.uint8)
    )

    # ---------- start / goal ----------
    start_xy_yaw, goal_xy_yaw = load_start_goal_from_poses_yaml(args.poses_yaml)

    if start_xy_yaw is None:
        raise RuntimeError(f"Cannot load start from {args.poses_yaml}")

    if goal_xy_yaw is None:
        goal_xy_yaw = load_goal_from_selected_goal_yaml(args.fallback_goal_yaml)

    if goal_xy_yaw is None:
        raise RuntimeError("Cannot load goal.")

    start_rc_raw = xy_to_grid(start_xy_yaw[0], start_xy_yaw[1], resolution, origin_x, origin_y)
    goal_rc_raw = xy_to_grid(goal_xy_yaw[0], goal_xy_yaw[1], resolution, origin_x, origin_y)

    # ---------- 基础 passable ----------
    # detour：movable 仍不可通行。
    detour_passable = free_mask & (~movable_mask)

    # interaction：movable 被允许通过。
    interaction_passable = free_mask | movable_mask

    # ---------- soft cost map ----------
    # detour 的距离障碍：普通 occupied + movable 都视为障碍。
    detour_obstacle_for_distance = occupied_mask | movable_mask

    detour_cost_map, detour_clearance, detour_desired = make_clearance_cost_map(
        passable=detour_passable,
        obstacle_for_distance=detour_obstacle_for_distance,
        interaction_zone=interaction_zone,
        resolution=resolution,
        normal_desired_clearance=args.normal_desired_clearance,
        interaction_desired_clearance=args.normal_desired_clearance,
        clearance_weight=args.clearance_weight
    )

    # interaction 的距离障碍：movable 不视为静态障碍。
    interaction_obstacle_for_distance = occupied_mask & (~movable_mask)

    interaction_cost_map, interaction_clearance, interaction_desired = make_clearance_cost_map(
        passable=interaction_passable,
        obstacle_for_distance=interaction_obstacle_for_distance,
        interaction_zone=interaction_zone,
        resolution=resolution,
        normal_desired_clearance=args.normal_desired_clearance,
        interaction_desired_clearance=args.interaction_desired_clearance,
        clearance_weight=args.clearance_weight
    )

    save_costmap_image(
        detour_cost_map,
        os.path.join(args.out_dir, "detour_soft_costmap.png")
    )

    save_costmap_image(
        interaction_cost_map,
        os.path.join(args.out_dir, "interaction_soft_costmap.png")
    )

    # ---------- start / goal 对齐到 passable cell ----------
    detour_start = nearest_passable_cell(start_rc_raw, detour_passable)
    detour_goal = nearest_passable_cell(goal_rc_raw, detour_passable)

    interaction_start = nearest_passable_cell(start_rc_raw, interaction_passable)
    interaction_goal = nearest_passable_cell(goal_rc_raw, interaction_passable)

    if interaction_start is None or interaction_goal is None:
        raise RuntimeError("Cannot find passable start/goal for interaction map.")

    # ---------- weighted A* ----------
    detour_raw = None

    if detour_start is not None and detour_goal is not None:
        detour_raw = weighted_astar(
            detour_passable,
            detour_cost_map,
            detour_start,
            detour_goal,
            resolution
        )

    interaction_raw = weighted_astar(
        interaction_passable,
        interaction_cost_map,
        interaction_start,
        interaction_goal,
        resolution
    )

    if interaction_raw is None:
        raise RuntimeError("Interaction weighted A* failed.")

    # ---------- smoothing ----------
    detour_shortcut = None
    detour_smooth_xy = None
    detour_smooth_info = {
        "status": "no_detour_path"
    }

    if detour_raw is not None:
        detour_shortcut, detour_smooth_xy, detour_smooth_info = smoothing_pipeline(
            detour_raw,
            detour_passable,
            detour_cost_map,
            resolution,
            origin_x,
            origin_y,
            args.shortcut_cost_ratio,
            args.resample_spacing,
            args.smooth_iterations,
            args.smooth_alpha,
            args.smooth_w_data,
            args.smooth_w_smooth,
            args.max_deviation,
            args.smooth_allow_cost_increase_ratio
        )

    interaction_shortcut, interaction_smooth_xy, interaction_smooth_info = smoothing_pipeline(
        interaction_raw,
        interaction_passable,
        interaction_cost_map,
        resolution,
        origin_x,
        origin_y,
        args.shortcut_cost_ratio,
        args.resample_spacing,
        args.smooth_iterations,
        args.smooth_alpha,
        args.smooth_w_data,
        args.smooth_w_smooth,
        args.max_deviation,
        args.smooth_allow_cost_increase_ratio
    )

    # ---------- 长度与穿越 movable ----------
    detour_raw_len = path_length_rc(detour_raw, resolution)
    interaction_raw_len = path_length_rc(interaction_raw, resolution)

    detour_smooth_len = path_length_xy(detour_smooth_xy)
    interaction_smooth_len = path_length_xy(interaction_smooth_xy)

    detour_cross, detour_hit_count = path_crosses_mask_xy(
        detour_smooth_xy,
        movable_mask,
        resolution,
        origin_x,
        origin_y,
        sample_step_m=resolution * 0.5
    )

    interaction_cross, interaction_hit_count = path_crosses_mask_xy(
        interaction_smooth_xy,
        movable_mask,
        resolution,
        origin_x,
        origin_y,
        sample_step_m=resolution * 0.5
    )

    # ---------- 软约束决策 ----------
    detour_total = None if detour_smooth_len is None else detour_smooth_len

    interaction_extra = float(args.interaction_cost) if interaction_cross else 0.0
    interaction_total = float(interaction_smooth_len) + interaction_extra

    if detour_total is None:
        selected_strategy = "interaction"
        selected_reason = "detour path not available"
    elif interaction_total < detour_total:
        selected_strategy = "interaction"
        selected_reason = "interaction_total_cost < detour_total_cost"
    else:
        selected_strategy = "detour"
        selected_reason = "detour_total_cost <= interaction_total_cost"

    selected_xy = interaction_smooth_xy if selected_strategy == "interaction" else detour_smooth_xy

    # ---------- 以 selected path 为中心生成安全走廊 ----------
    corridor_mask = draw_path_centered_corridor(
        selected_xy,
        interaction_zone,
        resolution,
        origin_x,
        origin_y,
        free_mask.shape,
        args.normal_corridor_radius,
        args.interaction_corridor_radius,
        sample_step_m=resolution * 0.5
    )

    np.save(
        os.path.join(args.out_dir, "selected_path_centered_corridor_mask.npy"),
        corridor_mask.astype(np.uint8)
    )

    # ---------- cost sweep ----------
    cost_values = [float(x.strip()) for x in args.interaction_costs.split(",") if x.strip()]
    sweep_rows = []

    for c_move in cost_values:
        i_total = float(interaction_smooth_len) + (c_move if interaction_cross else 0.0)

        if detour_total is None:
            selected = "interaction"
        elif i_total < detour_total:
            selected = "interaction"
        else:
            selected = "detour"

        sweep_rows.append({
            "interaction_cost": float(c_move),
            "detour_total_cost": None if detour_total is None else float(detour_total),
            "interaction_path_length_m": float(interaction_smooth_len),
            "interaction_total_cost": float(i_total),
            "selected_strategy": selected
        })

    # ---------- 保存 selected path with speed ----------
    costs = {
        "detour_total_cost": None if detour_total is None else float(detour_total),
        "interaction_path_length_m": float(interaction_smooth_len),
        "interaction_cost": float(args.interaction_cost),
        "interaction_total_cost": float(interaction_total),
        "interaction_crosses_movable": bool(interaction_cross),
        "selected_reason": selected_reason
    }

    selected_yaml = os.path.join(args.out_dir, "selected_path_with_speed.yaml")

    save_selected_path_with_speed_yaml(
        selected_yaml,
        selected_xy,
        selected_strategy,
        costs,
        interaction_zone,
        resolution,
        origin_x,
        origin_y,
        args.waypoint_spacing,
        args.normal_speed,
        args.interaction_speed,
        args.normal_corridor_radius,
        args.interaction_corridor_radius
    )

    # ---------- 保存图像 ----------
    comparison_png = os.path.join(args.out_dir, "exp3_path_centered_corridor_comparison.png")

    save_comparison_image(
        map_img=map_img,
        movable_mask=movable_mask,
        interaction_zone=interaction_zone,
        corridor_mask=corridor_mask,
        detour_xy=detour_smooth_xy,
        interaction_xy=interaction_smooth_xy,
        selected_xy=selected_xy,
        selected_strategy=selected_strategy,
        start_rc=interaction_start,
        goal_rc=interaction_goal,
        resolution=resolution,
        origin_x=origin_x,
        origin_y=origin_y,
        out_path=comparison_png
    )

    # ---------- 保存 npy ----------
    if detour_raw is not None:
        np.save(
            os.path.join(args.out_dir, "detour_raw_path_rc.npy"),
            np.array(detour_raw, dtype=np.int32)
        )

    np.save(
        os.path.join(args.out_dir, "interaction_raw_path_rc.npy"),
        np.array(interaction_raw, dtype=np.int32)
    )

    if detour_smooth_xy is not None:
        np.save(
            os.path.join(args.out_dir, "detour_smooth_path_xy.npy"),
            np.array(detour_smooth_xy, dtype=np.float32)
        )

    np.save(
        os.path.join(args.out_dir, "interaction_smooth_path_xy.npy"),
        np.array(interaction_smooth_xy, dtype=np.float32)
    )

    np.save(
        os.path.join(args.out_dir, "selected_path_xy.npy"),
        np.array(selected_xy, dtype=np.float32)
    )

    # ---------- 保存 csv ----------
    sweep_csv = os.path.join(args.out_dir, "exp3_cost_sweep.csv")

    with open(sweep_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "interaction_cost",
                "detour_total_cost",
                "interaction_path_length_m",
                "interaction_total_cost",
                "selected_strategy"
            ]
        )

        writer.writeheader()

        for row in sweep_rows:
            writer.writerow(row)

    # ---------- 保存 json ----------
    result_json = os.path.join(args.out_dir, "exp3_path_centered_corridor_result.json")

    result = {
        "experiment": "exp3_path_centered_corridor_soft_constraint_navigation",
        "method": "clearance-aware weighted A* + cost-aware shortcut + constrained gradient smoothing + path-centered safety corridor",
        "description": "The safety corridor is expanded from the selected trajectory centerline, not from obstacle boundaries. The robot must track the fixed path without online replanning.",
        "inputs": {
            "map_yaml": args.map_yaml,
            "movable_mask": args.movable_mask,
            "poses_yaml": args.poses_yaml,
            "fallback_goal_yaml": args.fallback_goal_yaml
        },
        "parameters": {
            "interaction_cost": float(args.interaction_cost),
            "interaction_zone_radius": float(args.interaction_zone_radius),
            "normal_desired_clearance": float(args.normal_desired_clearance),
            "interaction_desired_clearance": float(args.interaction_desired_clearance),
            "clearance_weight": float(args.clearance_weight),
            "shortcut_cost_ratio": float(args.shortcut_cost_ratio),
            "resample_spacing": float(args.resample_spacing),
            "smooth_iterations": int(args.smooth_iterations),
            "smooth_alpha": float(args.smooth_alpha),
            "smooth_w_data": float(args.smooth_w_data),
            "smooth_w_smooth": float(args.smooth_w_smooth),
            "max_deviation": float(args.max_deviation),
            "smooth_allow_cost_increase_ratio": float(args.smooth_allow_cost_increase_ratio),
            "normal_corridor_radius": float(args.normal_corridor_radius),
            "interaction_corridor_radius": float(args.interaction_corridor_radius),
            "normal_speed": float(args.normal_speed),
            "interaction_speed": float(args.interaction_speed),
            "waypoint_spacing": float(args.waypoint_spacing)
        },
        "map": {
            "resolution": float(resolution),
            "origin": [float(origin_x), float(origin_y), 0.0],
            "shape_hw": [int(map_h), int(map_w)]
        },
        "planning": {
            "detour_success": detour_raw is not None,
            "detour_raw_length_m": None if detour_raw_len is None else float(detour_raw_len),
            "detour_smooth_length_m": None if detour_smooth_len is None else float(detour_smooth_len),
            "detour_crosses_movable": bool(detour_cross),
            "detour_movable_hit_count": int(detour_hit_count),
            "detour_smoothing": detour_smooth_info,
            "interaction_success": interaction_raw is not None,
            "interaction_raw_length_m": float(interaction_raw_len),
            "interaction_smooth_length_m": float(interaction_smooth_len),
            "interaction_crosses_movable": bool(interaction_cross),
            "interaction_movable_hit_count": int(interaction_hit_count),
            "interaction_smoothing": interaction_smooth_info
        },
        "decision": {
            "detour_total_cost": None if detour_total is None else float(detour_total),
            "interaction_total_cost": float(interaction_total),
            "interaction_cost": float(args.interaction_cost),
            "selected_strategy": selected_strategy,
            "selected_reason": selected_reason
        },
        "execution_policy": {
            "allow_online_replanning": False,
            "allow_move_base_global_replanning": False,
            "fixed_path_file": selected_yaml,
            "safety_corridor_file": os.path.join(args.out_dir, "selected_path_centered_corridor_mask.npy"),
            "on_large_tracking_error": "stop_and_report_error"
        },
        "outputs": {
            "selected_path_with_speed_yaml": selected_yaml,
            "comparison_png": comparison_png,
            "result_json": result_json,
            "cost_sweep_csv": sweep_csv,
            "detour_soft_costmap_png": os.path.join(args.out_dir, "detour_soft_costmap.png"),
            "interaction_soft_costmap_png": os.path.join(args.out_dir, "interaction_soft_costmap.png"),
            "interaction_zone_mask": os.path.join(args.out_dir, "interaction_zone_mask.npy"),
            "path_centered_corridor_mask": os.path.join(args.out_dir, "selected_path_centered_corridor_mask.npy")
        }
    }

    with open(result_json, "w") as f:
        json.dump(result, f, indent=2)

    print("")
    print("Done.")
    print("Method:")
    print("  clearance-aware weighted A*")
    print("  + cost-aware shortcut")
    print("  + constrained gradient smoothing")
    print("  + path-centered safety corridor")
    print("")
    print("Detour success:", detour_raw is not None)
    print("Detour raw length:", detour_raw_len)
    print("Detour smooth length:", detour_smooth_len)
    print("Detour crosses movable:", detour_cross, "hit_count:", detour_hit_count)
    print("")
    print("Interaction raw length:", interaction_raw_len)
    print("Interaction smooth length:", interaction_smooth_len)
    print("Interaction crosses movable:", interaction_cross, "hit_count:", interaction_hit_count)
    print("")
    print("Detour total:", detour_total)
    print("Interaction cost:", args.interaction_cost)
    print("Interaction total:", interaction_total)
    print("Selected:", selected_strategy)
    print("Reason:", selected_reason)
    print("")
    print("Saved:")
    print("  selected path:", selected_yaml)
    print("  comparison image:", comparison_png)
    print("  result json:", result_json)
    print("  cost sweep:", sweep_csv)
    print("  path-centered corridor:", os.path.join(args.out_dir, "selected_path_centered_corridor_mask.npy"))


if __name__ == "__main__":
    main()
