#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
exp3_soft_constraint_planner.py

实验三：软约束导航 + 固定路径生成。

当前方法：
  A*
  -> line-of-sight shortcut
  -> constrained gradient smoothing
  -> collision checking
  -> fixed selected_path.yaml

核心思想：
  1. detour path:
       movable object 仍然被视为障碍物。
  2. interaction path:
       movable object 被视为可通行区域。
  3. 比较总代价：
       C_detour = L_detour
       C_interaction = L_interaction + interaction_cost
  4. 选择总代价更低的路径。
  5. 将最终路径保存为 selected_path.yaml。
     后续机器人执行时只能跟踪该文件，不允许在线重规划。
"""

import os
import re
import cv2
import csv
import json
import yaml
import math
import heapq
import argparse
import numpy as np


# ============================================================
# 一、基础工具
# ============================================================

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


def xy_to_grid(x, y, resolution, origin_x, origin_y):
    """
    world x,y -> grid r,c。
    这里的 r=0 表示地图底部。
    """
    c = int(math.floor((x - origin_x) / resolution))
    r = int(math.floor((y - origin_y) / resolution))
    return r, c


def grid_to_xy(r, c, resolution, origin_x, origin_y):
    x = origin_x + (float(c) + 0.5) * resolution
    y = origin_y + (float(r) + 0.5) * resolution
    return x, y


def rc_to_img_xy(rc, map_h):
    """
    grid r,c -> image x,y。
    PGM 图像 y 轴和 grid r 方向相反，所以要翻转。
    """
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


# ============================================================
# 二、A* 路径规划
# ============================================================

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


def reconstruct(parent, cur):
    path = [cur]

    while cur in parent:
        cur = parent[cur]
        path.append(cur)

    path.reverse()
    return path


def astar(passable, start, goal):
    """
    标准 8 邻域 A*。
    """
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


# ============================================================
# 三、路径长度、mask 判断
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
    """
    检查连续 XY 路径是否穿过某个 mask。
    这里对每段轨迹密集采样，比只检查 waypoint 更可靠。
    """
    if points_xy is None or len(points_xy) < 2:
        return False, 0

    h, w = mask.shape
    hit_cells = set()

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
                hit_cells.add((r, c))

    return len(hit_cells) > 0, len(hit_cells)


# ============================================================
# 四、shortcut 视线剪枝
# ============================================================

def bresenham_cells(a, b):
    """
    返回从 a 到 b 的栅格直线经过的 cell。
    """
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


def line_of_sight_rc(passable, a, b):
    h, w = passable.shape

    for r, c in bresenham_cells(a, b):
        if r < 0 or r >= h or c < 0 or c >= w:
            return False

        if not passable[r, c]:
            return False

    return True


def shortcut_path(path_rc, passable):
    """
    视线剪枝：
      如果两个远处点之间没有障碍，就删除中间冗余点。
    """
    if path_rc is None or len(path_rc) <= 2:
        return path_rc

    out = [path_rc[0]]
    i = 0

    while i < len(path_rc) - 1:
        j = len(path_rc) - 1

        while j > i + 1:
            if line_of_sight_rc(passable, path_rc[i], path_rc[j]):
                break
            j -= 1

        out.append(path_rc[j])
        i = j

    return out


# ============================================================
# 五、约束梯度平滑
# ============================================================

def rc_path_to_xy(path_rc, resolution, origin_x, origin_y):
    if path_rc is None:
        return None

    return [
        grid_to_xy(r, c, resolution, origin_x, origin_y)
        for r, c in path_rc
    ]


def resample_polyline(points_xy, spacing_m):
    """
    对折线路径按固定距离重新采样。
    梯度平滑需要点间距比较均匀。
    """
    if points_xy is None or len(points_xy) < 2:
        return points_xy

    out = [points_xy[0]]

    for a, b in zip(points_xy[:-1], points_xy[1:]):
        ax, ay = a
        bx, by = b

        dx = bx - ax
        dy = by - ay

        length = math.hypot(dx, dy)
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


def xy_point_is_passable(x, y, passable, resolution, origin_x, origin_y):
    h, w = passable.shape
    r, c = xy_to_grid(x, y, resolution, origin_x, origin_y)

    if r < 0 or r >= h or c < 0 or c >= w:
        return False

    return bool(passable[r, c])


def xy_segment_is_valid(a, b, passable, resolution, origin_x, origin_y, sample_step_m):
    ax, ay = a
    bx, by = b

    dist = math.hypot(bx - ax, by - ay)
    n = max(2, int(math.ceil(dist / sample_step_m)))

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
        if not xy_segment_is_valid(
            a,
            b,
            passable,
            resolution,
            origin_x,
            origin_y,
            sample_step_m
        ):
            return False

    return True


def constrained_gradient_smooth(
    points_xy,
    passable,
    resolution,
    origin_x,
    origin_y,
    iterations=250,
    alpha=0.25,
    w_data=0.12,
    w_smooth=0.45,
    max_deviation_m=0.25
):
    """
    约束梯度平滑。

    目标：
      1. 路径变平滑。
      2. 不明显偏离原始路径。
      3. 不进入障碍区域。
      4. 不改变原始路径拓扑。

    更新形式：
      q_i <- q_i
             + alpha * w_data   * (p_i_original - q_i)
             + alpha * w_smooth * (q_{i-1} + q_{i+1} - 2q_i)

    约束：
      1. 起点和终点固定。
      2. 每个点不能离原始采样点超过 max_deviation_m。
      3. 更新后的点必须在 passable 区域。
      4. 更新后的相邻线段必须仍然安全。
    """
    if points_xy is None or len(points_xy) < 3:
        return points_xy, {
            "status": "too_few_points",
            "iterations": 0,
            "max_deviation_m": max_deviation_m
        }

    original = np.array(points_xy, dtype=np.float64)
    smooth = original.copy()

    sample_step_m = resolution * 0.5
    accepted_updates = 0
    rejected_updates = 0

    for _ in range(iterations):
        for i in range(1, len(smooth) - 1):
            qi = smooth[i].copy()

            data_term = original[i] - smooth[i]
            smooth_term = smooth[i - 1] + smooth[i + 1] - 2.0 * smooth[i]

            candidate = smooth[i] + alpha * (
                w_data * data_term + w_smooth * smooth_term
            )

            # 限制最大偏离，避免平滑改变原始规划通道。
            delta = candidate - original[i]
            dev = np.linalg.norm(delta)

            if dev > max_deviation_m:
                candidate = original[i] + delta / dev * max_deviation_m

            cand_tuple = (float(candidate[0]), float(candidate[1]))

            # 点本身必须可通行。
            if not xy_point_is_passable(
                cand_tuple[0],
                cand_tuple[1],
                passable,
                resolution,
                origin_x,
                origin_y
            ):
                rejected_updates += 1
                continue

            prev_tuple = (float(smooth[i - 1][0]), float(smooth[i - 1][1]))
            next_tuple = (float(smooth[i + 1][0]), float(smooth[i + 1][1]))

            # 更新后相邻线段也必须安全。
            valid_prev = xy_segment_is_valid(
                prev_tuple,
                cand_tuple,
                passable,
                resolution,
                origin_x,
                origin_y,
                sample_step_m
            )

            valid_next = xy_segment_is_valid(
                cand_tuple,
                next_tuple,
                passable,
                resolution,
                origin_x,
                origin_y,
                sample_step_m
            )

            if not (valid_prev and valid_next):
                rejected_updates += 1
                continue

            smooth[i] = candidate
            accepted_updates += 1

    smooth_points = [(float(p[0]), float(p[1])) for p in smooth]

    valid_final = xy_path_is_valid(
        smooth_points,
        passable,
        resolution,
        origin_x,
        origin_y,
        sample_step_m
    )

    status = "gradient_smoothing_valid" if valid_final else "gradient_smoothing_invalid"

    info = {
        "status": status,
        "iterations": int(iterations),
        "alpha": float(alpha),
        "w_data": float(w_data),
        "w_smooth": float(w_smooth),
        "max_deviation_m": float(max_deviation_m),
        "accepted_updates": int(accepted_updates),
        "rejected_updates": int(rejected_updates),
        "valid_final": bool(valid_final)
    }

    return smooth_points, info


def smooth_pipeline(
    raw_path_rc,
    passable,
    resolution,
    origin_x,
    origin_y,
    resample_spacing_m,
    smooth_iterations,
    smooth_alpha,
    w_data,
    w_smooth,
    max_deviation_m
):
    """
    完整平滑流程：
      raw A*
      -> shortcut
      -> resample
      -> constrained gradient smoothing
      -> collision check

    如果梯度平滑结果不安全，则退回 resampled shortcut。
    如果 resampled shortcut 也不安全，则退回 raw A*。
    """
    if raw_path_rc is None:
        return None, None, {
            "status": "no_raw_path"
        }

    shortcut_rc = shortcut_path(raw_path_rc, passable)
    shortcut_xy = rc_path_to_xy(shortcut_rc, resolution, origin_x, origin_y)
    resampled_xy = resample_polyline(shortcut_xy, resample_spacing_m)

    smooth_xy, smooth_info = constrained_gradient_smooth(
        resampled_xy,
        passable,
        resolution,
        origin_x,
        origin_y,
        iterations=smooth_iterations,
        alpha=smooth_alpha,
        w_data=w_data,
        w_smooth=w_smooth,
        max_deviation_m=max_deviation_m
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
        info = {
            "status": "shortcut_plus_constrained_gradient",
            "raw_points": int(len(raw_path_rc)),
            "shortcut_points": int(len(shortcut_rc)),
            "resampled_points": int(len(resampled_xy)),
            "smooth_points": int(len(smooth_xy)),
            "smooth_info": smooth_info
        }
        return shortcut_rc, smooth_xy, info

    valid_resampled = xy_path_is_valid(
        resampled_xy,
        passable,
        resolution,
        origin_x,
        origin_y,
        sample_step_m=resolution * 0.5
    )

    if valid_resampled:
        info = {
            "status": "shortcut_resampled_fallback",
            "raw_points": int(len(raw_path_rc)),
            "shortcut_points": int(len(shortcut_rc)),
            "resampled_points": int(len(resampled_xy)),
            "smooth_points": int(len(resampled_xy)),
            "smooth_info": smooth_info
        }
        return shortcut_rc, resampled_xy, info

    raw_xy = rc_path_to_xy(raw_path_rc, resolution, origin_x, origin_y)

    info = {
        "status": "raw_astar_fallback",
        "raw_points": int(len(raw_path_rc)),
        "shortcut_points": int(len(shortcut_rc)),
        "resampled_points": int(len(resampled_xy)),
        "smooth_points": int(len(raw_xy)),
        "smooth_info": smooth_info
    }

    return raw_path_rc, raw_xy, info


# ============================================================
# 六、保存固定执行路径
# ============================================================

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


def save_selected_path_yaml(path_yaml, points_xy, selected_strategy, costs, waypoint_spacing_m):
    waypoints_xy = downsample_by_distance(points_xy, waypoint_spacing_m)
    yaws = compute_yaws(waypoints_xy)

    data = {
        "type": "fixed_smoothed_path_for_execution",
        "description": "Generated offline by Experiment 3. The robot must track this path without online replanning.",
        "execution_policy": {
            "allow_online_replanning": False,
            "allow_move_base_global_replanning": False,
            "on_large_tracking_error": "stop_and_report_error",
            "note": "The path cost is valid only if the robot follows this fixed path."
        },
        "selected_strategy": selected_strategy,
        "costs": costs,
        "waypoint_spacing_m": float(waypoint_spacing_m),
        "num_waypoints": int(len(waypoints_xy)),
        "waypoints": []
    }

    for i, ((x, y), yaw) in enumerate(zip(waypoints_xy, yaws)):
        data["waypoints"].append({
            "index": int(i),
            "x": float(x),
            "y": float(y),
            "yaw": float(yaw)
        })

    with open(path_yaml, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


# ============================================================
# 七、可视化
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


def save_comparison_image(
    map_img,
    movable_mask,
    detour_path_xy,
    interaction_path_xy,
    selected_path_xy,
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

    movable_img = np.flipud(movable_mask)
    overlay[movable_img] = (0, 165, 255)

    # detour：红色
    draw_xy_path(
        overlay,
        detour_path_xy,
        resolution,
        origin_x,
        origin_y,
        h,
        (0, 0, 255),
        thickness=2
    )

    # interaction：蓝色
    draw_xy_path(
        overlay,
        interaction_path_xy,
        resolution,
        origin_x,
        origin_y,
        h,
        (255, 0, 0),
        thickness=2
    )

    # selected：白色细线叠加，强调最终固定执行路径。
    draw_xy_path(
        overlay,
        selected_path_xy,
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
        f"Exp3 selected: {selected_strategy}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        overlay,
        "Red=detour, Blue=interaction, White=selected, Orange=movable",
        (10, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 255),
        1,
        cv2.LINE_AA
    )

    cv2.imwrite(out_path, overlay)


# ============================================================
# 八、主流程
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

    parser.add_argument("--safety_margin", type=float, default=0.10)
    parser.add_argument("--interaction_cost", type=float, default=5.0)
    parser.add_argument("--interaction_costs", default="0,3,5,8,10,12,15,20")

    parser.add_argument("--resample_spacing", type=float, default=0.10)
    parser.add_argument("--smooth_iterations", type=int, default=250)
    parser.add_argument("--smooth_alpha", type=float, default=0.25)
    parser.add_argument("--smooth_w_data", type=float, default=0.12)
    parser.add_argument("--smooth_w_smooth", type=float, default=0.45)
    parser.add_argument("--max_deviation", type=float, default=0.25)

    parser.add_argument("--waypoint_spacing", type=float, default=0.15)

    parser.add_argument(
        "--out_dir",
        default="outputs/exp3_soft_constraint_nav"
    )

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ---------- 读取 occupancy map ----------
    map_img_path, resolution, origin_x, origin_y = parse_map_yaml(args.map_yaml)
    map_img = cv2.imread(map_img_path, cv2.IMREAD_GRAYSCALE)

    if map_img is None:
        raise RuntimeError(f"Failed to read map image: {map_img_path}")

    map_h, map_w = map_img.shape

    # PGM 图像 row=top，转换成 grid row=bottom。
    map_grid = np.flipud(map_img)

    free_mask = map_grid >= 250
    occupied_mask = ~free_mask

    # ---------- 读取 movable mask ----------
    movable_mask = np.load(args.movable_mask).astype(bool)

    if movable_mask.shape != free_mask.shape:
        raise RuntimeError(
            f"movable_mask shape {movable_mask.shape} != map shape {free_mask.shape}"
        )

    # ---------- 读取 start / goal ----------
    start_xy_yaw, goal_xy_yaw = load_start_goal_from_poses_yaml(args.poses_yaml)

    if start_xy_yaw is None:
        raise RuntimeError(f"Cannot load start from {args.poses_yaml}")

    if goal_xy_yaw is None:
        goal_xy_yaw = load_goal_from_selected_goal_yaml(args.fallback_goal_yaml)

    if goal_xy_yaw is None:
        raise RuntimeError("Cannot load goal.")

    start_rc_raw = xy_to_grid(start_xy_yaw[0], start_xy_yaw[1], resolution, origin_x, origin_y)
    goal_rc_raw = xy_to_grid(goal_xy_yaw[0], goal_xy_yaw[1], resolution, origin_x, origin_y)

    # ---------- 构建 detour / interaction passable map ----------
    # detour：movable 仍是障碍。
    detour_passable_raw = free_mask & (~movable_mask)

    # interaction：movable 被视为可通行。
    interaction_passable_raw = free_mask | movable_mask

    if args.safety_margin > 0:
        # detour 的安全距离：普通障碍 + movable 都算障碍。
        detour_dist = cv2.distanceTransform(
            detour_passable_raw.astype(np.uint8),
            cv2.DIST_L2,
            5
        ) * resolution

        detour_passable = detour_passable_raw & (detour_dist >= args.safety_margin)

        # interaction 的安全距离：movable 不算障碍，静态障碍才算障碍。
        interaction_dist = cv2.distanceTransform(
            interaction_passable_raw.astype(np.uint8),
            cv2.DIST_L2,
            5
        ) * resolution

        interaction_passable = interaction_passable_raw & (interaction_dist >= args.safety_margin)
    else:
        detour_passable = detour_passable_raw
        interaction_passable = interaction_passable_raw

    detour_start = nearest_passable_cell(start_rc_raw, detour_passable)
    detour_goal = nearest_passable_cell(goal_rc_raw, detour_passable)

    interaction_start = nearest_passable_cell(start_rc_raw, interaction_passable)
    interaction_goal = nearest_passable_cell(goal_rc_raw, interaction_passable)

    if interaction_start is None or interaction_goal is None:
        raise RuntimeError("Cannot find passable start/goal for interaction map.")

    # ---------- A* 规划 ----------
    detour_raw = None

    if detour_start is not None and detour_goal is not None:
        detour_raw = astar(detour_passable, detour_start, detour_goal)

    interaction_raw = astar(interaction_passable, interaction_start, interaction_goal)

    if interaction_raw is None:
        raise RuntimeError("Interaction A* failed.")

    # ---------- shortcut + 约束梯度平滑 ----------
    detour_shortcut = None
    detour_smooth_xy = None
    detour_smooth_info = {
        "status": "no_detour_path"
    }

    if detour_raw is not None:
        detour_shortcut, detour_smooth_xy, detour_smooth_info = smooth_pipeline(
            detour_raw,
            detour_passable,
            resolution,
            origin_x,
            origin_y,
            args.resample_spacing,
            args.smooth_iterations,
            args.smooth_alpha,
            args.smooth_w_data,
            args.smooth_w_smooth,
            args.max_deviation
        )

    interaction_shortcut, interaction_smooth_xy, interaction_smooth_info = smooth_pipeline(
        interaction_raw,
        interaction_passable,
        resolution,
        origin_x,
        origin_y,
        args.resample_spacing,
        args.smooth_iterations,
        args.smooth_alpha,
        args.smooth_w_data,
        args.smooth_w_smooth,
        args.max_deviation
    )

    # ---------- 长度和穿越 movable 判断 ----------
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
    interaction_total = interaction_smooth_len + interaction_extra

    if detour_total is None:
        selected_strategy = "interaction"
        selected_reason = "detour path not available"
    elif interaction_total < detour_total:
        selected_strategy = "interaction"
        selected_reason = "interaction_total_cost < detour_total_cost"
    else:
        selected_strategy = "detour"
        selected_reason = "detour_total_cost <= interaction_total_cost"

    selected_path_xy = interaction_smooth_xy if selected_strategy == "interaction" else detour_smooth_xy

    costs = {
        "detour_total_cost": None if detour_total is None else float(detour_total),
        "interaction_path_length_m": float(interaction_smooth_len),
        "interaction_cost": float(args.interaction_cost),
        "interaction_total_cost": float(interaction_total),
        "interaction_crosses_movable": bool(interaction_cross),
        "selected_reason": selected_reason
    }

    # ---------- cost sweep ----------
    cost_values = [float(x.strip()) for x in args.interaction_costs.split(",") if x.strip()]
    sweep_rows = []

    for c_move in cost_values:
        i_total = interaction_smooth_len + (c_move if interaction_cross else 0.0)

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

    # ---------- 保存结果 ----------
    selected_yaml = os.path.join(args.out_dir, "selected_path.yaml")
    comparison_png = os.path.join(args.out_dir, "exp3_decision_comparison.png")
    result_json = os.path.join(args.out_dir, "exp3_soft_constraint_result.json")
    sweep_csv = os.path.join(args.out_dir, "exp3_cost_sweep.csv")

    save_selected_path_yaml(
        selected_yaml,
        selected_path_xy,
        selected_strategy,
        costs,
        waypoint_spacing_m=args.waypoint_spacing
    )

    save_comparison_image(
        map_img=map_img,
        movable_mask=movable_mask,
        detour_path_xy=detour_smooth_xy,
        interaction_path_xy=interaction_smooth_xy,
        selected_path_xy=selected_path_xy,
        selected_strategy=selected_strategy,
        start_rc=interaction_start,
        goal_rc=interaction_goal,
        resolution=resolution,
        origin_x=origin_x,
        origin_y=origin_y,
        out_path=comparison_png
    )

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

    result = {
        "experiment": "exp3_soft_constraint_navigation",
        "method": "A* + line-of-sight shortcut + constrained gradient smoothing",
        "description": "Two candidate paths are generated offline. The final selected path is saved as fixed waypoints and must be executed without online replanning.",
        "inputs": {
            "map_yaml": args.map_yaml,
            "movable_mask": args.movable_mask,
            "poses_yaml": args.poses_yaml,
            "fallback_goal_yaml": args.fallback_goal_yaml
        },
        "parameters": {
            "safety_margin": float(args.safety_margin),
            "interaction_cost": float(args.interaction_cost),
            "resample_spacing": float(args.resample_spacing),
            "smooth_iterations": int(args.smooth_iterations),
            "smooth_alpha": float(args.smooth_alpha),
            "smooth_w_data": float(args.smooth_w_data),
            "smooth_w_smooth": float(args.smooth_w_smooth),
            "max_deviation": float(args.max_deviation),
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
            "detour_smoothing": detour_smooth_info,
            "detour_crosses_movable": bool(detour_cross),
            "detour_movable_hit_count": int(detour_hit_count),
            "interaction_success": interaction_raw is not None,
            "interaction_raw_length_m": float(interaction_raw_len),
            "interaction_smooth_length_m": float(interaction_smooth_len),
            "interaction_smoothing": interaction_smooth_info,
            "interaction_crosses_movable": bool(interaction_cross),
            "interaction_movable_hit_count": int(interaction_hit_count)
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
            "fixed_path_file": selected_yaml
        },
        "outputs": {
            "selected_path_yaml": selected_yaml,
            "comparison_png": comparison_png,
            "result_json": result_json,
            "cost_sweep_csv": sweep_csv
        }
    }

    with open(result_json, "w") as f:
        json.dump(result, f, indent=2)

    print("")
    print("Done.")
    print("Method: A* + shortcut + constrained gradient smoothing")
    print("")
    print("Detour success:", detour_raw is not None)
    print("Detour raw length:", detour_raw_len)
    print("Detour smooth length:", detour_smooth_len)
    print("Detour crosses movable:", detour_cross, "hit_count:", detour_hit_count)
    print("Detour smoothing:", detour_smooth_info.get("status"))
    print("")
    print("Interaction raw length:", interaction_raw_len)
    print("Interaction smooth length:", interaction_smooth_len)
    print("Interaction crosses movable:", interaction_cross, "hit_count:", interaction_hit_count)
    print("Interaction smoothing:", interaction_smooth_info.get("status"))
    print("")
    print("Interaction cost:", args.interaction_cost)
    print("Detour total:", detour_total)
    print("Interaction total:", interaction_total)
    print("Selected:", selected_strategy)
    print("Reason:", selected_reason)
    print("")
    print("Saved:")
    print("  selected path:", selected_yaml)
    print("  comparison image:", comparison_png)
    print("  result json:", result_json)
    print("  cost sweep:", sweep_csv)


if __name__ == "__main__":
    main()
