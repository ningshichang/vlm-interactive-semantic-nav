#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
exp2_simple_affordance_astar.py

实验二：简单 movable affordance + A* 路径规划。

当前实验二只做一件事：
  手动指定某个语义物体具有 movable affordance，
  然后比较普通 A* 和 affordance A* 的路径差异。

不做：
  1. 不做交互代价。
  2. 不做软约束导航。
  3. 不做机械臂动作。
  4. 不自动根据大小/形状判断 affordance。

当前版本的 affordance 规则来自：
  config/affordance_objects.json

例如：
  soccer ball -> movable

以后扩展时，可以把 chair/table/small object 等按同样格式加入配置文件。
"""

import os
import re
import cv2
import yaml
import json
import math
import heapq
import argparse
import numpy as np
import torch


# ============================================================
# 基础工具
# ============================================================

def safe_name(text):
    text = text.strip().lower()
    text = re.sub(r"[^a-zA-Z0-9_\-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text if text else "query"


def parse_map_yaml(yaml_path):
    """
    解析 ROS map yaml。
    返回 PGM 图像路径、分辨率、origin。
    """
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
    世界坐标 x,y -> grid row,col。
    注意：row=0 是地图底部，不是图像顶部。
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
    grid row,col -> 图像显示坐标 x,y。
    因为 PGM 图像 row=0 在顶部，所以这里要上下翻转。
    """
    r, c = rc
    return int(c), int(map_h - 1 - r)


def inflate_mask(mask, radius_m, resolution):
    """
    对 mask 做膨胀。

    足球在地图里可能只有少量 cell。
    膨胀后更像一个实际机器人需要处理的可移动区域。
    """
    if radius_m <= 0:
        return mask.copy()

    radius_cells = max(1, int(math.ceil(radius_m / resolution)))
    k = 2 * radius_cells + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    out = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
    return out.astype(bool)


# ============================================================
# 读取 start / goal
# ============================================================

def load_start_goal_from_poses_yaml(poses_yaml):
    """
    优先从 soccer_start_goal_poses.yaml 中读取 start 和 goal。

    这个文件如果有：
      poses:
        start:
          x: ...
          y: ...
        goal:
          x: ...
          y: ...

    就用它作为实验二 A* 的起点和终点。
    """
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
    """
    如果 poses_yaml 中没有 goal，就从实验一 query 结果读取 goal。
    例如 selected_goal_doorway.yaml。
    """
    if not os.path.exists(goal_yaml):
        return None

    data = yaml.safe_load(open(goal_yaml, "r"))
    if data is None or "goal" not in data:
        return None

    g = data["goal"]
    return (float(g["x"]), float(g["y"]), float(g.get("yaw", 0.0)))


# ============================================================
# CLIP / VLMap 查询
# ============================================================

def encode_text_query(clip_model, query, device):
    """
    用 CLIP text encoder 编码文本 query。

    为了稳定，不只用 "soccer ball"，还会用多个 prompt：
      a photo of a soccer ball
      an indoor photo of a soccer ball
      a scene containing a soccer ball
    """
    import clip

    templates = [
        "{}",
        "a photo of a {}",
        "a photo of the {}",
        "a cropped photo of a {}",
        "an indoor photo of a {}",
        "a scene containing a {}"
    ]

    texts = [t.format(query) for t in templates]
    tokens = clip.tokenize(texts).to(device)

    with torch.no_grad():
        text_features = clip_model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        text_feature = text_features.mean(dim=0)
        text_feature = text_feature / text_feature.norm()

    return text_feature.detach().cpu().float().numpy(), texts


def compute_similarity_map(feature_grid, weight_grid, text_feature, min_weight):
    """
    计算每个 2D cell 和文本 query 的相似度。

    输入：
      feature_grid: H x W x 512
      weight_grid: H x W
      text_feature: 512

    输出：
      sim: H x W
      valid_mask: H x W
    """
    h, w, d = feature_grid.shape
    feat_flat = feature_grid.reshape(-1, d)
    weight_flat = weight_grid.reshape(-1)

    valid = weight_flat >= min_weight
    valid_ids = np.where(valid)[0]

    sim_flat = np.zeros((h * w,), dtype=np.float32)
    text_feature = text_feature.astype(np.float32)

    chunk_size = 20000
    for i in range(0, len(valid_ids), chunk_size):
        ids = valid_ids[i:i + chunk_size]
        sim_flat[ids] = feat_flat[ids, :] @ text_feature

    return sim_flat.reshape(h, w), valid.reshape(h, w)


def normalize_for_display(sim, valid_mask):
    """
    把相似度归一化到 0~1，只用于画图。
    """
    out = np.zeros_like(sim, dtype=np.float32)
    vals = sim[valid_mask]

    if vals.size == 0:
        return out

    lo = np.percentile(vals, 5)
    hi = np.percentile(vals, 99.5)

    if hi <= lo + 1e-6:
        return out

    out[valid_mask] = np.clip((sim[valid_mask] - lo) / (hi - lo), 0.0, 1.0)
    return out


def select_object_component(sim, valid_mask, occupied_mask, top_percent, min_area_cells):
    """
    从 query heatmap 中选出目标物体区域。

    这里针对 soccer ball 做了一个简单增强：
      足球通常会在 occupancy map 里表现为一个小障碍，
      所以如果某个高相似度区域靠近 occupied cell，就优先选择它。
    """
    vals = sim[valid_mask]
    if vals.size == 0:
        raise RuntimeError("No valid feature cells. Check vlmap weights.")

    threshold = np.percentile(vals, max(0.0, 100.0 - top_percent))
    raw_mask = valid_mask & (sim >= threshold)

    # 占据区域膨胀一点，用来判断语义区域是否靠近障碍物。
    occ_u8 = occupied_mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    occ_near = cv2.dilate(occ_u8, kernel, iterations=1).astype(bool)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw_mask.astype(np.uint8),
        connectivity=8
    )

    best_id = None
    best_rank = None

    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area_cells:
            continue

        comp = labels == i
        mean_sim = float(sim[comp].mean())
        max_sim = float(sim[comp].max())
        occ_overlap = float((comp & occ_near).sum()) / max(1.0, float(area))

        # 相似度为主，占据重叠为辅。
        rank = max_sim + 0.5 * mean_sim + 0.8 * occ_overlap + 0.0003 * area

        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_id = i

    if best_id is None:
        r, c = np.unravel_index(np.argmax(sim), sim.shape)
        component_mask = np.zeros_like(raw_mask, dtype=bool)
        component_mask[max(0, r - 2):r + 3, max(0, c - 2):c + 3] = True
    else:
        component_mask = labels == best_id

    ys, xs = np.where(component_mask)

    info = {
        "area_cells": int(component_mask.sum()),
        "mean_similarity": float(sim[component_mask].mean()),
        "max_similarity": float(sim[component_mask].max()),
        "center_grid_rc": [float(np.mean(ys)), float(np.mean(xs))],
        "threshold": float(threshold)
    }

    return component_mask, info


# ============================================================
# A* 路径规划
# ============================================================

def nearest_passable_cell(rc, passable, max_radius=100):
    """
    如果起点/终点不在可通行区域，就找附近最近可通行 cell。
    """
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
    标准 A*。

    这里没有软约束，没有交互代价。
    只比较：
      baseline passable map
      affordance passable map
    """
    h, w = passable.shape

    if start is None or goal is None:
        return None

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


def path_length_m(path, resolution):
    if path is None or len(path) < 2:
        return None

    total = 0.0
    for a, b in zip(path[:-1], path[1:]):
        total += math.hypot(a[0] - b[0], a[1] - b[1]) * resolution

    return total


def path_crosses_mask(path, mask):
    if path is None:
        return False, 0

    count = 0
    for r, c in path:
        if mask[r, c]:
            count += 1

    return count > 0, count


# ============================================================
# 可视化
# ============================================================

def draw_path(img, path, map_h, color, thickness=2):
    if path is None or len(path) < 2:
        return

    pts = [rc_to_img_xy(rc, map_h) for rc in path]
    for p1, p2 in zip(pts[:-1], pts[1:]):
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def save_query_image(map_img, heatmap_norm, object_mask, movable_mask, out_path, title):
    """
    画出 query 检索结果：
      彩色：soccer ball heatmap
      黄色：选中的 soccer ball component
      橙色：膨胀后的 movable 区域
    """
    h, w = map_img.shape

    heat_img = np.flipud(heatmap_norm)
    heat_u8 = np.uint8(np.clip(heat_img * 255, 0, 255))
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    base = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)
    overlay = base.copy()

    mask_img = heat_u8 > 0
    overlay[mask_img] = cv2.addWeighted(base[mask_img], 0.45, heat_color[mask_img], 0.55, 0)

    movable_img = np.flipud(movable_mask)
    object_img = np.flipud(object_mask)

    overlay[movable_img] = (0, 165, 255)
    overlay[object_img] = (0, 255, 255)

    cv2.putText(
        overlay,
        title,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2,
        cv2.LINE_AA
    )

    cv2.imwrite(out_path, overlay)


def save_plan_image(map_img, movable_mask, baseline_path, affordance_path, start_rc, goal_rc, out_path):
    """
    画出 A* 对比结果。

    红色：baseline path，movable 仍是障碍
    蓝色：affordance path，movable 当作可通行
    橙色：movable 区域
    """
    h, w = map_img.shape

    base = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)
    overlay = base.copy()

    movable_img = np.flipud(movable_mask)
    overlay[movable_img] = (0, 165, 255)

    draw_path(overlay, baseline_path, h, (0, 0, 255), thickness=2)
    draw_path(overlay, affordance_path, h, (255, 0, 0), thickness=2)

    if start_rc is not None:
        sx, sy = rc_to_img_xy(start_rc, h)
        cv2.circle(overlay, (sx, sy), 7, (0, 255, 255), -1)
        cv2.putText(overlay, "START", (sx + 8, sy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

    if goal_rc is not None:
        gx, gy = rc_to_img_xy(goal_rc, h)
        cv2.circle(overlay, (gx, gy), 7, (0, 255, 0), -1)
        cv2.putText(overlay, "GOAL", (gx + 8, gy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)

    cv2.putText(
        overlay,
        "Red: baseline A*, Blue: movable-affordance A*",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 0, 255),
        2,
        cv2.LINE_AA
    )

    cv2.imwrite(out_path, overlay)


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--vlmap_dir",
        default="../exp1_open_vocab_vlmap_ws/outputs/open_vocab_2d_vlmap_full"
    )

    parser.add_argument(
        "--map_yaml",
        default="../outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml"
    )

    parser.add_argument(
        "--affordance_config",
        default="config/affordance_objects.json"
    )

    parser.add_argument(
        "--poses_yaml",
        default="/home/nsc/fetch_ws/src/fetch_semantic_nav/config/soccer_start_goal_poses.yaml"
    )

    parser.add_argument(
        "--fallback_goal_yaml",
        default="../exp1_open_vocab_vlmap_ws/outputs/open_vocab_2d_vlmap_full/queries/doorway/selected_goal_doorway.yaml"
    )

    parser.add_argument("--clip_model", default="ViT-B/32")
    parser.add_argument("--object_name", default="soccer_ball")
    parser.add_argument("--safety_margin", type=float, default=0.10)
    parser.add_argument("--out_dir", default="outputs/exp2_simple_soccer_movable_astar")

    args = parser.parse_args()

    try:
        import clip
    except Exception as e:
        raise RuntimeError(
            "Cannot import clip. Please activate conceptgraph environment.\n"
            f"Original error: {e}"
        )

    os.makedirs(args.out_dir, exist_ok=True)

    # ---------- 读取 affordance 配置 ----------
    cfg = json.load(open(args.affordance_config, "r"))
    objects = cfg["objects"]

    obj_cfg = None
    for obj in objects:
        if obj["name"] == args.object_name:
            obj_cfg = obj
            break

    if obj_cfg is None:
        raise RuntimeError(f"Object {args.object_name} not found in config.")

    if obj_cfg["affordance"] != "movable":
        raise RuntimeError("Current simple Experiment 2 only supports affordance='movable'.")

    movable_query = obj_cfg["query"]

    # ---------- 读取地图 ----------
    map_img_path, resolution, origin_x, origin_y = parse_map_yaml(args.map_yaml)
    map_img = cv2.imread(map_img_path, cv2.IMREAD_GRAYSCALE)

    if map_img is None:
        raise RuntimeError(f"Failed to read map image: {map_img_path}")

    map_h, map_w = map_img.shape

    # 转为 grid 坐标方向：row=bottom
    map_grid = np.flipud(map_img)

    free_mask = map_grid >= 250
    occupied_mask = ~free_mask

    # ---------- 读取 start / goal ----------
    start_xy_yaw, goal_xy_yaw = load_start_goal_from_poses_yaml(args.poses_yaml)

    if start_xy_yaw is None:
        raise RuntimeError(f"Cannot load start from {args.poses_yaml}")

    if goal_xy_yaw is None:
        goal_xy_yaw = load_goal_from_selected_goal_yaml(args.fallback_goal_yaml)

    if goal_xy_yaw is None:
        raise RuntimeError("Cannot load goal from poses_yaml or fallback_goal_yaml.")

    start_rc_raw = xy_to_grid(start_xy_yaw[0], start_xy_yaw[1], resolution, origin_x, origin_y)
    goal_rc_raw = xy_to_grid(goal_xy_yaw[0], goal_xy_yaw[1], resolution, origin_x, origin_y)

    # ---------- 读取 VLMap feature ----------
    feature_path = os.path.join(args.vlmap_dir, "vlmap_2d_features.npy")
    weight_path = os.path.join(args.vlmap_dir, "vlmap_2d_weights.npy")

    if not os.path.exists(feature_path):
        raise RuntimeError(f"Feature map not found: {feature_path}")

    if not os.path.exists(weight_path):
        raise RuntimeError(f"Weight map not found: {weight_path}")

    print("Loading feature map:", feature_path)

    feature_grid = np.load(feature_path, mmap_mode="r")
    weight_grid = np.load(weight_path)

    if feature_grid.shape[:2] != map_img.shape:
        raise RuntimeError(
            f"Shape mismatch: feature_grid={feature_grid.shape}, map_img={map_img.shape}"
        )

    # ---------- 用 CLIP 查询 movable object ----------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Loading CLIP:", args.clip_model)
    print("Device:", device)

    clip_model, _ = clip.load(args.clip_model, device=device)
    clip_model.eval()

    text_feature, prompts = encode_text_query(clip_model, movable_query, device)

    sim, valid_mask = compute_similarity_map(
        feature_grid,
        weight_grid,
        text_feature,
        min_weight=float(obj_cfg.get("min_weight", 0.5))
    )

    heatmap_norm = normalize_for_display(sim, valid_mask)

    object_mask, object_info = select_object_component(
        sim=sim,
        valid_mask=valid_mask,
        occupied_mask=occupied_mask,
        top_percent=float(obj_cfg.get("top_percent", 1.0)),
        min_area_cells=int(obj_cfg.get("min_area_cells", 3))
    )

    movable_mask = inflate_mask(
        object_mask,
        radius_m=float(obj_cfg.get("inflate_m", 0.25)),
        resolution=resolution
    )

    # ---------- 构建 baseline 和 affordance passable map ----------
    # baseline：足球仍是普通障碍
    baseline_passable_raw = free_mask.copy()

    # affordance：movable 区域允许通行
    affordance_passable_raw = free_mask | movable_mask

    # 简单 safety margin，只针对静态障碍做距离约束。
    # 注意：这不是软约束，只是让路径别贴障碍太近。
    if args.safety_margin > 0:
        static_obstacle = occupied_mask & (~movable_mask)
        static_free = (~static_obstacle).astype(np.uint8)
        dist_to_static_obstacle = cv2.distanceTransform(static_free, cv2.DIST_L2, 5) * resolution
        safe = dist_to_static_obstacle >= float(args.safety_margin)

        baseline_passable = baseline_passable_raw & safe
        affordance_passable = affordance_passable_raw & safe
    else:
        baseline_passable = baseline_passable_raw
        affordance_passable = affordance_passable_raw

    baseline_start = nearest_passable_cell(start_rc_raw, baseline_passable)
    baseline_goal = nearest_passable_cell(goal_rc_raw, baseline_passable)

    affordance_start = nearest_passable_cell(start_rc_raw, affordance_passable)
    affordance_goal = nearest_passable_cell(goal_rc_raw, affordance_passable)

    baseline_path = astar(baseline_passable, baseline_start, baseline_goal)
    affordance_path = astar(affordance_passable, affordance_start, affordance_goal)

    baseline_len = path_length_m(baseline_path, resolution)
    affordance_len = path_length_m(affordance_path, resolution)

    baseline_cross, baseline_hit_count = path_crosses_mask(baseline_path, movable_mask)
    affordance_cross, affordance_hit_count = path_crosses_mask(affordance_path, movable_mask)

    # ---------- 保存输出 ----------
    qname = safe_name(movable_query)

    query_png = os.path.join(args.out_dir, f"movable_query_{qname}.png")
    plan_png = os.path.join(args.out_dir, "astar_movable_comparison.png")
    result_json = os.path.join(args.out_dir, "exp2_simple_affordance_result.json")

    np.save(os.path.join(args.out_dir, f"{qname}_object_mask.npy"), object_mask.astype(np.uint8))
    np.save(os.path.join(args.out_dir, f"{qname}_movable_mask.npy"), movable_mask.astype(np.uint8))
    np.save(os.path.join(args.out_dir, f"{qname}_similarity.npy"), sim)
    np.save(os.path.join(args.out_dir, f"{qname}_heatmap.npy"), heatmap_norm)

    save_query_image(
        map_img,
        heatmap_norm,
        object_mask,
        movable_mask,
        query_png,
        title=f'Query "{movable_query}" -> affordance: movable'
    )

    save_plan_image(
        map_img,
        movable_mask,
        baseline_path,
        affordance_path,
        affordance_start,
        affordance_goal,
        plan_png
    )

    start_xy = grid_to_xy(affordance_start[0], affordance_start[1], resolution, origin_x, origin_y)
    goal_xy = grid_to_xy(affordance_goal[0], affordance_goal[1], resolution, origin_x, origin_y)

    result = {
        "experiment": "exp2_simple_movable_affordance_astar",
        "description": "Manual movable affordance is assigned to the soccer ball retrieved from the feature-based 2D VLMap. Baseline A* treats it as an obstacle; affordance A* treats it as passable.",
        "inputs": {
            "vlmap_dir": args.vlmap_dir,
            "map_yaml": args.map_yaml,
            "affordance_config": args.affordance_config,
            "poses_yaml": args.poses_yaml,
            "fallback_goal_yaml": args.fallback_goal_yaml,
            "object_name": args.object_name,
            "movable_query": movable_query,
            "clip_model": args.clip_model,
            "prompts": prompts
        },
        "map": {
            "resolution": resolution,
            "origin": [origin_x, origin_y, 0.0],
            "shape_hw": [int(map_h), int(map_w)]
        },
        "manual_affordance": {
            "object_name": obj_cfg["name"],
            "query": obj_cfg["query"],
            "affordance": obj_cfg["affordance"],
            "source": obj_cfg.get("source", ""),
            "inflate_m": obj_cfg.get("inflate_m", None),
            "note": obj_cfg.get("note", "")
        },
        "retrieved_object": {
            "component_info": object_info,
            "object_cells": int(object_mask.sum()),
            "movable_cells_after_inflation": int(movable_mask.sum())
        },
        "planning": {
            "start_xy": [float(start_xy[0]), float(start_xy[1])],
            "goal_xy": [float(goal_xy[0]), float(goal_xy[1])],
            "baseline_success": baseline_path is not None,
            "baseline_length_m": None if baseline_len is None else float(baseline_len),
            "baseline_crosses_movable": bool(baseline_cross),
            "baseline_movable_hit_count": int(baseline_hit_count),
            "affordance_success": affordance_path is not None,
            "affordance_length_m": None if affordance_len is None else float(affordance_len),
            "affordance_crosses_movable": bool(affordance_cross),
            "affordance_movable_hit_count": int(affordance_hit_count),
            "safety_margin_m": float(args.safety_margin)
        },
        "outputs": {
            "query_png": query_png,
            "plan_png": plan_png,
            "result_json": result_json
        }
    }

    with open(result_json, "w") as f:
        json.dump(result, f, indent=2)

    print("")
    print("Done.")
    print("Movable object:", obj_cfg["name"])
    print("Query:", movable_query)
    print("Affordance:", obj_cfg["affordance"])
    print("Object cells:", int(object_mask.sum()))
    print("Movable cells:", int(movable_mask.sum()))
    print("")
    print("Baseline success:", baseline_path is not None)
    print("Baseline length:", baseline_len)
    print("Baseline crosses movable:", baseline_cross, "hit_count:", baseline_hit_count)
    print("")
    print("Affordance success:", affordance_path is not None)
    print("Affordance length:", affordance_len)
    print("Affordance crosses movable:", affordance_cross, "hit_count:", affordance_hit_count)
    print("")
    print("Saved query image:", query_png)
    print("Saved plan image:", plan_png)
    print("Saved result json:", result_json)


if __name__ == "__main__":
    main()
