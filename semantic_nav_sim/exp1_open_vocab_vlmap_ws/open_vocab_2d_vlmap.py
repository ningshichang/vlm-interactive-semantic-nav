#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
open_vocab_2d_vlmap.py

实验一主代码：feature-based open-vocabulary 2D VLMap

这个脚本把实验一所需功能集中在一个文件中：

1. check
   检查 RGB-D 数据、ROS map、CLIP 环境是否可用。

2. build
   构建二维开放词汇语义地图。
   建图阶段不预定义 doorway/sofa/table 等类别。
   它只把 RGB-D 观测中的 CLIP visual feature 融合进 2D map cell。

3. query
   输入任意文本 query，例如：
     doorway
     sofa
     table
     chair
     cabinet
     soccer ball
     place to sit
   脚本会用 CLIP text encoder 编码文本，再和 2D map 中每个 cell 的 visual feature
   做余弦相似度，得到 query heatmap，最后在语义区域附近生成可导航目标点。

4. batch-query
   对多个 query 批量执行 query。

核心区别：
  旧版固定语义层地图：
      doorway_score_grid.npy
      sofa_score_grid.npy
      table_score_grid.npy

  新版开放词汇特征地图：
      vlmap_2d_features.npy

  同一张 vlmap_2d_features.npy 可以查询不同文本目标。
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
from pathlib import Path

import torch
from PIL import Image


# ============================================================
# 一、通用工具函数
# ============================================================

def natural_key(path):
    """
    让文件按数字顺序排序。
    例如 1.png, 2.png, 10.png，而不是 1.png, 10.png, 2.png。
    """
    name = os.path.basename(str(path))
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", name)]


def safe_name(text):
    """
    把 query 文本转换成安全文件名。
    例如：
      "soccer ball" -> "soccer_ball"
      "place to sit" -> "place_to_sit"
    """
    text = text.strip().lower()
    text = re.sub(r"[^a-zA-Z0-9_\-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text if text else "query"


def parse_map_yaml(yaml_path):
    """
    解析 ROS map yaml。

    输入：
      yaml_path: ROS map 的 yaml 文件路径

    输出：
      image_path: PGM 地图图像路径
      resolution: 地图分辨率，单位 m/cell
      origin_x, origin_y: 地图左下角在 map 坐标系中的位置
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


def load_intrinsics(path):
    """
    读取相机内参。

    支持两种格式：
    1. {
         "fx": ...,
         "fy": ...,
         "cx": ...,
         "cy": ...
       }

    2. {
         "camera_matrix": [[fx, 0, cx],
                           [0, fy, cy],
                           [0, 0, 1]]
       }
    """
    data = json.load(open(path, "r"))

    fx = data.get("fx", None)
    fy = data.get("fy", None)
    cx = data.get("cx", None)
    cy = data.get("cy", None)

    if fx is None and "camera_matrix" in data:
        k = data["camera_matrix"]
        fx = k[0][0]
        fy = k[1][1]
        cx = k[0][2]
        cy = k[1][2]

    if fx is None:
        raise RuntimeError(f"Cannot parse camera intrinsics from: {path}")

    return float(fx), float(fy), float(cx), float(cy)


def load_depth_m(depth_path, depth_scale):
    """
    读取 depth，并转换成米。

    支持：
      depth/*.png
      depth/*.npy

    如果 depth 最大值大于 20，认为单位不是米，默认除以 depth_scale。
    Gazebo/ROS 中常见 uint16 depth 是毫米，所以 depth_scale=1000。
    """
    depth_path = Path(depth_path)

    if depth_path.suffix.lower() == ".npy":
        depth = np.load(str(depth_path)).astype(np.float32)
    else:
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise RuntimeError(f"Failed to read depth: {depth_path}")
        depth = depth.astype(np.float32)

    if depth.max() > 20.0:
        depth = depth / float(depth_scale)

    return depth


def pixel_to_camera_points(us, vs, zs, fx, fy, cx, cy):
    """
    像素坐标 + depth 反投影到相机坐标系。

    输入：
      us, vs: 像素坐标
      zs: 深度，单位米

    输出：
      N x 3 相机坐标点
    """
    xs = (us - cx) * zs / fx
    ys = (vs - cy) * zs / fy
    pts = np.stack([xs, ys, zs], axis=1)
    return pts.astype(np.float32)


def transform_points(T, pts):
    """
    用 4x4 齐次矩阵变换点云。

    T 通常是 camera_to_world，即 T_c2w。
    """
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    pts_h = np.concatenate([pts, ones], axis=1)
    out = (T @ pts_h.T).T
    return out[:, :3]


def xy_to_grid(x, y, resolution, origin_x, origin_y):
    """
    世界坐标 x,y 转成二维栅格 row,col。

    注意：
      这里 row=0 表示地图坐标系底部。
      PGM 图像 row=0 表示图像顶部。
      因此可视化时需要 flipud。
    """
    c = int(math.floor((x - origin_x) / resolution))
    r = int(math.floor((y - origin_y) / resolution))
    return r, c


def grid_to_xy(r, c, resolution, origin_x, origin_y):
    """
    二维栅格 row,col 转回世界坐标 x,y。
    """
    x = origin_x + (float(c) + 0.5) * resolution
    y = origin_y + (float(r) + 0.5) * resolution
    return x, y


def parse_int_list(text):
    """
    把 "160,224" 解析成 [160, 224]。
    """
    return [int(x.strip()) for x in text.split(",") if x.strip()]


# ============================================================
# 二、建图相关函数
# ============================================================

def generate_crops(width, height, crop_sizes, crop_stride):
    """
    从一张 RGB 图像中生成多尺度 patch。

    为什么要这样做：
      OpenAI CLIP 是图像级编码器，不是逐像素编码器。
      如果直接把整张图送进 CLIP，只能得到整张图的一个 feature，无法定位语义区域。
      所以这里把图像切成多个 patch，每个 patch 对应一个局部区域。
      然后通过 depth 把这个 patch 的语义 feature 投影到 2D map 上。

    这是一种 VLMap-lite 实现。
    它比原版 VLMaps 的 LSeg dense feature 简单，但能表达开放词汇语义地图的核心思想。
    """
    crops = []

    for crop_size in crop_sizes:
        if crop_size > width or crop_size > height:
            continue

        xs = list(range(0, max(1, width - crop_size + 1), crop_stride))
        ys = list(range(0, max(1, height - crop_size + 1), crop_stride))

        if len(xs) == 0:
            xs = [0]
        if len(ys) == 0:
            ys = [0]

        if xs[-1] != width - crop_size:
            xs.append(width - crop_size)
        if ys[-1] != height - crop_size:
            ys.append(height - crop_size)

        for y1 in ys:
            for x1 in xs:
                x2 = x1 + crop_size
                y2 = y1 + crop_size
                crops.append((x1, y1, x2, y2, crop_size))

    return crops


def encode_clip_images(model, preprocess, device, rgb_image, crops, batch_size):
    """
    对一帧图像中的所有 patch 批量提取 CLIP image feature。

    输入：
      rgb_image: H x W x 3, RGB
      crops: patch 列表

    输出：
      N x D 的 feature 数组，每一行对应一个 patch。
    """
    pil_full = Image.fromarray(rgb_image)
    all_feats = []

    with torch.no_grad():
        for i in range(0, len(crops), batch_size):
            batch_crops = crops[i:i + batch_size]
            tensors = []

            for x1, y1, x2, y2, _ in batch_crops:
                crop = pil_full.crop((x1, y1, x2, y2))
                tensors.append(preprocess(crop))

            image_batch = torch.stack(tensors, dim=0).to(device)

            feats = model.encode_image(image_batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)

            all_feats.append(feats.detach().cpu().float().numpy())

    if len(all_feats) == 0:
        return np.zeros((0, 512), dtype=np.float32)

    return np.concatenate(all_feats, axis=0)


def update_feature_map_for_crop(
    feat_sum_flat,
    weight_flat,
    feature,
    crop,
    depth_m,
    T_c2w,
    fx,
    fy,
    cx,
    cy,
    resolution,
    origin_x,
    origin_y,
    map_h,
    map_w,
    min_depth,
    max_depth,
    sample_step
):
    """
    将一个 patch 的 CLIP feature 融合到 2D map。

    处理流程：
      1. 在 patch 内按 sample_step 采样 depth 像素。
      2. 像素 + depth 反投影到相机坐标。
      3. 用 T_c2w 变换到全局 map 坐标。
      4. 全局 x,y 投影到 2D grid。
      5. 把该 patch 的 CLIP feature 加权累加到这些 grid cell。

    融合策略：
      对每个 cell 保存：
        feature_sum[cell] += weight * patch_feature
        weight[cell] += weight

      最后：
        feature[cell] = normalize(feature_sum[cell] / weight[cell])
    """
    x1, y1, x2, y2, crop_size = crop

    h, w = depth_m.shape

    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(w, int(x2))
    y2 = min(h, int(y2))

    if x2 <= x1 or y2 <= y1:
        return 0

    us_range = np.arange(x1, x2, sample_step, dtype=np.float32)
    vs_range = np.arange(y1, y2, sample_step, dtype=np.float32)

    if len(us_range) == 0 or len(vs_range) == 0:
        return 0

    uu, vv = np.meshgrid(us_range, vs_range)

    uu_flat = uu.reshape(-1)
    vv_flat = vv.reshape(-1)

    uu_i = np.clip(uu_flat.astype(np.int32), 0, w - 1)
    vv_i = np.clip(vv_flat.astype(np.int32), 0, h - 1)

    zs = depth_m[vv_i, uu_i].astype(np.float32)

    valid = np.isfinite(zs) & (zs >= min_depth) & (zs <= max_depth)

    if valid.sum() < 5:
        return 0

    uu_valid = uu_flat[valid]
    vv_valid = vv_flat[valid]
    zs_valid = zs[valid]

    pts_cam = pixel_to_camera_points(
        uu_valid,
        vv_valid,
        zs_valid,
        fx,
        fy,
        cx,
        cy
    )

    pts_world = transform_points(T_c2w, pts_cam)

    rs = np.floor((pts_world[:, 1] - origin_y) / resolution).astype(np.int32)
    cs = np.floor((pts_world[:, 0] - origin_x) / resolution).astype(np.int32)

    valid_grid = (rs >= 0) & (rs < map_h) & (cs >= 0) & (cs < map_w)

    if valid_grid.sum() == 0:
        return 0

    rs = rs[valid_grid]
    cs = cs[valid_grid]
    uu_valid = uu_valid[valid_grid]
    vv_valid = vv_valid[valid_grid]

    # patch 中心附近的像素更能代表该 patch 的语义，边缘权重稍小。
    center_u = 0.5 * (x1 + x2)
    center_v = 0.5 * (y1 + y2)
    sigma = max(1.0, 0.35 * crop_size)

    pixel_weights = np.exp(
        -(
            (uu_valid - center_u) ** 2 +
            (vv_valid - center_v) ** 2
        ) / (2.0 * sigma * sigma)
    ).astype(np.float32)

    flat_ids = rs.astype(np.int64) * int(map_w) + cs.astype(np.int64)

    # 同一个 patch 内，同一个 cell 可能被多个 depth 点落入。
    # 这里聚合成每个 cell 一个权重。
    unique_ids, inv = np.unique(flat_ids, return_inverse=True)
    cell_weights = np.bincount(inv, weights=pixel_weights).astype(np.float32)

    if unique_ids.size == 0:
        return 0

    if cell_weights.max() > 1e-6:
        cell_weights = cell_weights / cell_weights.max()

    feat_sum_flat[unique_ids, :] += cell_weights[:, None] * feature[None, :]
    weight_flat[unique_ids] += cell_weights

    return int(unique_ids.size)


def save_coverage_overlay(map_img, weight_grid, out_path):
    """
    可视化 feature coverage。

    彩色区域表示该 2D cell 已经融合到 CLIP visual feature。
    """
    weight_img = np.flipud(weight_grid)

    if weight_img.max() > 1e-6:
        weight_norm = weight_img / weight_img.max()
    else:
        weight_norm = weight_img.copy()

    heat_u8 = np.uint8(np.clip(weight_norm * 255, 0, 255))
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    base = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)
    mask = heat_u8 > 0

    overlay = base.copy()
    overlay[mask] = cv2.addWeighted(base[mask], 0.45, heat_color[mask], 0.55, 0)

    cv2.putText(
        overlay,
        "Open-vocabulary 2D VLMap coverage",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
        cv2.LINE_AA
    )

    cv2.imwrite(out_path, overlay)


# ============================================================
# 三、查询和目标点生成相关函数
# ============================================================

def load_start_from_poses_yaml(poses_yaml):
    """
    读取之前记录的机器人 start 位姿。

    这个位姿只用于离线 A* 可达性验证和结果图绘制。
    如果不提供 start，也不影响语义区域检索和 goal 生成。
    """
    if poses_yaml is None or poses_yaml == "" or not os.path.exists(poses_yaml):
        return None

    data = yaml.safe_load(open(poses_yaml, "r"))

    if data is None or "poses" not in data or "start" not in data["poses"]:
        return None

    p = data["poses"]["start"]
    return float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0))


def nearest_free_cell(start_rc, free_safe_mask, max_radius=80):
    """
    如果 start 不在 free_safe cell 上，则找附近最近的 free_safe cell。
    """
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
    """
    简单 A*，用于离线验证 goal 是否从 start 可达。

    注意：
      这不是 ROS move_base。
      实验一中它只用于证明生成的目标点落在可通行区域，并且在 occupancy map 上可达。
    """
    h, w = passable.shape

    if start is None:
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


def encode_text_query(clip_model, query, device, use_templates=True):
    """
    用 CLIP text encoder 编码 query。

    为什么使用 prompt templates：
      直接输入 "doorway" 有时不如 "a photo of a doorway" 稳定。
      所以这里使用多个模板，取平均 text feature。
    """
    import clip

    if use_templates:
        templates = [
            "{}",
            "a photo of a {}",
            "a photo of the {}",
            "a cropped photo of a {}",
            "an indoor photo of a {}",
            "a scene containing a {}"
        ]
        texts = [t.format(query) for t in templates]
    else:
        texts = [query]

    tokens = clip.tokenize(texts).to(device)

    with torch.no_grad():
        text_features = clip_model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        text_feature = text_features.mean(dim=0)
        text_feature = text_feature / text_feature.norm()

    return text_feature.detach().cpu().float().numpy(), texts


def compute_similarity_map(feature_grid, weight_grid, text_feature, min_weight, chunk_size=20000):
    """
    计算 query 和每个 map cell 的相似度。

    feature_grid:
      H x W x D

    text_feature:
      D

    输出：
      sim:
        H x W，每个 cell 的 cosine similarity

      valid_mask:
        H x W，表示该 cell 是否有足够观测权重
    """
    h, w, d = feature_grid.shape

    feat_flat = feature_grid.reshape(-1, d)
    weight_flat = weight_grid.reshape(-1)

    valid = weight_flat >= min_weight
    valid_ids = np.where(valid)[0]

    sim_flat = np.zeros((h * w,), dtype=np.float32)

    text_feature = text_feature.astype(np.float32)

    for i in range(0, len(valid_ids), chunk_size):
        ids = valid_ids[i:i + chunk_size]
        sim_flat[ids] = feat_flat[ids, :] @ text_feature

    sim = sim_flat.reshape(h, w)
    return sim, valid.reshape(h, w)


def normalize_for_display(sim, valid_mask):
    """
    将 similarity map 归一化到 0~1，用于可视化。

    使用分位数而不是 min/max，是为了避免极端值让图像过暗。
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


def select_query_component(sim, valid_mask, top_percent, min_area_cells):
    """
    从 query heatmap 中选择主要语义区域。

    步骤：
      1. 只在 valid cells 中考虑。
      2. 取相似度最高的 top_percent%。
      3. 做连通域分析。
      4. 选择综合分数最高的连通区域。

    输出：
      component_mask:
        选中的语义区域 mask

      component_center_rc:
        语义区域中心点 row,col

      component_info:
        面积、平均相似度、最大相似度等信息
    """
    vals = sim[valid_mask]

    if vals.size == 0:
        raise RuntimeError("No valid VLMap cells. Feature map has no coverage.")

    threshold = np.percentile(vals, max(0.0, 100.0 - top_percent))
    mask = valid_mask & (sim >= threshold)

    if mask.sum() == 0:
        r, c = np.unravel_index(np.argmax(sim), sim.shape)
        mask[max(0, r - 2):r + 3, max(0, c - 2):c + 3] = True

    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8
    )

    best_id = None
    best_rank = None

    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])

        if area < min_area_cells:
            continue

        ys, xs = np.where(labels == i)

        mean_sim = float(sim[ys, xs].mean())
        max_sim = float(sim[ys, xs].max())

        # 相似度为主，面积为辅，避免单点噪声。
        rank = max_sim + 0.5 * mean_sim + 0.0003 * area

        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_id = i

    if best_id is None:
        r, c = np.unravel_index(np.argmax(sim), sim.shape)
        component_mask = np.zeros_like(mask, dtype=bool)
        component_mask[max(0, r - 2):r + 3, max(0, c - 2):c + 3] = True
    else:
        component_mask = labels == best_id

    ys, xs = np.where(component_mask)

    center_r = float(np.mean(ys))
    center_c = float(np.mean(xs))

    component_info = {
        "area_cells": int(component_mask.sum()),
        "mean_similarity": float(sim[component_mask].mean()),
        "max_similarity": float(sim[component_mask].max()),
        "threshold": float(threshold),
        "center_grid_rc": [center_r, center_c]
    }

    return component_mask, (center_r, center_c), component_info


def select_goal_near_component(
    component_mask,
    sim,
    map_img,
    resolution,
    origin_x,
    origin_y,
    safety_margin,
    min_goal_dist,
    max_goal_dist,
    start_xy_yaw,
    max_candidate_checks
):
    """
    在语义区域附近选择目标点。

    目标点约束：
      1. 必须在 free space。
      2. 必须离障碍物至少 safety_margin。
      3. 距离语义区域在 [min_goal_dist, max_goal_dist] 内。
      4. 如果提供 start，则用 A* 验证从 start 可达。

    输出：
      goal_rc / goal_xy_yaw / target_rc / target_xy / path 等信息。
    """
    map_h, map_w = map_img.shape

    # map_img 是图像坐标 row=top。
    # feature_grid 是地图坐标 row=bottom。
    # 所以这里 flipud 后再判断 free space。
    map_grid = np.flipud(map_img)

    free_mask = map_grid >= 250

    dist_to_obstacle = cv2.distanceTransform(
        free_mask.astype(np.uint8),
        cv2.DIST_L2,
        5
    ) * resolution

    free_safe = free_mask & (dist_to_obstacle >= safety_margin)

    dist_to_target = cv2.distanceTransform(
        (~component_mask).astype(np.uint8),
        cv2.DIST_L2,
        5
    ) * resolution

    candidate_mask = (
        free_safe &
        (dist_to_target >= min_goal_dist) &
        (dist_to_target <= max_goal_dist)
    )

    candidates = np.argwhere(candidate_mask)

    if candidates.shape[0] == 0:
        raise RuntimeError(
            "No candidate goal found. Try smaller --safety_margin or larger --max_goal_dist."
        )

    start_rc = None

    if start_xy_yaw is not None:
        sx, sy, _ = start_xy_yaw
        start_rc_raw = xy_to_grid(sx, sy, resolution, origin_x, origin_y)
        start_rc = nearest_free_cell(start_rc_raw, free_safe, max_radius=80)

    ys, xs = np.where(component_mask)
    target_r = int(round(float(np.mean(ys))))
    target_c = int(round(float(np.mean(xs))))

    ranked = []

    for r, c in candidates:
        d_target = float(dist_to_target[r, c])

        if start_rc is not None:
            d_start = math.hypot(r - start_rc[0], c - start_rc[1]) * resolution
        else:
            d_start = 0.0

        # 离语义区域近一些，同时不要离起点太绕。
        rank = d_target + 0.05 * d_start
        ranked.append((rank, int(r), int(c)))

    ranked.sort(key=lambda x: x[0])

    selected_goal_rc = None
    selected_path = None

    for _, r, c in ranked[:max_candidate_checks]:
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
            "No reachable candidate goal found. Try smaller --safety_margin."
        )

    target_x, target_y = grid_to_xy(
        target_r,
        target_c,
        resolution,
        origin_x,
        origin_y
    )

    goal_x, goal_y = grid_to_xy(
        selected_goal_rc[0],
        selected_goal_rc[1],
        resolution,
        origin_x,
        origin_y
    )

    yaw = math.atan2(target_y - goal_y, target_x - goal_x)

    return {
        "goal_rc": selected_goal_rc,
        "goal_xy_yaw": [goal_x, goal_y, yaw],
        "target_rc": [target_r, target_c],
        "target_xy": [target_x, target_y],
        "start_rc": start_rc,
        "path": selected_path
    }


def build_visualization(
    map_img,
    heatmap_norm,
    component_mask,
    goal_rc,
    start_rc,
    path,
    out_path,
    title
):
    """
    生成 query 结果图。

    图中显示：
      背景：occupancy map
      彩色：query similarity heatmap
      黄色：选中的语义区域
      绿色：自动生成的 GOAL
      蓝色：A* 可达路径
      黄色 START：起点
    """
    heat_img = np.flipud(heatmap_norm)
    heat_u8 = np.uint8(np.clip(heat_img * 255, 0, 255))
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

    comp_img = np.flipud(component_mask)
    overlay[comp_img] = (0, 255, 255)

    h, _ = map_img.shape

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


def build_clean_visualization(
    map_img,
    component_mask,
    goal_rc,
    start_rc,
    path,
    out_path,
    title
):
    """
    生成 clean 结果图。

    这张图用于论文展示，不显示整张彩色 heatmap，只显示最终结果：
      1. occupancy map
      2. 黄色：最终选中的语义区域
      3. 绿色：自动生成的 GOAL
      4. 蓝色：A* 可达路径
      5. 黄色 START：起点

    为什么需要 clean 图：
      彩色 heatmap 图适合调试，但地面也会显示相似度颜色，
      容易让人误解为整片彩色区域都是目标。
      clean 图只展示最终筛选后的语义区域和目标点，更适合论文主图。
    """
    overlay = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)

    h, _ = map_img.shape

    def rc_to_img_xy(rc):
        r, c = rc
        return int(c), int(h - 1 - r)

    # 选中的语义区域，注意 component_mask 是地图坐标 row=bottom，
    # 图像显示时需要上下翻转。
    comp_img = np.flipud(component_mask)
    overlay[comp_img] = (0, 255, 255)

    # A* 路径
    if path is not None and len(path) >= 2:
        pts = [rc_to_img_xy(p) for p in path]
        for p1, p2 in zip(pts[:-1], pts[1:]):
            cv2.line(overlay, p1, p2, (255, 0, 0), 2, cv2.LINE_AA)

    # GOAL
    gx, gy = rc_to_img_xy(goal_rc)
    cv2.circle(overlay, (gx, gy), 7, (0, 255, 0), -1)
    cv2.putText(
        overlay,
        "GOAL",
        (gx + 8, gy - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )

    # START
    if start_rc is not None:
        sx, sy = rc_to_img_xy(start_rc)
        cv2.circle(overlay, (sx, sy), 7, (0, 255, 255), -1)
        cv2.putText(
            overlay,
            "START",
            (sx + 8, sy - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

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




# ============================================================
# 四、命令：check / build / query / batch-query
# ============================================================

def command_check(args):
    """
    检查实验一所需文件和 CLIP 环境。
    """
    print("Checking files...")

    dataset_dir = Path(args.dataset_dir)
    rgb_dir = dataset_dir / "rgb"
    depth_dir = dataset_dir / "depth"
    traj_path = dataset_dir / "traj.txt"
    intr_path = dataset_dir / "camera_intrinsics.json"

    print("dataset_dir:", dataset_dir)
    print("rgb_dir:", rgb_dir, "exists =", rgb_dir.exists())
    print("depth_dir:", depth_dir, "exists =", depth_dir.exists())
    print("traj.txt:", traj_path, "exists =", traj_path.exists())
    print("camera_intrinsics.json:", intr_path, "exists =", intr_path.exists())
    print("map_yaml:", args.map_yaml, "exists =", os.path.exists(args.map_yaml))

    if rgb_dir.exists():
        rgb_paths = sorted(list(rgb_dir.glob("*.png")) + list(rgb_dir.glob("*.jpg")), key=natural_key)
        print("rgb images:", len(rgb_paths))
    else:
        rgb_paths = []

    if depth_dir.exists():
        depth_paths = sorted(list(depth_dir.glob("*.png")) + list(depth_dir.glob("*.npy")), key=natural_key)
        print("depth images:", len(depth_paths))
    else:
        depth_paths = []

    if os.path.exists(args.map_yaml):
        map_img_path, resolution, origin_x, origin_y = parse_map_yaml(args.map_yaml)
        print("map image:", map_img_path, "exists =", os.path.exists(map_img_path))
        print("resolution:", resolution)
        print("origin:", origin_x, origin_y)

    print("")
    print("Checking CLIP...")

    try:
        import clip
        print("clip import: OK")
    except Exception as e:
        print("clip import: FAILED")
        print(e)
        print("")
        print("Install with:")
        print("python3 -m pip install git+https://github.com/openai/CLIP.git")
        return

    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    try:
        model, preprocess = clip.load(args.clip_model, device=device)
        model.eval()
        print("CLIP model loaded:", args.clip_model)
    except Exception as e:
        print("CLIP model load failed:")
        print(e)
        return

    print("")
    print("Check done.")


def command_build(args):
    """
    构建 feature-based open-vocabulary 2D VLMap。
    """
    try:
        import clip
    except Exception as e:
        raise RuntimeError(
            "Cannot import clip. Install it first:\n"
            "python3 -m pip install git+https://github.com/openai/CLIP.git\n"
            f"Original error: {e}"
        )

    dataset_dir = Path(args.dataset_dir)
    rgb_dir = dataset_dir / "rgb"
    depth_dir = dataset_dir / "depth"
    traj_path = dataset_dir / "traj.txt"
    intr_path = dataset_dir / "camera_intrinsics.json"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    map_img_path, resolution, origin_x, origin_y = parse_map_yaml(args.map_yaml)
    map_img = cv2.imread(map_img_path, cv2.IMREAD_GRAYSCALE)

    if map_img is None:
        raise RuntimeError(f"Failed to read map image: {map_img_path}")

    map_h, map_w = map_img.shape

    fx, fy, cx, cy = load_intrinsics(intr_path)

    rgb_paths = sorted(
        list(rgb_dir.glob("*.png")) + list(rgb_dir.glob("*.jpg")),
        key=natural_key
    )

    depth_paths = sorted(
        list(depth_dir.glob("*.png")) + list(depth_dir.glob("*.npy")),
        key=natural_key
    )

    if len(rgb_paths) == 0 or len(depth_paths) == 0:
        raise RuntimeError("No RGB or depth images found.")

    poses = np.loadtxt(traj_path).reshape(-1, 4, 4)

    n_total = min(len(rgb_paths), len(depth_paths), poses.shape[0])

    frame_indices = list(range(0, n_total, args.frame_stride))
    if args.max_frames > 0:
        frame_indices = frame_indices[:args.max_frames]

    crop_sizes = parse_int_list(args.crop_sizes)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading CLIP model:", args.clip_model)
    print("Device:", device)

    model, preprocess = clip.load(args.clip_model, device=device)
    model.eval()

    feature_dim = int(getattr(model.visual, "output_dim", 512))

    print("")
    print("Build Open-Vocabulary 2D VLMap")
    print("Dataset:", dataset_dir)
    print("Frames total:", n_total)
    print("Frames used:", len(frame_indices))
    print("Map size:", map_w, "x", map_h)
    print("Feature dim:", feature_dim)
    print("Resolution:", resolution)
    print("Origin:", origin_x, origin_y)
    print("Crop sizes:", crop_sizes)
    print("Crop stride:", args.crop_stride)
    print("Sample step:", args.sample_step)
    print("Output:", out_dir)
    print("")

    num_cells = map_h * map_w
    feat_sum_flat = np.zeros((num_cells, feature_dim), dtype=np.float32)
    weight_flat = np.zeros((num_cells,), dtype=np.float32)

    total_crops = 0
    total_updated_cells = 0

    for used_i, frame_idx in enumerate(frame_indices):
        rgb_path = rgb_paths[frame_idx]
        depth_path = depth_paths[frame_idx]
        T_c2w = poses[frame_idx].astype(np.float32)

        rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if rgb_bgr is None:
            print("Skip failed RGB:", rgb_path)
            continue

        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        depth_m = load_depth_m(depth_path, args.depth_scale)

        img_h, img_w = rgb.shape[:2]
        crops = generate_crops(
            width=img_w,
            height=img_h,
            crop_sizes=crop_sizes,
            crop_stride=args.crop_stride
        )

        if len(crops) == 0:
            continue

        crop_feats = encode_clip_images(
            model=model,
            preprocess=preprocess,
            device=device,
            rgb_image=rgb,
            crops=crops,
            batch_size=args.batch_size
        )

        for crop, feat in zip(crops, crop_feats):
            updated = update_feature_map_for_crop(
                feat_sum_flat=feat_sum_flat,
                weight_flat=weight_flat,
                feature=feat.astype(np.float32),
                crop=crop,
                depth_m=depth_m,
                T_c2w=T_c2w,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                resolution=resolution,
                origin_x=origin_x,
                origin_y=origin_y,
                map_h=map_h,
                map_w=map_w,
                min_depth=args.min_depth,
                max_depth=args.max_depth,
                sample_step=args.sample_step
            )

            total_updated_cells += updated

        total_crops += len(crops)

        if (used_i + 1) % args.print_every == 0:
            observed = int((weight_flat > 0).sum())
            print(
                f"Processed {used_i + 1}/{len(frame_indices)} frames, "
                f"observed cells={observed}, total crops={total_crops}"
            )

    observed_mask = weight_flat > 1e-6

    feat_mean_flat = np.zeros_like(feat_sum_flat, dtype=np.float32)
    feat_mean_flat[observed_mask, :] = (
        feat_sum_flat[observed_mask, :] /
        weight_flat[observed_mask, None]
    )

    norms = np.linalg.norm(feat_mean_flat, axis=1, keepdims=True)
    valid_norm = norms[:, 0] > 1e-6
    feat_mean_flat[valid_norm, :] = feat_mean_flat[valid_norm, :] / norms[valid_norm]

    feature_grid = feat_mean_flat.reshape(map_h, map_w, feature_dim)
    weight_grid = weight_flat.reshape(map_h, map_w)

    feature_path = out_dir / "vlmap_2d_features.npy"
    weight_path = out_dir / "vlmap_2d_weights.npy"
    coverage_path = out_dir / "coverage_overlay.png"
    metadata_path = out_dir / "metadata.json"

    np.save(feature_path, feature_grid)
    np.save(weight_path, weight_grid)

    save_coverage_overlay(map_img, weight_grid, str(coverage_path))

    metadata = {
        "type": "feature_based_open_vocab_2d_vlmap",
        "description": "Each 2D grid cell stores a CLIP visual-language feature fused from RGB-D observations.",
        "dataset_dir": str(dataset_dir),
        "map_yaml": args.map_yaml,
        "map_image": map_img_path,
        "resolution": resolution,
        "origin": [origin_x, origin_y, 0.0],
        "map_shape_hw": [int(map_h), int(map_w)],
        "feature_dim": int(feature_dim),
        "clip_model": args.clip_model,
        "frames_total": int(n_total),
        "frames_used": int(len(frame_indices)),
        "frame_stride": int(args.frame_stride),
        "crop_sizes": crop_sizes,
        "crop_stride": int(args.crop_stride),
        "sample_step": int(args.sample_step),
        "min_depth": float(args.min_depth),
        "max_depth": float(args.max_depth),
        "observed_cells": int(observed_mask.sum()),
        "observed_cell_ratio": float(observed_mask.sum() / float(num_cells)),
        "total_crops": int(total_crops),
        "total_updated_cells": int(total_updated_cells),
        "outputs": {
            "vlmap_2d_features": str(feature_path),
            "vlmap_2d_weights": str(weight_path),
            "coverage_overlay": str(coverage_path),
            "metadata": str(metadata_path)
        }
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print("")
    print("Done.")
    print("Saved feature map:", feature_path)
    print("Saved weight map:", weight_path)
    print("Saved coverage:", coverage_path)
    print("Saved metadata:", metadata_path)
    print("Observed cells:", observed_mask.sum(), "/", num_cells)


def command_query(args):
    """
    对同一张 2D VLMap 输入任意文本 query，检索语义区域并生成目标点。
    """
    try:
        import clip
    except Exception as e:
        raise RuntimeError(
            "Cannot import clip. Install it first:\n"
            "python3 -m pip install git+https://github.com/openai/CLIP.git\n"
            f"Original error: {e}"
        )

    qname = safe_name(args.query)

    if args.out_dir is None:
        out_dir = os.path.join(args.vlmap_dir, "queries", qname)
    else:
        out_dir = args.out_dir

    os.makedirs(out_dir, exist_ok=True)

    feature_path = os.path.join(args.vlmap_dir, "vlmap_2d_features.npy")
    weight_path = os.path.join(args.vlmap_dir, "vlmap_2d_weights.npy")

    if not os.path.exists(feature_path):
        raise RuntimeError(f"Feature map not found: {feature_path}")

    if not os.path.exists(weight_path):
        raise RuntimeError(f"Weight map not found: {weight_path}")

    map_img_path, resolution, origin_x, origin_y = parse_map_yaml(args.map_yaml)
    map_img = cv2.imread(map_img_path, cv2.IMREAD_GRAYSCALE)

    if map_img is None:
        raise RuntimeError(f"Failed to read map image: {map_img_path}")

    print("Loading VLMap features:", feature_path)
    feature_grid = np.load(feature_path, mmap_mode="r")
    weight_grid = np.load(weight_path)

    if feature_grid.shape[:2] != map_img.shape:
        raise RuntimeError(
            f"Shape mismatch: feature_grid={feature_grid.shape}, map_img={map_img.shape}"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading CLIP text encoder:", args.clip_model)
    print("Device:", device)

    clip_model, _ = clip.load(args.clip_model, device=device)
    clip_model.eval()

    text_feature, prompts = encode_text_query(
        clip_model=clip_model,
        query=args.query,
        device=device,
        use_templates=True
    )

    sim, valid_mask = compute_similarity_map(
        feature_grid=feature_grid,
        weight_grid=weight_grid,
        text_feature=text_feature,
        min_weight=args.min_weight
    )

    heatmap_norm = normalize_for_display(sim, valid_mask)

    component_mask, component_center_rc, component_info = select_query_component(
        sim=sim,
        valid_mask=valid_mask,
        top_percent=args.top_percent,
        min_area_cells=args.min_area_cells
    )

    start_xy_yaw = load_start_from_poses_yaml(args.poses_yaml)

    goal_info = select_goal_near_component(
        component_mask=component_mask,
        sim=sim,
        map_img=map_img,
        resolution=resolution,
        origin_x=origin_x,
        origin_y=origin_y,
        safety_margin=args.safety_margin,
        min_goal_dist=args.min_goal_dist,
        max_goal_dist=args.max_goal_dist,
        start_xy_yaw=start_xy_yaw,
        max_candidate_checks=args.max_candidate_checks
    )

    goal_x, goal_y, goal_yaw = goal_info["goal_xy_yaw"]

    selected_goal = {
        "goal": {
            "frame_id": "map",
            "query": args.query,
            "x": float(goal_x),
            "y": float(goal_y),
            "yaw": float(goal_yaw),
            "grid_rc": [int(goal_info["goal_rc"][0]), int(goal_info["goal_rc"][1])]
        },
        "semantic_target": {
            "query": args.query,
            "target_xy": [float(goal_info["target_xy"][0]), float(goal_info["target_xy"][1])],
            "target_grid_rc": [int(goal_info["target_rc"][0]), int(goal_info["target_rc"][1])],
            "component_area_cells": int(component_info["area_cells"]),
            "mean_similarity": float(component_info["mean_similarity"]),
            "max_similarity": float(component_info["max_similarity"]),
            "component_center_grid_rc_float": component_center_rc
        },
        "open_vocab_query": {
            "clip_model": args.clip_model,
            "prompts": prompts,
            "top_percent": float(args.top_percent),
            "min_weight": float(args.min_weight)
        },
        "navigation_constraints": {
            "safety_margin_m": float(args.safety_margin),
            "min_goal_dist_m": float(args.min_goal_dist),
            "max_goal_dist_m": float(args.max_goal_dist),
            "reachable_from_start": goal_info["path"] is not None,
            "path_length_cells": None if goal_info["path"] is None else len(goal_info["path"])
        }
    }

    heatmap_npy = os.path.join(out_dir, f"query_{qname}_heatmap.npy")
    sim_npy = os.path.join(out_dir, f"query_{qname}_raw_similarity.npy")
    goal_yaml = os.path.join(out_dir, f"selected_goal_{qname}.yaml")
    result_json = os.path.join(out_dir, f"query_{qname}_result.json")
    out_png = os.path.join(out_dir, f"query_{qname}_goal.png")
    clean_png = os.path.join(out_dir, f"query_{qname}_clean_goal.png")

    np.save(heatmap_npy, heatmap_norm)
    np.save(sim_npy, sim)

    with open(goal_yaml, "w") as f:
        yaml.safe_dump(selected_goal, f, sort_keys=False, default_flow_style=False)

    with open(result_json, "w") as f:
        json.dump(selected_goal, f, indent=2)

    build_visualization(
        map_img=map_img,
        heatmap_norm=heatmap_norm,
        component_mask=component_mask,
        goal_rc=goal_info["goal_rc"],
        start_rc=goal_info["start_rc"],
        path=goal_info["path"],
        out_path=out_png,
        title=f'Open-vocab query: "{args.query}"'
    )

    build_clean_visualization(
        map_img=map_img,
        component_mask=component_mask,
        goal_rc=goal_info["goal_rc"],
        start_rc=goal_info["start_rc"],
        path=goal_info["path"],
        out_path=clean_png,
        title=f'Clean result: "{args.query}"'
    )

    print("")
    print("Done.")
    print("Query:", args.query)
    print("Selected semantic target xy:", goal_info["target_xy"])
    print("Selected goal:")
    print("  x:", goal_x)
    print("  y:", goal_y)
    print("  yaw:", goal_yaw)
    print("Component area cells:", component_info["area_cells"])
    print("Mean similarity:", component_info["mean_similarity"])
    print("Max similarity:", component_info["max_similarity"])
    print("Saved heatmap:", heatmap_npy)
    print("Saved goal yaml:", goal_yaml)
    print("Saved result json:", result_json)
    print("Saved visualization:", out_png)
    print("Saved clean visualization:", clean_png)


def command_batch_query(args):
    """
    对多个文本 query 批量检索。
    """
    for q in args.queries:
        print("")
        print("=" * 80)
        print("Batch query:", q)
        print("=" * 80)

        sub_args = argparse.Namespace(**vars(args))
        sub_args.query = q
        sub_args.out_dir = None

        command_query(sub_args)


# ============================================================
# 五、命令行入口
# ============================================================

def build_parser():
    parser = argparse.ArgumentParser(
        description="Feature-based open-vocabulary 2D VLMap for semantic query and goal generation."
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # check
    p_check = subparsers.add_parser("check")
    p_check.add_argument("--dataset_dir", default="/home/nsc/ConceptGraphs_data/GazeboFetch/small_house_soccer_full_rgbd")
    p_check.add_argument("--map_yaml", default="../outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml")
    p_check.add_argument("--clip_model", default="ViT-B/32")
    p_check.set_defaults(func=command_check)

    # build
    p_build = subparsers.add_parser("build")
    p_build.add_argument("--dataset_dir", default="/home/nsc/ConceptGraphs_data/GazeboFetch/small_house_soccer_full_rgbd")
    p_build.add_argument("--map_yaml", default="../outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml")
    p_build.add_argument("--out_dir", default="outputs/open_vocab_2d_vlmap")
    p_build.add_argument("--clip_model", default="ViT-B/32")
    p_build.add_argument("--frame_stride", type=int, default=10)
    p_build.add_argument("--max_frames", type=int, default=-1)
    p_build.add_argument("--crop_sizes", default="160,224")
    p_build.add_argument("--crop_stride", type=int, default=112)
    p_build.add_argument("--batch_size", type=int, default=32)
    p_build.add_argument("--depth_scale", type=float, default=1000.0)
    p_build.add_argument("--min_depth", type=float, default=0.20)
    p_build.add_argument("--max_depth", type=float, default=6.00)
    p_build.add_argument("--sample_step", type=int, default=12)
    p_build.add_argument("--print_every", type=int, default=10)
    p_build.set_defaults(func=command_build)

    # query
    p_query = subparsers.add_parser("query")
    p_query.add_argument("--vlmap_dir", default="outputs/open_vocab_2d_vlmap")
    p_query.add_argument("--map_yaml", default="../outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml")
    p_query.add_argument("--query", required=True)
    p_query.add_argument("--out_dir", default=None)
    p_query.add_argument("--poses_yaml", default="/home/nsc/fetch_ws/src/fetch_semantic_nav/config/soccer_start_goal_poses.yaml")
    p_query.add_argument("--clip_model", default="ViT-B/32")
    p_query.add_argument("--min_weight", type=float, default=0.5)
    p_query.add_argument("--top_percent", type=float, default=2.0)
    p_query.add_argument("--min_area_cells", type=int, default=8)
    p_query.add_argument("--safety_margin", type=float, default=0.20)
    p_query.add_argument("--min_goal_dist", type=float, default=0.35)
    p_query.add_argument("--max_goal_dist", type=float, default=1.30)
    p_query.add_argument("--max_candidate_checks", type=int, default=600)
    p_query.set_defaults(func=command_query)

    # batch-query
    p_batch = subparsers.add_parser("batch-query")
    p_batch.add_argument("--vlmap_dir", default="outputs/open_vocab_2d_vlmap")
    p_batch.add_argument("--map_yaml", default="../outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml")
    p_batch.add_argument("--queries", nargs="+", required=True)
    p_batch.add_argument("--poses_yaml", default="/home/nsc/fetch_ws/src/fetch_semantic_nav/config/soccer_start_goal_poses.yaml")
    p_batch.add_argument("--clip_model", default="ViT-B/32")
    p_batch.add_argument("--min_weight", type=float, default=0.5)
    p_batch.add_argument("--top_percent", type=float, default=2.0)
    p_batch.add_argument("--min_area_cells", type=int, default=8)
    p_batch.add_argument("--safety_margin", type=float, default=0.20)
    p_batch.add_argument("--min_goal_dist", type=float, default=0.35)
    p_batch.add_argument("--max_goal_dist", type=float, default=1.30)
    p_batch.add_argument("--max_candidate_checks", type=int, default=600)
    p_batch.set_defaults(func=command_batch_query)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
