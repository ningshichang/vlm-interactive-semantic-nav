#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
regenerate_exp1_query_figures_for_ppt.py

作用：
  从实验一原始数据重新生成 PPT 用高清图。
  不读取旧 overview 图片，不对旧图做放大或裁剪。

重新生成：
  1. clean result overview
  2. heatmap overview

输入：
  vlmap_2d_features.npy
  vlmap_2d_weights.npy
  metadata.json
  ROS occupancy map yaml / pgm
  selected_goal yaml

输出：
  exp1_ppt_materials_regenerated/figures/
"""

import os
import cv2
import json
import yaml
import math
import heapq
import argparse
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

import torch
import clip


QUERIES = ["doorway", "table", "chair", "soccer ball"]


def slugify(q):
    return q.lower().replace(" ", "_")


def find_font():
    """
    优先选择支持中文的字体。
    如果没有中文字体，再退回英文字体。
    """
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/arphic/ukai.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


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


def grid_to_xy(r, c, resolution, origin_x, origin_y):
    x = origin_x + (float(c) + 0.5) * resolution
    y = origin_y + (float(r) + 0.5) * resolution
    return x, y


def rc_to_img_xy(rc, map_h, scale=1):
    r, c = rc
    return int(c * scale), int((map_h - 1 - r) * scale)


def load_start_xy(poses_yaml, default_start):
    if poses_yaml and os.path.exists(poses_yaml):
        data = yaml.safe_load(open(poses_yaml, "r"))
        if data and "poses" in data and "start" in data["poses"]:
            p = data["poses"]["start"]
            return float(p["x"]), float(p["y"])
    return default_start


def find_selected_goal_yaml(vlmap_dir, query):
    slug = slugify(query)
    qdir = Path(vlmap_dir) / "queries" / slug

    if not qdir.exists():
        return None

    candidates = list(qdir.glob("selected_goal*.yaml")) + list(qdir.glob("*goal*.yaml"))
    candidates = sorted(candidates, key=lambda p: len(p.name))

    if len(candidates) == 0:
        return None

    return candidates[0]


def load_goal_xy(vlmap_dir, query):
    goal_yaml = find_selected_goal_yaml(vlmap_dir, query)

    if goal_yaml is None:
        return None

    data = yaml.safe_load(open(goal_yaml, "r"))

    if data is None:
        return None

    if "goal" in data:
        g = data["goal"]
        return float(g["x"]), float(g["y"])

    if "x" in data and "y" in data:
        return float(data["x"]), float(data["y"])

    return None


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

    if not (0 <= start[0] < h and 0 <= start[1] < w):
        return None
    if not (0 <= goal[0] < h and 0 <= goal[1] < w):
        return None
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
            nr, nc = r + dr, c + dc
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


def encode_text_feature(model, device, query):
    prompts = [
        query,
        f"a photo of a {query}",
        f"a photo of the {query}",
        f"a cropped photo of a {query}",
        f"an indoor photo of a {query}",
        f"a scene containing a {query}",
    ]

    tokens = clip.tokenize(prompts).to(device)

    with torch.no_grad():
        text_features = model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        text_feature = text_features.mean(dim=0, keepdim=True)
        text_feature = text_feature / text_feature.norm(dim=-1, keepdim=True)

    return text_feature.squeeze(0).detach().cpu().numpy().astype(np.float32)


def compute_similarity_map(features, weights, text_feature, min_weight):
    valid = weights >= min_weight

    feat = features.astype(np.float32)
    tf = text_feature.astype(np.float32)

    sim = np.full(weights.shape, -1.0, dtype=np.float32)

    # features 已经基本归一化；这里再保险归一化一次
    norms = np.linalg.norm(feat, axis=-1)
    valid = valid & (norms > 1e-6)

    sim[valid] = np.sum(feat[valid] * tf[None, :], axis=-1) / np.maximum(norms[valid], 1e-6)

    return sim, valid


def normalize_heatmap(sim, valid):
    heat = np.zeros_like(sim, dtype=np.float32)

    vals = sim[valid]
    if vals.size == 0:
        return heat

    lo = np.percentile(vals, 2)
    hi = np.percentile(vals, 98)

    if hi <= lo:
        hi = lo + 1e-6

    heat[valid] = np.clip((sim[valid] - lo) / (hi - lo), 0.0, 1.0)

    return heat


def select_target_mask(sim, valid, top_percent, min_area_cells):
    vals = sim[valid]

    if vals.size == 0:
        return np.zeros_like(sim, dtype=bool), None

    threshold = np.percentile(vals, 100.0 - top_percent)
    candidate = (sim >= threshold) & valid

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        candidate.astype(np.uint8),
        connectivity=8
    )

    best_label = None
    best_score = -1e9

    for lab in range(1, num_labels):
        area = stats[lab, cv2.CC_STAT_AREA]
        if area < min_area_cells:
            continue

        mask = labels == lab
        mean_sim = float(sim[mask].mean())
        score = mean_sim + 0.001 * float(area)

        if score > best_score:
            best_score = score
            best_label = lab

    if best_label is None:
        return candidate, {
            "threshold": float(threshold),
            "component_area": int(candidate.sum()),
            "selection": "all_top_percent_candidates"
        }

    mask = labels == best_label

    info = {
        "threshold": float(threshold),
        "component_area": int(mask.sum()),
        "mean_similarity": float(sim[mask].mean()),
        "max_similarity": float(sim[mask].max()),
        "selection": "best_connected_component"
    }

    return mask, info


def make_base_canvas(map_img, scale):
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

    cv2.circle(canvas, ps, max(5, int(5 * scale)), (0, 255, 255), -1)
    cv2.putText(
        canvas, "START",
        (ps[0] + int(7 * scale), ps[1] - int(5 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42 * scale,
        (0, 200, 200),
        max(1, int(1.2 * scale)),
        cv2.LINE_AA
    )

    cv2.circle(canvas, pg, max(5, int(5 * scale)), (0, 255, 0), -1)
    cv2.putText(
        canvas, "GOAL",
        (pg[0] + int(7 * scale), pg[1] - int(5 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42 * scale,
        (0, 180, 0),
        max(1, int(1.2 * scale)),
        cv2.LINE_AA
    )


def add_panel_title_pil(img_bgr, title, title_h, font):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)

    w, h = pil.size
    panel = Image.new("RGB", (w, h + title_h), "white")
    draw = ImageDraw.Draw(panel)

    draw.text(
        (16, 8),
        f'目标查询："{title}"',
        font=font,
        fill=(160, 0, 0)
    )

    panel.paste(pil, (0, title_h))
    return panel


def heatmap_to_color(heat_grid, map_img, target_mask, scale):
    """
    PPT heatmap visualization without purple background.

    目的：
      保留 JET 热力图风格，但不让低响应背景变成紫色。

    显示规则：
      1. 黑色障碍物保持黑色。
      2. 低响应 free space 保持白色或原始地图背景。
      3. 只有 heat 值高于 display_min 的区域才显示 JET 热力图颜色。
      4. 目标区域用黄色突出显示。
    """
    display_min = 0.12  # 低于该值的区域不显示热力图，避免大面积紫色背景

    heat_img = np.flipud(heat_grid)

    heat_big = cv2.resize(
        heat_img,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    heat_big = np.clip(heat_big, 0.0, 1.0)

    # 重新拉伸颜色范围：
    # display_min 以下不显示；
    # display_min 到 1.0 映射到 JET 的完整颜色范围。
    heat_vis = np.clip(
        (heat_big - display_min) / max(1e-6, 1.0 - display_min),
        0.0,
        1.0
    )

    heat_u8 = np.clip(heat_vis * 255, 0, 255).astype(np.uint8)

    # 保留你想要的 JET 色彩：蓝/绿/黄/红
    color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    map_big = cv2.resize(
        map_img,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_NEAREST
    )

    base = cv2.cvtColor(map_big, cv2.COLOR_GRAY2BGR)
    out = base.copy()

    # 只在 free space 且 heat 高于阈值的区域绘制热力图
    free = map_big > 200
    heat_mask = free & (heat_big >= display_min)

    # 热力图透明度随响应强度变化，高响应更明显
    alpha = np.clip(0.35 + 0.55 * heat_vis, 0.0, 0.90)

    for ch in range(3):
        out[:, :, ch][heat_mask] = (
            base[:, :, ch][heat_mask] * (1.0 - alpha[heat_mask])
            + color[:, :, ch][heat_mask] * alpha[heat_mask]
        ).astype(np.uint8)

    # 最终选中的目标语义区域用黄色突出
    overlay_mask(out, target_mask, (0, 255, 255), 0.85, scale)

    return out


def save_overview(panels, out_path, gap=80):
    w, h = panels[0].size
    canvas = Image.new("RGB", (w * 2 + gap, h * 2 + gap), "white")

    positions = [
        (0, 0),
        (w + gap, 0),
        (0, h + gap),
        (w + gap, h + gap),
    ]

    for panel, pos in zip(panels, positions):
        canvas.paste(panel, pos)

    canvas.save(out_path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--vlmap_dir", default="outputs/open_vocab_2d_vlmap_full")
    parser.add_argument("--map_yaml", default="../outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml")
    parser.add_argument("--poses_yaml", default="/home/nsc/fetch_ws/src/fetch_semantic_nav/config/soccer_start_goal_poses.yaml")
    parser.add_argument("--out_dir", default="exp1_ppt_materials_regenerated")

    parser.add_argument("--clip_model", default="ViT-B/32")
    parser.add_argument("--min_weight", type=float, default=1.0)
    parser.add_argument("--top_percent", type=float, default=1.5)
    parser.add_argument("--min_area_cells", type=int, default=5)

    parser.add_argument("--scale", type=int, default=5)
    parser.add_argument("--title_height", type=int, default=70)
    parser.add_argument("--title_size", type=int, default=38)

    parser.add_argument("--default_start_x", type=float, default=-3.3700166541212173)
    parser.add_argument("--default_start_y", type=float, default=-2.375390530780577)

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    vlmap_dir = Path(args.vlmap_dir)

    features = np.load(vlmap_dir / "vlmap_2d_features.npy")
    weights = np.load(vlmap_dir / "vlmap_2d_weights.npy")

    map_img_path, resolution, origin_x, origin_y = load_map_yaml(args.map_yaml)
    map_img = cv2.imread(map_img_path, cv2.IMREAD_GRAYSCALE)

    if map_img is None:
        raise RuntimeError("Failed to read map image: " + map_img_path)

    map_h, map_w = map_img.shape
    map_grid = np.flipud(map_img)
    free_mask = map_grid >= 250

    start_xy = load_start_xy(
        args.poses_yaml,
        (args.default_start_x, args.default_start_y)
    )
    start_rc = xy_to_grid(start_xy[0], start_xy[1], resolution, origin_x, origin_y)
    start_rc = nearest_passable_cell(start_rc, free_mask)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load(args.clip_model, device=device)
    model.eval()

    font_path = find_font()
    if font_path:
        font = ImageFont.truetype(font_path, args.title_size)
    else:
        font = ImageFont.load_default()

    clean_panels = []
    heatmap_panels = []

    summary = {
        "method": "regenerated_from_vlmap_features_not_from_old_overview_images",
        "queries": {}
    }

    for query in QUERIES:
        slug = slugify(query)

        print("Processing query:", query)

        text_feature = encode_text_feature(model, device, query)
        sim, valid = compute_similarity_map(features, weights, text_feature, args.min_weight)
        heat = normalize_heatmap(sim, valid)
        target_mask, target_info = select_target_mask(
            sim,
            valid,
            args.top_percent,
            args.min_area_cells
        )

        goal_xy = load_goal_xy(vlmap_dir, query)

        if goal_xy is None:
            ys, xs = np.where(target_mask)
            if len(xs) > 0:
                center_r = int(np.mean(ys))
                center_c = int(np.mean(xs))
                goal_rc_raw = nearest_passable_cell((center_r, center_c), free_mask)
            else:
                goal_rc_raw = None
        else:
            goal_rc_raw = xy_to_grid(goal_xy[0], goal_xy[1], resolution, origin_x, origin_y)
            goal_rc_raw = nearest_passable_cell(goal_rc_raw, free_mask)

        path = astar(free_mask, start_rc, goal_rc_raw)

        # clean canvas
        clean = make_base_canvas(map_img, args.scale)
        overlay_mask(clean, target_mask, (0, 255, 255), 0.80, args.scale)
        draw_path(clean, path, map_h, (255, 0, 0), max(2, int(2 * args.scale)), args.scale)
        if start_rc is not None and goal_rc_raw is not None:
            draw_start_goal(clean, start_rc, goal_rc_raw, map_h, args.scale)

        clean_panel = add_panel_title_pil(clean, query, args.title_height, font)
        clean_panel.save(fig_dir / f"clean_{slug}_regenerated.png")
        clean_panels.append(clean_panel)

        # heatmap canvas
        heat_canvas = heatmap_to_color(heat, map_img, target_mask, args.scale)
        draw_path(heat_canvas, path, map_h, (255, 0, 0), max(2, int(2 * args.scale)), args.scale)
        if start_rc is not None and goal_rc_raw is not None:
            draw_start_goal(heat_canvas, start_rc, goal_rc_raw, map_h, args.scale)

        heat_panel = add_panel_title_pil(heat_canvas, query, args.title_height, font)
        heat_panel.save(fig_dir / f"heatmap_{slug}_regenerated.png")
        heatmap_panels.append(heat_panel)

        summary["queries"][query] = {
            "goal_xy": None if goal_xy is None else [float(goal_xy[0]), float(goal_xy[1])],
            "goal_rc": None if goal_rc_raw is None else [int(goal_rc_raw[0]), int(goal_rc_raw[1])],
            "path_success": path is not None,
            "path_cells": 0 if path is None else len(path),
            "target_info": target_info,
        }

    save_overview(
        clean_panels,
        fig_dir / "fig_exp1_clean_overview_regenerated.png"
    )

    save_overview(
        heatmap_panels,
        fig_dir / "fig_exp1_heatmap_overview_regenerated.png"
    )

    with open(out_dir / "exp1_regenerated_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("")
    print("Done.")
    print("Saved:")
    print(" ", fig_dir / "fig_exp1_clean_overview_regenerated.png")
    print(" ", fig_dir / "fig_exp1_heatmap_overview_regenerated.png")
    print(" ", out_dir / "exp1_regenerated_summary.json")


if __name__ == "__main__":
    main()
