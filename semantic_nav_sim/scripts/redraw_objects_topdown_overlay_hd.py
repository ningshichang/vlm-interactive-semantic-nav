#!/usr/bin/env python3
import os
import re
import json
import argparse

import cv2
import numpy as np


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def parse_simple_map_yaml(yaml_path):
    with open(yaml_path, "r") as f:
        text = f.read()

    image_match = re.search(r"image:\s*(.+)", text)
    resolution_match = re.search(r"resolution:\s*([0-9eE\.\+\-]+)", text)
    origin_match = re.search(r"origin:\s*\[([^\]]+)\]", text)

    if image_match is None or resolution_match is None or origin_match is None:
        raise RuntimeError(f"Failed to parse map yaml: {yaml_path}")

    image_name = image_match.group(1).strip()
    resolution = float(resolution_match.group(1))
    origin_values = [float(v.strip()) for v in origin_match.group(1).split(",")]

    yaml_dir = os.path.dirname(os.path.abspath(yaml_path))
    if os.path.isabs(image_name):
        image_path = image_name
    else:
        image_path = os.path.join(yaml_dir, image_name)

    return {
        "image_path": image_path,
        "resolution": resolution,
        "origin_x": origin_values[0],
        "origin_y": origin_values[1],
        "origin_yaw": origin_values[2],
    }


def world_to_image_xy(x, y, origin_x, origin_y, resolution, image_height):
    col = int(np.floor((x - origin_x) / resolution))
    row_grid = int(np.floor((y - origin_y) / resolution))
    row_img = image_height - 1 - row_grid
    return col, row_img


def label_color(label):
    rng = np.random.default_rng(abs(hash(label)) % (2**32))
    color = rng.integers(80, 255, size=3, dtype=np.uint8)
    return int(color[0]), int(color[1]), int(color[2])


def draw_text_with_background(img, text, org, font_scale, color, thickness):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    x, y = org
    x = max(0, min(img.shape[1] - tw - 2, x))
    y = max(th + 4, min(img.shape[0] - 2, y))

    cv2.rectangle(
        img,
        (x - 2, y - th - baseline - 2),
        (x + tw + 2, y + baseline + 2),
        (255, 255, 255),
        thickness=-1
    )

    cv2.putText(
        img,
        text,
        (x, y),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--objects", required=True)
    parser.add_argument("--map_yaml", required=True)
    parser.add_argument("--out", required=True)

    parser.add_argument("--scale", type=int, default=6)
    parser.add_argument("--min_conf", type=float, default=0.0)
    parser.add_argument("--min_detections", type=int, default=1)

    parser.add_argument("--draw_labels", type=int, default=1)
    parser.add_argument("--font_scale", type=float, default=0.45)
    parser.add_argument("--box_thickness", type=int, default=2)

    args = parser.parse_args()

    objects = load_json(args.objects)
    meta = parse_simple_map_yaml(args.map_yaml)

    map_img = cv2.imread(meta["image_path"], cv2.IMREAD_GRAYSCALE)
    if map_img is None:
        raise RuntimeError(f"Failed to read map image: {meta['image_path']}")

    h, w = map_img.shape[:2]

    # 先把地图放大，再在高清图上画框和文字
    map_hd = cv2.resize(
        map_img,
        (w * args.scale, h * args.scale),
        interpolation=cv2.INTER_NEAREST
    )

    vis = cv2.cvtColor(map_hd, cv2.COLOR_GRAY2BGR)

    shown = 0

    for obj in objects:
        conf = float(obj.get("mean_confidence", 0.0))
        dets = int(obj.get("num_detections", 1))

        if conf < args.min_conf:
            continue
        if dets < args.min_detections:
            continue

        label = obj["label"]
        color = label_color(label)

        bbox_min = obj["bbox_3d"]["min"]
        bbox_max = obj["bbox_3d"]["max"]

        x1, y1 = float(bbox_min[0]), float(bbox_min[1])
        x2, y2 = float(bbox_max[0]), float(bbox_max[1])

        c1, r1 = world_to_image_xy(
            x1, y1,
            meta["origin_x"],
            meta["origin_y"],
            meta["resolution"],
            h
        )

        c2, r2 = world_to_image_xy(
            x2, y2,
            meta["origin_x"],
            meta["origin_y"],
            meta["resolution"],
            h
        )

        cmin = max(0, min(w - 1, min(c1, c2)))
        cmax = max(0, min(w - 1, max(c1, c2)))
        rmin = max(0, min(h - 1, min(r1, r2)))
        rmax = max(0, min(h - 1, max(r1, r2)))

        if cmax <= cmin or rmax <= rmin:
            continue

        # 转成高清图坐标
        cmin_hd = cmin * args.scale
        cmax_hd = cmax * args.scale
        rmin_hd = rmin * args.scale
        rmax_hd = rmax * args.scale

        cv2.rectangle(
            vis,
            (cmin_hd, rmin_hd),
            (cmax_hd, rmax_hd),
            color,
            args.box_thickness
        )

        if args.draw_labels:
            text = f"{obj['id']}:{label}"
            draw_text_with_background(
                vis,
                text,
                (cmin_hd, max(20, rmin_hd - 6)),
                args.font_scale,
                color,
                1
            )

        shown += 1

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cv2.imwrite(args.out, vis)

    print("Done.")
    print("Original map size:", w, "x", h)
    print("HD output size:", w * args.scale, "x", h * args.scale)
    print("Objects input:", len(objects))
    print("Objects shown:", shown)
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
