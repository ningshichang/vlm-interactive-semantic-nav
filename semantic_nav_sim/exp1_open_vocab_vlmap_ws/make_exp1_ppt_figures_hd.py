#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_exp1_ppt_figures_hd.py

用途：
  为中期答辩 PPT 重新生成实验一高清展示图。

功能：
  1. 从 outputs/open_vocab_2d_vlmap_full/queries/ 中读取每个 query 的单张结果图。
  2. 裁掉原图顶部较大的红色标题。
  3. 重新添加小号、清晰的标题。
  4. 生成高清 2×2 拼图。
  5. 同时导出 clean result 和 heatmap result。

输出：
  exp1_ppt_materials/
  ├── figures/
  │   ├── fig_exp1_clean_overview_hd.png
  │   ├── fig_exp1_heatmap_overview_hd.png
  │   ├── clean_doorway.png
  │   ├── clean_table.png
  │   ├── clean_chair.png
  │   ├── clean_soccer_ball.png
  │   ├── heatmap_doorway.png
  │   ├── heatmap_table.png
  │   ├── heatmap_chair.png
  │   └── heatmap_soccer_ball.png
  └── README_exp1_ppt_notes.md
"""

import os
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


QUERIES = ["doorway", "table", "chair", "soccer ball"]


def slugify(q):
    return q.lower().replace(" ", "_")


def find_font():
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def find_query_dir(vlmap_dir, query):
    slug = slugify(query)
    candidates = [
        Path(vlmap_dir) / "queries" / slug,
        Path(vlmap_dir) / "queries" / query,
        Path(vlmap_dir) / "queries" / query.replace(" ", "-"),
    ]
    for d in candidates:
        if d.exists():
            return d
    return None


def find_image(query_dir, query, kind):
    """
    kind:
      clean
      heatmap
    """
    slug = slugify(query)

    if query_dir is None:
        return None

    if kind == "clean":
        patterns = [
            f"*{slug}*clean*goal*.png",
            f"*clean*{slug}*.png",
            "*clean*goal*.png",
            "*clean*.png",
        ]
    else:
        patterns = [
            f"*{slug}*heatmap*goal*.png",
            f"*heatmap*{slug}*.png",
            "*heatmap*goal*.png",
            "*heatmap*.png",
        ]

    found = []
    for pat in patterns:
        found.extend(list(query_dir.glob(pat)))

    # 去重
    found = list(dict.fromkeys(found))

    if len(found) == 0:
        return None

    # 优先选择文件名更短且包含关键词的
    found = sorted(found, key=lambda p: (len(p.name), p.name))
    return found[0]


def crop_old_title(img, crop_top):
    if crop_top <= 0:
        return img
    w, h = img.size
    crop_top = min(crop_top, max(0, h // 4))
    return img.crop((0, crop_top, w, h))


def make_panel(img_path, title, panel_w, title_h, crop_top, font, title_size):
    img = Image.open(img_path).convert("RGB")
    img = crop_old_title(img, crop_top)

    w, h = img.size
    scale = panel_w / float(w)
    new_h = int(h * scale)

    img = img.resize((panel_w, new_h), Image.Resampling.LANCZOS)

    panel = Image.new("RGB", (panel_w, title_h + new_h), "white")
    draw = ImageDraw.Draw(panel)

    title_text = f'Text query: "{title}"'
    draw.text((12, 8), title_text, font=font, fill=(180, 0, 0))

    panel.paste(img, (0, title_h))

    return panel


def save_overview(panels, out_path, gap=60):
    assert len(panels) == 4

    panel_w, panel_h = panels[0].size
    canvas_w = panel_w * 2 + gap
    canvas_h = panel_h * 2 + gap

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")

    positions = [
        (0, 0),
        (panel_w + gap, 0),
        (0, panel_h + gap),
        (panel_w + gap, panel_h + gap),
    ]

    for p, pos in zip(panels, positions):
        canvas.paste(p, pos)

    canvas.save(out_path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--vlmap_dir",
        default="outputs/open_vocab_2d_vlmap_full"
    )

    parser.add_argument(
        "--out_dir",
        default="exp1_ppt_materials"
    )

    parser.add_argument("--panel_width", type=int, default=1100)
    parser.add_argument("--title_height", type=int, default=58)
    parser.add_argument("--title_size", type=int, default=34)
    parser.add_argument("--crop_top", type=int, default=38)

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    font_path = find_font()
    if font_path is not None:
        font = ImageFont.truetype(font_path, args.title_size)
    else:
        font = ImageFont.load_default()

    all_paths = {
        "clean": {},
        "heatmap": {},
    }

    for q in QUERIES:
        qdir = find_query_dir(args.vlmap_dir, q)

        clean_img = find_image(qdir, q, "clean")
        heatmap_img = find_image(qdir, q, "heatmap")

        all_paths["clean"][q] = clean_img
        all_paths["heatmap"][q] = heatmap_img

    for kind in ["clean", "heatmap"]:
        missing = [q for q in QUERIES if all_paths[kind][q] is None]
        if missing:
            print(f"[WARN] Missing {kind} images for:", missing)

    clean_panels = []
    heatmap_panels = []

    for q in QUERIES:
        slug = slugify(q)

        clean_path = all_paths["clean"][q]
        heatmap_path = all_paths["heatmap"][q]

        if clean_path is not None:
            panel = make_panel(
                clean_path,
                q,
                args.panel_width,
                args.title_height,
                args.crop_top,
                font,
                args.title_size
            )
            panel.save(fig_dir / f"clean_{slug}.png")
            clean_panels.append(panel)

        if heatmap_path is not None:
            panel = make_panel(
                heatmap_path,
                q,
                args.panel_width,
                args.title_height,
                args.crop_top,
                font,
                args.title_size
            )
            panel.save(fig_dir / f"heatmap_{slug}.png")
            heatmap_panels.append(panel)

    if len(clean_panels) == 4:
        save_overview(
            clean_panels,
            fig_dir / "fig_exp1_clean_overview_hd.png"
        )
        print("Saved:", fig_dir / "fig_exp1_clean_overview_hd.png")

    if len(heatmap_panels) == 4:
        save_overview(
            heatmap_panels,
            fig_dir / "fig_exp1_heatmap_overview_hd.png"
        )
        print("Saved:", fig_dir / "fig_exp1_heatmap_overview_hd.png")

    # README 记录图片来源
    readme = out_dir / "README_exp1_ppt_notes.md"
    with open(readme, "w") as f:
        f.write("# Experiment 1 PPT Materials\n\n")
        f.write("## Generated figures\n\n")
        f.write("- `figures/fig_exp1_clean_overview_hd.png`\n")
        f.write("- `figures/fig_exp1_heatmap_overview_hd.png`\n\n")

        f.write("## Source images\n\n")
        for kind in ["clean", "heatmap"]:
            f.write(f"### {kind}\n\n")
            for q in QUERIES:
                f.write(f"- {q}: `{all_paths[kind][q]}`\n")
            f.write("\n")

        f.write("## Notes\n\n")
        f.write("The original large red titles are cropped and replaced with smaller high-resolution labels for PPT presentation.\n")

    print("Saved:", readme)


if __name__ == "__main__":
    main()
