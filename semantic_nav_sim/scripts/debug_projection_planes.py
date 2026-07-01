import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_bbox_2d(obj, plane):
    mn = np.array(obj["bbox_3d"]["min"], dtype=float)
    mx = np.array(obj["bbox_3d"]["max"], dtype=float)

    if plane == "xy":
        a, b = 0, 1
    elif plane == "xz":
        a, b = 0, 2
    elif plane == "yz":
        a, b = 1, 2
    else:
        raise ValueError(plane)

    return mn[a], mn[b], mx[a], mx[b]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects", default="data/room1_objects_3d.json")
    parser.add_argument("--out_dir", default="outputs/room1_projection_debug")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    data = load_json(args.objects)
    objects = data["objects"]

    planes = ["xy", "xz", "yz"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    nav_labels = {
        "bed", "closet", "drawer", "dresser", "screen door",
        "mat", "chair", "box", "table", "sofa"
    }

    for ax, plane in zip(axes, planes):
        all_x = []
        all_y = []

        for obj in objects:
            label = obj["label"]

            if label not in nav_labels:
                continue

            x1, y1, x2, y2 = get_bbox_2d(obj, plane)
            all_x.extend([x1, x2])
            all_y.extend([y1, y2])

            if label == "mat":
                face = "white"
                edge = "green"
            elif label in ["chair", "box"]:
                face = "gray"
                edge = "orange"
            else:
                face = "black"
                edge = "red"

            rect = Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                facecolor=face,
                edgecolor=edge,
                alpha=0.45,
                linewidth=1.5
            )
            ax.add_patch(rect)

            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            ax.text(cx, cy, f'{obj["id"]}:{label}', fontsize=7,
                    ha="center", va="center",
                    bbox=dict(facecolor="white", alpha=0.7, linewidth=0))

        if all_x and all_y:
            ax.set_xlim(min(all_x) - 0.5, max(all_x) + 0.5)
            ax.set_ylim(min(all_y) - 0.5, max(all_y) + 0.5)

        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"Projection plane: {plane}")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(args.out_dir, "projection_planes_compare.png")
    plt.savefig(out, dpi=200)
    plt.close()

    print("Saved:", out)


if __name__ == "__main__":
    main()
