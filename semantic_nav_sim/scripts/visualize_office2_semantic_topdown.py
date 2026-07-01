import gzip
import pickle
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


MOVABLE = {"chair", "folded chair", "sofa chair", "stool", "box", "tissue box", "paper bag"}
OBSTACLE = {"desk", "table", "coffee table", "cabinet", "dresser", "sofa", "couch", "door", "closet door"}
IGNORE = {"ceiling", "wall", "poster", "pillow", "book", "power outlet", "bulletin board", "tv", "bottle", "speaker", "headphones"}


def norm_label(label):
    label = str(label).lower().strip()
    if label in {"folded chair", "sofa chair"}:
        return "chair"
    if label in {"coffee table"}:
        return "table"
    if label in {"tissue box", "paper bag"}:
        return "box"
    if label in {"couch"}:
        return "sofa"
    if label in {"closet door"}:
        return "door"
    return label


def main():
    pcd_path = Path.home() / "ConceptGraphs_data/Replica/office2/exps/s_mapping_stride10/pcd_s_mapping_stride10.pkl.gz"
    out_path = Path("semantic_nav_sim/outputs/office2_pcd_topdown/office2_semantic_topdown_xy.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(pcd_path, "rb") as f:
        data = pickle.load(f)

    objects = data["objects"]

    plt.figure(figsize=(12, 10))

    for obj in objects:
        raw_label = obj.get("class_name", "unknown")
        label = norm_label(raw_label)
        pts = obj.get("pcd_np", None)

        if pts is None:
            continue

        pts = np.asarray(pts).reshape(-1, 3)
        if len(pts) == 0:
            continue

        if len(pts) > 2500:
            idx = np.random.choice(len(pts), 2500, replace=False)
            pts = pts[idx]

        # xy top-down
        x = pts[:, 0]
        y = pts[:, 1]

        if label == "floor":
            plt.scatter(x, y, s=1, alpha=0.25, c="lightgray")
        elif label in {"chair", "stool", "box"}:
            plt.scatter(x, y, s=3, alpha=0.75, c="orange")
        elif label in {"desk", "table", "cabinet", "dresser", "sofa", "door"}:
            plt.scatter(x, y, s=3, alpha=0.75, c="red")
        else:
            # 其他视觉物体淡化显示
            plt.scatter(x, y, s=1, alpha=0.15, c="gray")

        # 给导航相关物体标文字
        if label in {"chair", "stool", "box", "desk", "table", "cabinet", "dresser", "sofa", "door", "floor"}:
            cx = float(np.mean(x))
            cy = float(np.mean(y))
            plt.text(cx, cy, label, fontsize=8)

    plt.axis("equal")
    plt.grid(True)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("office2 semantic top-down view from ConceptGraphs point clouds")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()

    print("saved:", out_path)


if __name__ == "__main__":
    main()
