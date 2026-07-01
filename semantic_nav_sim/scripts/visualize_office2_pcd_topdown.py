import gzip
import pickle
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def load_objects(p):
    with gzip.open(p, "rb") as f:
        data = pickle.load(f)
    return data["objects"]


def plot_plane(objects, plane, out_path):
    axis_map = {
        "xy": (0, 1),
        "xz": (0, 2),
        "yz": (1, 2),
    }

    a0, a1 = axis_map[plane]

    plt.figure(figsize=(10, 10))

    label_count = {}

    for obj in objects:
        label = str(obj.get("class_name", "unknown"))
        pts = obj.get("pcd_np", None)

        if pts is None:
            continue

        pts = np.asarray(pts)
        if pts.size == 0:
            continue

        pts = pts.reshape(-1, 3)

        # 每个 object 点太多，抽样显示
        if len(pts) > 1500:
            idx = np.random.choice(len(pts), 1500, replace=False)
            pts = pts[idx]

        label_count[label] = label_count.get(label, 0) + 1

        plt.scatter(
            pts[:, a0],
            pts[:, a1],
            s=1,
            alpha=0.45,
            label=label if label_count[label] == 1 else None,
        )

    plt.axis("equal")
    plt.grid(True)
    plt.title(f"office2 object point cloud top-down projection: {plane}")
    plt.xlabel(plane[0])
    plt.ylabel(plane[1])

    # label 太多，只显示一次
    plt.legend(markerscale=6, fontsize=7, loc="best", ncol=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

    print("saved:", out_path)


def main():
    pcd_path = Path.home() / "ConceptGraphs_data/Replica/office2/exps/s_mapping_stride10/pcd_s_mapping_stride10.pkl.gz"
    out_dir = Path("semantic_nav_sim/outputs/office2_pcd_topdown")
    objects = load_objects(pcd_path)

    for plane in ["xy", "xz", "yz"]:
        plot_plane(objects, plane, out_dir / f"office2_pcd_topdown_{plane}.png")


if __name__ == "__main__":
    main()
