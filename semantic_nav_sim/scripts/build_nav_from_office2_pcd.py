import argparse
import gzip
import json
import pickle
import heapq
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def make_jsonable(x):
    """Convert numpy scalar / ndarray / tuple to JSON-serializable Python types."""
    import numpy as np

    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, tuple):
        return [make_jsonable(v) for v in x]
    if isinstance(x, list):
        return [make_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): make_jsonable(v) for k, v in x.items()}
    return x


MOVABLE_RAW = {
    "chair", "folded chair", "sofa chair",
    "stool",
    "box", "tissue box", "paper bag"
}

OBSTACLE_RAW = {
    "desk",
    "table", "coffee table",
    "cabinet",
    "dresser",
    "sofa", "couch",
    "door", "closet door",
    "storage organizer"
}

IGNORE_RAW = {
    "ceiling", "wall", "closet wall",
    "poster", "pillow", "book",
    "power outlet", "bulletin board",
    "tv", "bottle", "speaker", "headphones"
}


def norm_label(label):
    label = str(label).lower().strip()
    if label in {"folded chair", "sofa chair"}:
        return "chair"
    if label in {"tissue box", "paper bag"}:
        return "box"
    if label == "coffee table":
        return "table"
    if label == "couch":
        return "sofa"
    if label == "closet door":
        return "door"
    if label == "storage organizer":
        return "cabinet"
    return label


def load_objects(pcd_path):
    with gzip.open(pcd_path, "rb") as f:
        data = pickle.load(f)
    return data["objects"]


def points_to_cells(pts, origin, resolution, width, height):
    x = pts[:, 0]
    y = pts[:, 1]

    cols = np.floor((x - origin[0]) / resolution).astype(int)
    rows = np.floor((y - origin[1]) / resolution).astype(int)

    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    return rows[valid], cols[valid]


def mark_cells(grid, rows, cols, value, radius=1):
    h, w = grid.shape

    for r, c in zip(rows, cols):
        r0 = max(0, r - radius)
        r1 = min(h, r + radius + 1)
        c0 = max(0, c - radius)
        c1 = min(w, c + radius + 1)
        grid[r0:r1, c0:c1] = value


def add_mask(mask, rows, cols, radius=1):
    h, w = mask.shape

    for r, c in zip(rows, cols):
        r0 = max(0, r - radius)
        r1 = min(h, r + radius + 1)
        c0 = max(0, c - radius)
        c1 = min(w, c + radius + 1)
        mask[r0:r1, c0:c1] = True


def astar(costmap, start, goal):
    h, w = costmap.shape

    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    if costmap[start] >= 254:
        return None
    if costmap[goal] >= 254:
        return None

    open_set = []
    heapq.heappush(open_set, (0, start))

    came_from = {}
    g_score = {start: 0.0}

    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        for dr, dc in neighbors:
            nr = current[0] + dr
            nc = current[1] + dc

            if nr < 0 or nr >= h or nc < 0 or nc >= w:
                continue

            if costmap[nr, nc] >= 254:
                continue

            step_cost = 1.0 + float(costmap[nr, nc]) / 100.0
            tentative = g_score[current] + step_cost
            nb = (nr, nc)

            if tentative < g_score.get(nb, float("inf")):
                came_from[nb] = current
                g_score[nb] = tentative
                f = tentative + heuristic(nb, goal)
                heapq.heappush(open_set, (f, nb))

    return None


def choose_start_goal(costmap):
    free = np.argwhere(costmap == 0)

    if len(free) == 0:
        free = np.argwhere(costmap < 254)

    if len(free) == 0:
        raise RuntimeError("No valid free cells for start/goal.")

    # 先选左下附近，再选距离最远点
    sums = free[:, 0] + free[:, 1]
    start = tuple(free[np.argmin(sums)])

    dists = np.sum((free - np.asarray(start)) ** 2, axis=1)
    goal = tuple(free[np.argmax(dists)])

    return start, goal


def detect_crossed_movable(path, movable_masks):
    crossed = []

    if path is None:
        return crossed

    for item in movable_masks:
        mask = item["mask"]
        count = 0

        for r, c in path:
            if mask[r, c]:
                count += 1

        if count > 0:
            crossed.append({
                "id": item["id"],
                "label": item["label"],
                "raw_label": item["raw_label"],
                "hit_cell_count": count,
                "action": "move_object_out_of_path"
            })

    return crossed


def plot_compare(baseline, semantic, path_base, path_sem, start, goal, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    panels = [
        ("Baseline occupancy map\nmovable objects treated as obstacles", baseline, path_base),
        ("Semantic costmap\nmovable objects are high-cost traversable regions", semantic, path_sem),
    ]

    for ax, (title, grid, path) in zip(axes, panels):
        ax.imshow(grid, origin="lower", cmap="gray_r", vmin=0, vmax=254)
        ax.set_title(title)
        ax.scatter([start[1]], [start[0]], c="lime", s=80, marker="o", label="start")
        ax.scatter([goal[1]], [goal[0]], c="blue", s=100, marker="*", label="goal")

        if path is not None:
            rows = [p[0] for p in path]
            cols = [p[1] for p in path]
            ax.plot(cols, rows, c="red", linewidth=2, label="path")

        ax.legend()
        ax.set_xlabel("grid x")
        ax.set_ylabel("grid y")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pcd",
        default=str(Path.home() / "ConceptGraphs_data/Replica/office2/exps/s_mapping_stride10/pcd_s_mapping_stride10.pkl.gz")
    )
    parser.add_argument("--out_dir", default="outputs/office2_pcd_nav")
    parser.add_argument("--resolution", type=float, default=0.05)
    parser.add_argument("--margin", type=float, default=0.4)
    parser.add_argument("--object_radius", type=int, default=1)
    parser.add_argument("--free_radius", type=int, default=5)
    parser.add_argument("--movable_cost", type=int, default=180)
    args = parser.parse_args()

    pcd_path = Path(args.pcd).expanduser()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    objects = load_objects(pcd_path)

    floor_pts_all = []
    nav_pts_all = []

    processed = []

    for idx, obj in enumerate(objects):
        raw_label = obj.get("class_name", "unknown")
        label = norm_label(raw_label)

        pts = obj.get("pcd_np", None)
        if pts is None:
            continue

        pts = np.asarray(pts).reshape(-1, 3)
        if len(pts) == 0:
            continue

        if label == "floor":
            floor_pts_all.append(pts)
            nav_type = "floor"
        elif str(raw_label).lower().strip() in MOVABLE_RAW or label in {"chair", "stool", "box"}:
            nav_type = "movable"
        elif str(raw_label).lower().strip() in OBSTACLE_RAW or label in {"desk", "table", "cabinet", "dresser", "sofa", "door"}:
            nav_type = "obstacle"
        else:
            nav_type = "ignore"

        if nav_type != "ignore":
            nav_pts_all.append(pts)

        processed.append({
            "id": idx,
            "raw_label": str(raw_label),
            "label": label,
            "nav_type": nav_type,
            "pts": pts
        })

    if len(floor_pts_all) == 0:
        raise RuntimeError("No floor object found. Cannot build free-space map.")

    floor_pts = np.concatenate(floor_pts_all, axis=0)

    # 地图范围不要只用 floor，因为 ConceptGraphs 的 floor 往往检测不完整。
    # 用所有非 ignore object 的点云范围生成完整地图范围。
    extent_pts_all = []
    for item in processed:
        if item["nav_type"] != "ignore":
            extent_pts_all.append(item["pts"])

    if len(extent_pts_all) == 0:
        extent_pts = floor_pts
    else:
        extent_pts = np.concatenate(extent_pts_all, axis=0)

    min_x = float(extent_pts[:, 0].min() - args.margin)
    max_x = float(extent_pts[:, 0].max() + args.margin)
    min_y = float(extent_pts[:, 1].min() - args.margin)
    max_y = float(extent_pts[:, 1].max() + args.margin)

    origin = [min_x, min_y]
    width = int(np.ceil((max_x - min_x) / args.resolution))
    height = int(np.ceil((max_y - min_y) / args.resolution))

    # 先全设为障碍物，再把 floor 所在区域设成 free
    baseline = np.ones((height, width), dtype=np.uint8) * 254
    semantic = np.ones((height, width), dtype=np.uint8) * 254

    floor_rows, floor_cols = points_to_cells(floor_pts, origin, args.resolution, width, height)

    if len(floor_rows) == 0:
        raise RuntimeError("Floor points cannot be projected to grid.")

    # free space 不再用外接矩形。
    # 只把 floor 点云附近区域设为 free，避免房间外区域被错误当成 free。
    floor_free_mask = np.zeros((height, width), dtype=bool)
    add_mask(floor_free_mask, floor_rows, floor_cols, radius=args.free_radius)

    baseline[floor_free_mask] = 0
    semantic[floor_free_mask] = 0

    print("free cells from floor point mask:", int(floor_free_mask.sum()))

    movable_masks = []
    object_records = []

    for item in processed:
        nav_type = item["nav_type"]
        if nav_type in {"floor", "ignore"}:
            continue

        pts = item["pts"]
        rows, cols = points_to_cells(pts, origin, args.resolution, width, height)

        if nav_type == "obstacle":
            mark_cells(baseline, rows, cols, 254, radius=args.object_radius)
            mark_cells(semantic, rows, cols, 254, radius=args.object_radius)
            cost_value = 254

        elif nav_type == "movable":
            mark_cells(baseline, rows, cols, 254, radius=args.object_radius)
            mark_cells(semantic, rows, cols, args.movable_cost, radius=args.object_radius)
            cost_value = args.movable_cost

            mask = np.zeros_like(semantic, dtype=bool)
            add_mask(mask, rows, cols, radius=args.object_radius)
            movable_masks.append({
                "id": item["id"],
                "label": item["label"],
                "raw_label": item["raw_label"],
                "mask": mask
            })

        else:
            continue

        object_records.append({
            "id": item["id"],
            "label": item["label"],
            "raw_label": item["raw_label"],
            "nav_type": nav_type,
            "cost_value": cost_value,
            "num_points": int(len(pts))
        })

    start, goal = choose_start_goal(semantic)

    print("map size:", width, height)
    print("origin:", origin)
    print("resolution:", args.resolution)
    print("start:", start, "value baseline:", int(baseline[start]), "semantic:", int(semantic[start]))
    print("goal:", goal, "value baseline:", int(baseline[goal]), "semantic:", int(semantic[goal]))

    print("\nPlanning on baseline occupancy map...")
    path_base = astar(baseline, start, goal)

    print("Planning on semantic costmap...")
    path_sem = astar(semantic, start, goal)

    crossed = detect_crossed_movable(path_sem, movable_masks)

    result = {
        "source_pcd": str(pcd_path),
        "map_info": {
            "resolution": args.resolution,
            "origin": origin,
            "width": width,
            "height": height
        },
        "start_grid": list(start),
        "goal_grid": list(goal),
        "baseline": {
            "success": path_base is not None,
            "path_length": len(path_base) if path_base is not None else None
        },
        "semantic": {
            "success": path_sem is not None,
            "path_length": len(path_sem) if path_sem is not None else None,
            "movable_cells": sum(1 for p in path_sem if semantic[p] == args.movable_cost) if path_sem is not None else None
        },
        "crossed_movable_objects": crossed,
        "objects": object_records
    }

    with open(out_dir / "office2_pcd_nav_report.json", "w", encoding="utf-8") as f:
        json.dump(make_jsonable(result), f, indent=2, ensure_ascii=False)

    plot_compare(
        baseline,
        semantic,
        path_base,
        path_sem,
        start,
        goal,
        out_dir / "office2_pcd_nav_compare.png"
    )

    print("\nBaseline result:", result["baseline"])
    print("Semantic result:", result["semantic"])
    print("Crossed movable objects:", crossed)
    print("\nSaved:")
    print(out_dir / "office2_pcd_nav_compare.png")
    print(out_dir / "office2_pcd_nav_report.json")


if __name__ == "__main__":
    main()
