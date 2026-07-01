import argparse
import gzip
import json
import pickle
import heapq
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


FREE = 0
MOVABLE = 180
OBSTACLE = 254


PASSABLE_LABELS = {
    "floor", "carpet", "rug", "mat"
}

MOVABLE_LABELS = {
    "chair", "folded chair", "sofa chair",
    "stool",
    "box", "tissue box", "paper bag"
}

OBSTACLE_LABELS = {
    "desk",
    "table", "coffee table",
    "cabinet",
    "dresser",
    "sofa", "couch",
    "door", "closet door",
    "storage organizer",
    "wall", "closet wall"
}

IGNORE_LABELS = {
    "ceiling",
    "poster",
    "pillow",
    "book",
    "power outlet",
    "bulletin board",
    "tv",
    "bottle",
    "speaker",
    "headphones"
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
    if label == "closet wall":
        return "wall"

    return label


def nav_type_from_label(raw_label):
    raw = str(raw_label).lower().strip()
    label = norm_label(raw)

    if raw in PASSABLE_LABELS or label in PASSABLE_LABELS:
        return "passable", label

    if raw in MOVABLE_LABELS or label in {"chair", "stool", "box"}:
        return "movable", label

    if raw in OBSTACLE_LABELS or label in {"desk", "table", "cabinet", "dresser", "sofa", "door", "wall"}:
        return "obstacle", label

    if raw in IGNORE_LABELS:
        return "ignore", label

    return "ignore", label


def load_objects(pcd_path):
    with gzip.open(pcd_path, "rb") as f:
        data = pickle.load(f)
    return data["objects"]


def points_to_cells(pts, origin, resolution, width, height):
    cols = np.floor((pts[:, 0] - origin[0]) / resolution).astype(int)
    rows = np.floor((pts[:, 1] - origin[1]) / resolution).astype(int)

    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    return rows[valid], cols[valid]


def mark_cells(grid, rows, cols, value, radius=0, overwrite=True):
    h, w = grid.shape

    rows = np.asarray(rows)
    cols = np.asarray(cols)

    if len(rows) == 0:
        return

    if radius <= 0:
        if overwrite:
            grid[rows, cols] = value
        else:
            mask = grid[rows, cols] != OBSTACLE
            grid[rows[mask], cols[mask]] = value
        return

    for r, c in zip(rows, cols):
        r0 = max(0, int(r) - radius)
        r1 = min(h, int(r) + radius + 1)
        c0 = max(0, int(c) - radius)
        c1 = min(w, int(c) + radius + 1)

        if overwrite:
            grid[r0:r1, c0:c1] = value
        else:
            sub = grid[r0:r1, c0:c1]
            sub[sub != OBSTACLE] = value


def astar(costmap, start, goal):
    h, w = costmap.shape

    if costmap[start] >= OBSTACLE:
        return None
    if costmap[goal] >= OBSTACLE:
        return None

    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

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

            if costmap[nr, nc] >= OBSTACLE:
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
    free = np.argwhere(costmap == FREE)

    if len(free) == 0:
        free = np.argwhere(costmap < OBSTACLE)

    if len(free) == 0:
        raise RuntimeError("No free cells.")

    # 避免选到最边缘
    h, w = costmap.shape
    margin = 5
    inner = free[
        (free[:, 0] >= margin) &
        (free[:, 0] < h - margin) &
        (free[:, 1] >= margin) &
        (free[:, 1] < w - margin)
    ]

    if len(inner) > 0:
        free = inner

    sums = free[:, 0] + free[:, 1]
    start = tuple(int(x) for x in free[np.argmin(sums)])

    dists = np.sum((free - np.asarray(start)) ** 2, axis=1)
    goal = tuple(int(x) for x in free[np.argmax(dists)])

    return start, goal


def grid_to_rgb(grid):
    img = np.ones((grid.shape[0], grid.shape[1], 3), dtype=float)

    # free: white
    img[grid == FREE] = [1.0, 1.0, 1.0]

    # movable: orange
    img[grid == MOVABLE] = [1.0, 0.55, 0.05]

    # obstacle: black
    img[grid == OBSTACLE] = [0.0, 0.0, 0.0]

    return img


def plot_compare(baseline, semantic, path_base, path_sem, start, goal, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    panels = [
        ("Baseline occupancy map\nmovable objects = obstacles", baseline, path_base),
        ("Semantic costmap\nmovable objects = traversable high-cost", semantic, path_sem),
    ]

    for ax, (title, grid, path) in zip(axes, panels):
        ax.imshow(grid_to_rgb(grid), origin="lower")
        ax.set_title(title)

        ax.scatter([start[1]], [start[0]], c="lime", s=80, marker="o", label="start")
        ax.scatter([goal[1]], [goal[0]], c="blue", s=120, marker="*", label="goal")

        if path is not None:
            rows = [p[0] for p in path]
            cols = [p[1] for p in path]
            ax.plot(cols, rows, c="red", linewidth=2, label="path")

        ax.set_xlabel("grid x")
        ax.set_ylabel("grid y")
        ax.legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close()



def bresenham_line(r0, c0, r1, c1):
    """Return grid cells on a line between two cells."""
    r0, c0, r1, c1 = int(r0), int(c0), int(r1), int(c1)

    cells = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1

    err = dc - dr
    r, c = r0, c0

    while True:
        cells.append((r, c))
        if r == r1 and c == c1:
            break

        e2 = 2 * err
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr

    return cells



def convex_hull_monotonic_chain(points):
    """
    points: Nx2 array as [col, row].
    Return convex hull points in counter-clockwise order.
    """
    pts = sorted(set((float(x), float(y)) for x, y in points))

    if len(pts) <= 1:
        return np.asarray(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for pt in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0:
            lower.pop()
        lower.append(pt)

    upper = []
    for pt in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0:
            upper.pop()
        upper.append(pt)

    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull, dtype=float)


def build_outer_point_room_mask(extent_xy, origin, resolution, width, height,
                                bins=720, wall_radius=2, outer_percentile=98.0):
    """
    Build a virtual wall using convex hull of projected point cloud.

    Compared with radial outer-boundary extraction, convex hull will not cut
    into the room interior. It is better for visualization when the observed
    room/object point cloud is sparse or non-star-shaped.
    """
    from matplotlib.path import Path as MplPath

    x = extent_xy[:, 0]
    y = extent_xy[:, 1]

    # 去除极端离群点，避免 hull 被远处少量点拉得太大
    low_x, high_x = np.percentile(x, [100.0 - outer_percentile, outer_percentile])
    low_y, high_y = np.percentile(y, [100.0 - outer_percentile, outer_percentile])

    keep = (x >= low_x) & (x <= high_x) & (y >= low_y) & (y <= high_y)
    x = x[keep]
    y = y[keep]

    cols = np.floor((x - origin[0]) / resolution).astype(int)
    rows = np.floor((y - origin[1]) / resolution).astype(int)

    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    rows = rows[valid]
    cols = cols[valid]

    if len(rows) < 10:
        raise RuntimeError("Not enough projected points to build convex outer wall.")

    points_xy = np.stack([cols, rows], axis=1)
    hull_xy = convex_hull_monotonic_chain(points_xy)

    if len(hull_xy) < 3:
        raise RuntimeError("Convex hull has too few points.")

    # 填充凸包内部作为 room mask
    yy, xx = np.mgrid[0:height, 0:width]
    query = np.vstack((xx.ravel(), yy.ravel())).T

    path = MplPath(hull_xy)
    room_mask = path.contains_points(query).reshape(height, width)

    # 沿凸包边界画虚拟墙
    wall_mask = np.zeros((height, width), dtype=bool)

    hull_rc = [(int(row), int(col)) for col, row in hull_xy]

    for i in range(len(hull_rc)):
        r0, c0 = hull_rc[i]
        r1, c1 = hull_rc[(i + 1) % len(hull_rc)]

        for r, c in bresenham_line(r0, c0, r1, c1):
            r0b = max(0, r - wall_radius)
            r1b = min(height, r + wall_radius + 1)
            c0b = max(0, c - wall_radius)
            c1b = min(width, c + wall_radius + 1)
            wall_mask[r0b:r1b, c0b:c1b] = True

    room_mask = room_mask | wall_mask

    return room_mask, wall_mask, hull_rc



def make_jsonable(x):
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



def make_rect_room_mask(height, width, border_cells=8):
    """
    Approximate room interior as a filled rectangle inside the map extent.
    This avoids holes/gaps along the room boundary for visualization experiments.
    """
    mask = np.zeros((height, width), dtype=bool)
    b = int(max(0, border_cells))
    mask[b:height-b, b:width-b] = True
    return mask


def erode_mask(mask, radius):
    """
    Pure numpy binary erosion. Keeps cells whose surrounding square neighborhood
    is fully inside mask.
    """
    if radius <= 0:
        return mask.copy()

    h, w = mask.shape
    out = np.zeros_like(mask, dtype=bool)

    for r in range(radius, h - radius):
        for c in range(radius, w - radius):
            patch = mask[r-radius:r+radius+1, c-radius:c+radius+1]
            if patch.all():
                out[r, c] = True

    return out



def choose_start_goal_inside_room(costmap, room_mask, inner_margin_cells=12):
    """
    Choose start/goal from the largest connected traversable component inside room.
    Traversable means cost < OBSTACLE, so movable cells are allowed for semantic planning.
    """
    safe_room = erode_mask(room_mask, inner_margin_cells)
    traversable = (costmap < OBSTACLE) & safe_room

    h, w = costmap.shape
    visited = np.zeros_like(traversable, dtype=bool)

    best_component = []

    for r in range(h):
        for c in range(w):
            if not traversable[r, c] or visited[r, c]:
                continue

            q = [(r, c)]
            visited[r, c] = True
            comp = []

            while q:
                cr, cc = q.pop()
                comp.append((cr, cc))

                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr = cr + dr
                    nc = cc + dc

                    if nr < 0 or nr >= h or nc < 0 or nc >= w:
                        continue

                    if visited[nr, nc]:
                        continue

                    if not traversable[nr, nc]:
                        continue

                    visited[nr, nc] = True
                    q.append((nr, nc))

            if len(comp) > len(best_component):
                best_component = comp

    if len(best_component) == 0:
        raise RuntimeError("No connected traversable component inside room.")

    comp = np.asarray(best_component, dtype=int)

    # start: 左下内部区域
    sums = comp[:, 0] + comp[:, 1]
    start = tuple(int(x) for x in comp[np.argmin(sums)])

    # goal: 同一个连通区域内距离 start 最远的点
    dists = np.sum((comp - np.asarray(start)) ** 2, axis=1)
    goal = tuple(int(x) for x in comp[np.argmax(dists)])

    print("largest connected component size:", len(best_component))

    return start, goal



def parse_grid(s):
    if s is None:
        return None
    a, b = str(s).replace(" ", "").split(",")
    return int(a), int(b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pcd",
        default=str(Path.home() / "ConceptGraphs_data/Replica/office2/exps/s_mapping_stride10/pcd_s_mapping_stride10.pkl.gz")
    )
    parser.add_argument("--out_dir", default="outputs/office2_pcd_nav_clean")
    parser.add_argument("--resolution", type=float, default=0.03)
    parser.add_argument("--margin", type=float, default=0.12)
    parser.add_argument("--percentile_low", type=float, default=1.0)
    parser.add_argument("--percentile_high", type=float, default=99.0)
    parser.add_argument("--object_radius", type=int, default=0)
    parser.add_argument("--room_border_cells", type=int, default=8)
    parser.add_argument("--inner_margin_cells", type=int, default=14)
    parser.add_argument("--wall_radius", type=int, default=5)
    parser.add_argument("--door_radius", type=int, default=4)
    parser.add_argument("--boundary_thickness", type=int, default=4)
    parser.add_argument("--outer_wall_bins", type=int, default=720)
    parser.add_argument("--outer_wall_radius", type=int, default=2)
    parser.add_argument("--outer_wall_percentile", type=float, default=98.0)
    parser.add_argument("--movable_cost", type=int, default=180)
    parser.add_argument("--start_grid", default=None)
    parser.add_argument("--goal_grid", default=None)
    args = parser.parse_args()

    pcd_path = Path(args.pcd).expanduser()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    objects = load_objects(pcd_path)

    processed = []
    extent_pts = []

    for idx, obj in enumerate(objects):
        raw_label = obj.get("class_name", "unknown")
        nav_type, label = nav_type_from_label(raw_label)

        pts = obj.get("pcd_np", None)
        if pts is None:
            continue

        pts = np.asarray(pts).reshape(-1, 3)
        if len(pts) == 0:
            continue

        # ceiling 不参与地图范围，否则会把范围拉奇怪
        if label != "ceiling":
            extent_pts.append(pts[:, :2])

        processed.append({
            "id": idx,
            "raw_label": str(raw_label),
            "label": label,
            "nav_type": nav_type,
            "pts": pts
        })

    if len(extent_pts) == 0:
        raise RuntimeError("No points for map extent.")

    extent_xy = np.concatenate(extent_pts, axis=0)

    min_x = float(np.percentile(extent_xy[:, 0], args.percentile_low) - args.margin)
    max_x = float(np.percentile(extent_xy[:, 0], args.percentile_high) + args.margin)
    min_y = float(np.percentile(extent_xy[:, 1], args.percentile_low) - args.margin)
    max_y = float(np.percentile(extent_xy[:, 1], args.percentile_high) + args.margin)

    origin = [min_x, min_y]
    width = int(np.ceil((max_x - min_x) / args.resolution))
    height = int(np.ceil((max_y - min_y) / args.resolution))

    # 先全部设为 obstacle，再只把点云外轮廓内部设为 free。
    # 虚拟墙沿最外层点云生成，不再使用矩形边框。
    baseline = np.ones((height, width), dtype=np.uint8) * OBSTACLE
    semantic = np.ones((height, width), dtype=np.uint8) * OBSTACLE

    room_mask, virtual_wall_mask, outer_hull_rc = build_outer_point_room_mask(
        extent_xy,
        origin,
        args.resolution,
        width,
        height,
        bins=args.outer_wall_bins,
        wall_radius=args.outer_wall_radius,
        outer_percentile=args.outer_wall_percentile,
    )

    baseline[room_mask] = FREE
    semantic[room_mask] = FREE

    # 沿最外层点云生成的虚拟墙
    baseline[virtual_wall_mask] = OBSTACLE
    semantic[virtual_wall_mask] = OBSTACLE

    print("outer point-cloud virtual wall cells:", int(virtual_wall_mask.sum()))
    print("outer hull points:", len(outer_hull_rc))

    movable_masks = []
    object_records = []

    # 先画 movable 和 obstacle。passable 保持 free。
    # fixed obstacle 后画，优先级最高。
    for phase in ["movable", "obstacle"]:
        for item in processed:
            if item["nav_type"] != phase:
                continue

            rows, cols = points_to_cells(item["pts"], origin, args.resolution, width, height)

            if len(rows) == 0:
                continue

            if phase == "movable":
                mark_cells(baseline, rows, cols, OBSTACLE, radius=args.object_radius)
                mark_cells(semantic, rows, cols, MOVABLE, radius=args.object_radius)

                mask = np.zeros_like(semantic, dtype=bool)
                mark_cells(mask, rows, cols, True, radius=args.object_radius)
                movable_masks.append({
                    "id": item["id"],
                    "label": item["label"],
                    "raw_label": item["raw_label"],
                    "mask": mask
                })

                cost_value = MOVABLE

            else:
                # 不再对 wall / door 做额外加粗。
                # 所有固定障碍物都只按照 object_radius 投影，
                # 房间封闭只依赖 room mask 外圈虚拟墙。
                mark_cells(baseline, rows, cols, OBSTACLE, radius=args.object_radius)
                mark_cells(semantic, rows, cols, OBSTACLE, radius=args.object_radius)
                cost_value = OBSTACLE

            object_records.append({
                "id": int(item["id"]),
                "label": item["label"],
                "raw_label": item["raw_label"],
                "nav_type": phase,
                "cost_value": int(cost_value),
                "num_points": int(len(item["pts"]))
            })

    manual_start = parse_grid(args.start_grid)
    manual_goal = parse_grid(args.goal_grid)

    if manual_start is not None and manual_goal is not None:
        start, goal = manual_start, manual_goal
        print("Using manual start/goal.")
    else:
        start, goal = choose_start_goal_inside_room(
            semantic,
            room_mask,
            inner_margin_cells=args.inner_margin_cells
        )
        print("Using automatic start/goal inside room.")

    print("map size:", width, height)
    print("origin:", origin)
    print("resolution:", args.resolution)
    print("start:", start, "baseline:", int(baseline[start]), "semantic:", int(semantic[start]))
    print("goal:", goal, "baseline:", int(baseline[goal]), "semantic:", int(semantic[goal]))
    print("object_radius:", args.object_radius)

    path_base = astar(baseline, start, goal)
    path_sem = astar(semantic, start, goal)

    crossed = []
    if path_sem is not None:
        for m in movable_masks:
            hit = sum(1 for r, c in path_sem if m["mask"][r, c])
            if hit > 0:
                crossed.append({
                    "id": int(m["id"]),
                    "label": m["label"],
                    "raw_label": m["raw_label"],
                    "hit_cell_count": int(hit),
                    "action": "move_object_out_of_path"
                })

    result = {
        "source_pcd": str(pcd_path),
        "map_info": {
            "resolution": args.resolution,
            "origin": origin,
            "width": width,
            "height": height,
            "room_border_cells": args.room_border_cells,
            "inner_margin_cells": args.inner_margin_cells,
            "note": "Room interior is approximated by a filled room mask; object footprints are projected from ConceptGraphs pcd_np, not bbox."
        },
        "start_grid": start,
        "goal_grid": goal,
        "baseline": {
            "success": path_base is not None,
            "path_length": len(path_base) if path_base is not None else None
        },
        "semantic": {
            "success": path_sem is not None,
            "path_length": len(path_sem) if path_sem is not None else None,
            "movable_cells": sum(1 for p in path_sem if semantic[p] == MOVABLE) if path_sem is not None else None
        },
        "crossed_movable_objects": crossed,
        "objects": object_records
    }

    with open(out_dir / "office2_clean_nav_report.json", "w", encoding="utf-8") as f:
        json.dump(make_jsonable(result), f, indent=2, ensure_ascii=False)

    plot_compare(
        baseline,
        semantic,
        path_base,
        path_sem,
        start,
        goal,
        out_dir / "office2_clean_nav_compare.png"
    )

    print("\nBaseline:", result["baseline"])
    print("Semantic:", result["semantic"])
    print("Crossed movable objects:", crossed)
    print("\nSaved:")
    print(out_dir / "office2_clean_nav_compare.png")
    print(out_dir / "office2_clean_nav_report.json")


if __name__ == "__main__":
    main()
