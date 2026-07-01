import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from build_nav_from_office2_pcd_convex_wall import (
    FREE,
    OBSTACLE,
    load_objects,
    nav_type_from_label,
    points_to_cells,
    mark_cells,
    astar,
    build_outer_point_room_mask,
)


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


def grid_to_rgb(grid, movable_cost):
    img = np.ones((grid.shape[0], grid.shape[1], 3), dtype=float)

    img[grid == FREE] = [1.0, 1.0, 1.0]
    img[grid == movable_cost] = [1.0, 0.55, 0.05]
    img[grid == OBSTACLE] = [0.0, 0.0, 0.0]

    return img


def nearest_free(costmap, room_mask, rc, max_radius=40):
    h, w = costmap.shape
    r, c = int(rc[0]), int(rc[1])

    best = None
    best_d = 10**9

    for rr in range(max(0, r - max_radius), min(h, r + max_radius + 1)):
        for cc in range(max(0, c - max_radius), min(w, c + max_radius + 1)):
            if not room_mask[rr, cc]:
                continue
            if costmap[rr, cc] != FREE:
                continue

            d = abs(rr - r) + abs(cc - c)
            if d < best_d:
                best = (rr, cc)
                best_d = d

    return best


def path_hit_count(path, mask):
    if path is None:
        return 0
    return sum(1 for r, c in path if mask[r, c])


def build_maps(args):
    objects = load_objects(Path(args.pcd).expanduser())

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

        if label != "ceiling":
            extent_pts.append(pts[:, :2])

        processed.append({
            "id": idx,
            "raw_label": str(raw_label),
            "label": label,
            "nav_type": nav_type,
            "pts": pts
        })

    extent_xy = np.concatenate(extent_pts, axis=0)

    min_x = float(np.percentile(extent_xy[:, 0], 1.0) - args.margin)
    max_x = float(np.percentile(extent_xy[:, 0], 99.0) + args.margin)
    min_y = float(np.percentile(extent_xy[:, 1], 1.0) - args.margin)
    max_y = float(np.percentile(extent_xy[:, 1], 99.0) + args.margin)

    origin = [min_x, min_y]
    width = int(np.ceil((max_x - min_x) / args.resolution))
    height = int(np.ceil((max_y - min_y) / args.resolution))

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

    baseline[virtual_wall_mask] = OBSTACLE
    semantic[virtual_wall_mask] = OBSTACLE

    movable_items = []
    fixed_obstacle_mask = virtual_wall_mask.copy()

    for phase in ["movable", "obstacle"]:
        for item in processed:
            if item["nav_type"] != phase:
                continue

            rows, cols = points_to_cells(item["pts"], origin, args.resolution, width, height)

            if len(rows) == 0:
                continue

            if phase == "movable":
                mark_cells(baseline, rows, cols, OBSTACLE, radius=args.object_radius)
                mark_cells(semantic, rows, cols, args.movable_cost, radius=args.object_radius)

                mask = np.zeros_like(semantic, dtype=bool)
                mark_cells(mask, rows, cols, True, radius=args.object_radius)

                movable_items.append({
                    "id": item["id"],
                    "label": item["label"],
                    "raw_label": item["raw_label"],
                    "mask": mask,
                    "rmin": int(rows.min()),
                    "rmax": int(rows.max()),
                    "cmin": int(cols.min()),
                    "cmax": int(cols.max()),
                    "center": (int(np.mean(rows)), int(np.mean(cols))),
                    "num_points": int(len(item["pts"]))
                })

            else:
                mark_cells(baseline, rows, cols, OBSTACLE, radius=args.object_radius)
                mark_cells(semantic, rows, cols, OBSTACLE, radius=args.object_radius)
                mark_cells(fixed_obstacle_mask, rows, cols, True, radius=args.object_radius)

    return {
        "baseline": baseline,
        "semantic": semantic,
        "room_mask": room_mask,
        "virtual_wall_mask": virtual_wall_mask,
        "fixed_obstacle_mask": fixed_obstacle_mask,
        "movable_items": movable_items,
        "origin": origin,
        "width": width,
        "height": height,
        "outer_hull_rc": outer_hull_rc,
    }


def find_interaction_pair(baseline, semantic, room_mask, movable_items, args):
    candidates = []

    for obj in movable_items:
        cr, cc = obj["center"]

        proposals = []
        for offset in [12, 18, 24, 30, 36, 44, 52]:
            proposals.append(((cr, obj["cmin"] - offset), (cr, obj["cmax"] + offset)))
            proposals.append(((cr, obj["cmax"] + offset), (cr, obj["cmin"] - offset)))
            proposals.append(((obj["rmin"] - offset, cc), (obj["rmax"] + offset, cc)))
            proposals.append(((obj["rmax"] + offset, cc), (obj["rmin"] - offset, cc)))

        for s0, g0 in proposals:
            start = nearest_free(semantic, room_mask, s0, max_radius=45)
            goal = nearest_free(semantic, room_mask, g0, max_radius=45)

            if start is None or goal is None:
                continue

            path_sem = astar(semantic, start, goal)
            if path_sem is None:
                continue

            hit = path_hit_count(path_sem, obj["mask"])
            if hit < args.min_hit_cells:
                continue

            path_base = astar(baseline, start, goal)

            candidates.append({
                "object_id": obj["id"],
                "label": obj["label"],
                "raw_label": obj["raw_label"],
                "start": start,
                "goal": goal,
                "hit_cells": hit,
                "semantic_len": len(path_sem),
                "baseline_success": path_base is not None,
                "baseline_len": len(path_base) if path_base is not None else None,
                "path_sem": path_sem,
                "path_base": path_base,
            })

    if len(candidates) == 0:
        raise RuntimeError("No interaction candidate found. Try lower --min_hit_cells or lower --movable_cost.")

    # 优先选择 baseline 失败的；其次选择穿过 movable cells 更多的
    candidates.sort(key=lambda x: (
        x["baseline_success"],
        -x["hit_cells"],
        x["semantic_len"],
    ))

    return candidates[0], candidates


def plot_three_panels(baseline, semantic, after_map, path_base, path_sem, path_after,
                      start, goal, movable_cost, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))

    panels = [
        ("Baseline occupancy\nmovable objects = obstacles", baseline, path_base),
        ("Initial semantic costmap\npath may cross movable object", semantic, path_sem),
        ("After interaction\nmoved object removed, replan", after_map, path_after),
    ]

    for ax, (title, grid, path) in zip(axes, panels):
        ax.imshow(grid_to_rgb(grid, movable_cost), origin="lower")
        ax.set_title(title)

        ax.scatter([start[1]], [start[0]], c="lime", s=90, marker="o", label="start")
        ax.scatter([goal[1]], [goal[0]], c="blue", s=130, marker="*", label="goal")

        if path is not None:
            rows = [p[0] for p in path]
            cols = [p[1] for p in path]
            ax.plot(cols, rows, c="red", linewidth=2, label="path")
        else:
            ax.text(0.5, 0.5, "No path", transform=ax.transAxes,
                    ha="center", va="center", fontsize=18, color="red")

        ax.set_xlabel("grid x")
        ax.set_ylabel("grid y")
        ax.legend()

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
    parser.add_argument("--out_dir", default="outputs/office2_interactive_pcd_nav")
    parser.add_argument("--resolution", type=float, default=0.02)
    parser.add_argument("--margin", type=float, default=0.12)
    parser.add_argument("--object_radius", type=int, default=0)
    parser.add_argument("--movable_cost", type=int, default=80)
    parser.add_argument("--min_hit_cells", type=int, default=3)
    parser.add_argument("--outer_wall_bins", type=int, default=720)
    parser.add_argument("--outer_wall_radius", type=int, default=2)
    parser.add_argument("--outer_wall_percentile", type=float, default=99.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = build_maps(args)

    baseline = data["baseline"]
    semantic = data["semantic"]

    best, candidates = find_interaction_pair(
        baseline,
        semantic,
        data["room_mask"],
        data["movable_items"],
        args,
    )

    start = best["start"]
    goal = best["goal"]
    path_base = best["path_base"]
    path_sem = best["path_sem"]

    crossed = []
    for obj in data["movable_items"]:
        hit = path_hit_count(path_sem, obj["mask"])
        if hit > 0:
            crossed.append({
                "id": obj["id"],
                "label": obj["label"],
                "raw_label": obj["raw_label"],
                "hit_cell_count": hit,
                "action": "move_object_out_of_path"
            })

    # 模拟移动物体：把路径穿过的 movable object 从 costmap 中清除
    after_map = semantic.copy()

    crossed_ids = {x["id"] for x in crossed}
    for obj in data["movable_items"]:
        if obj["id"] in crossed_ids:
            after_map[obj["mask"]] = FREE

    # 恢复固定障碍物和虚拟墙，避免误清除
    after_map[data["fixed_obstacle_mask"]] = OBSTACLE

    path_after = astar(after_map, start, goal)

    after_crossed = []
    if path_after is not None:
        for obj in data["movable_items"]:
            # 已经执行 move_object 的物体视为被移出路径，
            # 不再计入 remaining crossed movable objects。
            if obj["id"] in crossed_ids:
                continue

            hit = path_hit_count(path_after, obj["mask"])
            if hit > 0:
                after_crossed.append({
                    "id": obj["id"],
                    "label": obj["label"],
                    "raw_label": obj["raw_label"],
                    "hit_cell_count": hit,
                })

    result = {
        "source_pcd": str(Path(args.pcd).expanduser()),
        "map_info": {
            "resolution": args.resolution,
            "origin": data["origin"],
            "width": data["width"],
            "height": data["height"],
            "outer_wall": "convex hull virtual wall from projected point cloud"
        },
        "selected_candidate": {
            "object_id": best["object_id"],
            "label": best["label"],
            "raw_label": best["raw_label"],
            "start_grid": start,
            "goal_grid": goal,
            "hit_cells": best["hit_cells"],
            "baseline_success": best["baseline_success"],
            "baseline_len": best["baseline_len"],
            "semantic_len": best["semantic_len"],
        },
        "baseline": {
            "success": path_base is not None,
            "path_length": len(path_base) if path_base is not None else None
        },
        "initial_semantic": {
            "success": path_sem is not None,
            "path_length": len(path_sem) if path_sem is not None else None,
            "movable_cells": sum(1 for p in path_sem if semantic[p] == args.movable_cost)
        },
        "crossed_movable_objects": crossed,
        "actions": [
            {
                "action_type": "move_object",
                "object_id": x["id"],
                "label": x["label"],
                "reason": "object lies on the planned path and is movable",
                "expected_effect": "clear the path and replan"
            }
            for x in crossed
        ],
        "after_interaction": {
            "success": path_after is not None,
            "path_length": len(path_after) if path_after is not None else None,
            "remaining_crossed_movable_objects": after_crossed
        },
        "num_candidates": len(candidates)
    }

    with open(out_dir / "office2_interactive_nav_report.json", "w", encoding="utf-8") as f:
        json.dump(make_jsonable(result), f, indent=2, ensure_ascii=False)

    plot_three_panels(
        baseline,
        semantic,
        after_map,
        path_base,
        path_sem,
        path_after,
        start,
        goal,
        args.movable_cost,
        out_dir / "office2_interactive_nav_result.png"
    )

    print("Selected candidate:")
    print({k: v for k, v in result["selected_candidate"].items() if k not in []})
    print("\nBaseline:", result["baseline"])
    print("Initial semantic:", result["initial_semantic"])
    print("Crossed movable objects:", crossed)
    print("After interaction:", result["after_interaction"])
    print("\nSaved:")
    print(out_dir / "office2_interactive_nav_result.png")
    print(out_dir / "office2_interactive_nav_report.json")


if __name__ == "__main__":
    main()
