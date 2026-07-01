#!/usr/bin/env python3
import os
import json
import math
import yaml
import argparse

import cv2
import numpy as np

from plan_manual_start_goal_affordance_safe import (
    FREE, MOVABLE, OBSTACLE, UNKNOWN,
    parse_map_yaml,
    map_xy_to_grid_rc,
    grid_rc_to_map_xy,
    inflate_mask,
    nearest_passable_cell,
    astar,
    path_crosses_movable,
    draw_path
)


def path_to_xy(path_rc, resolution, origin_x, origin_y):
    if path_rc is None:
        return []
    return [
        list(grid_rc_to_map_xy(r, c, resolution, origin_x, origin_y))
        for r, c in path_rc
    ]


def point_before_index(path_xy, index, dist_m):
    if index <= 0:
        return path_xy[0]

    remain = dist_m
    cur = path_xy[index]

    for i in range(index, 0, -1):
        p0 = path_xy[i - 1]
        p1 = cur
        seg = math.hypot(p1[0] - p0[0], p1[1] - p0[1])

        if seg >= remain and seg > 1e-6:
            ratio = remain / seg
            return [
                p1[0] + (p0[0] - p1[0]) * ratio,
                p1[1] + (p0[1] - p1[1]) * ratio
            ]

        remain -= seg
        cur = p0

    return path_xy[0]


def point_after_index(path_xy, index, dist_m):
    if index >= len(path_xy) - 1:
        return path_xy[-1]

    remain = dist_m
    cur = path_xy[index]

    for i in range(index, len(path_xy) - 1):
        p0 = cur
        p1 = path_xy[i + 1]
        seg = math.hypot(p1[0] - p0[0], p1[1] - p0[1])

        if seg >= remain and seg > 1e-6:
            ratio = remain / seg
            return [
                p0[0] + (p1[0] - p0[0]) * ratio,
                p0[1] + (p1[1] - p0[1]) * ratio
            ]

        remain -= seg
        cur = p1

    return path_xy[-1]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--poses_yaml",
        default=os.path.expanduser("~/fetch_ws/src/fetch_semantic_nav/config/soccer_start_goal_poses.yaml")
    )

    parser.add_argument(
        "--affordance_dir",
        default=os.path.expanduser("~/concept-graphs/semantic_nav_sim/outputs/final_soccer_affordance_map")
    )

    parser.add_argument(
        "--map_yaml",
        default=os.path.expanduser("~/concept-graphs/semantic_nav_sim/outputs/gazebo_fetch_soccer_ros_map/gazebo_fetch_soccer_z120.yaml")
    )

    parser.add_argument("--safety_margin", type=float, default=0.10)
    parser.add_argument("--movable_extra_cost", type=float, default=1.0)
    parser.add_argument("--pre_push_dist", type=float, default=0.55)
    parser.add_argument("--after_push_dist", type=float, default=0.80)

    parser.add_argument(
        "--out_json",
        default=os.path.expanduser("~/fetch_ws/src/fetch_semantic_nav/config/planning_results/soccer_safe010_selected_result.json")
    )

    parser.add_argument(
        "--out_png",
        default=os.path.expanduser("~/fetch_ws/src/fetch_semantic_nav/config/planning_results/soccer_safe010_selected_result.png")
    )

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)

    resolution, origin_x, origin_y = parse_map_yaml(args.map_yaml)
    safety_cells = int(round(args.safety_margin / resolution))

    class_grid_raw = np.load(os.path.join(args.affordance_dir, "affordance_class_grid.npy"))

    object_id_path = os.path.join(args.affordance_dir, "object_id_grid.npy")
    if os.path.exists(object_id_path):
        object_id_grid = np.load(object_id_path)
    else:
        object_id_grid = np.full(class_grid_raw.shape, -1, dtype=np.int32)

    with open(args.poses_yaml, "r") as f:
        poses = yaml.safe_load(f)["poses"]

    start_pose = poses["start"]
    goal_pose = poses["goal"]

    start_rc_raw = map_xy_to_grid_rc(start_pose["x"], start_pose["y"], resolution, origin_x, origin_y)
    goal_rc_raw = map_xy_to_grid_rc(goal_pose["x"], goal_pose["y"], resolution, origin_x, origin_y)

    fixed_obstacle_raw = class_grid_raw == OBSTACLE
    movable_raw = class_grid_raw == MOVABLE
    unknown_raw = class_grid_raw == UNKNOWN

    inflated_fixed_obstacle = inflate_mask(fixed_obstacle_raw | unknown_raw, safety_cells)

    affordance_grid = np.full(class_grid_raw.shape, FREE, dtype=np.uint8)
    affordance_grid[inflated_fixed_obstacle] = OBSTACLE
    valid_movable = movable_raw & (~inflated_fixed_obstacle)
    affordance_grid[valid_movable] = MOVABLE

    baseline_obstacle_raw = fixed_obstacle_raw | unknown_raw | movable_raw
    inflated_baseline_obstacle = inflate_mask(baseline_obstacle_raw, safety_cells)

    baseline_grid = np.full(class_grid_raw.shape, FREE, dtype=np.uint8)
    baseline_grid[inflated_baseline_obstacle] = OBSTACLE

    affordance_passable = (affordance_grid == FREE) | (affordance_grid == MOVABLE)

    start_rc = nearest_passable_cell(start_rc_raw, affordance_passable, max_radius=80)
    goal_rc = nearest_passable_cell(goal_rc_raw, affordance_passable, max_radius=80)

    if start_rc is None:
        raise RuntimeError("Cannot find safe start.")
    if goal_rc is None:
        raise RuntimeError("Cannot find safe goal.")

    baseline_path, baseline_cost = astar(
        baseline_grid,
        start_rc,
        goal_rc,
        allow_movable=False,
        movable_extra_cost=args.movable_extra_cost
    )

    affordance_path, affordance_cost = astar(
        affordance_grid,
        start_rc,
        goal_rc,
        allow_movable=True,
        movable_extra_cost=args.movable_extra_cost
    )

    if affordance_path is None:
        raise RuntimeError("Affordance path failed.")

    baseline_cross, baseline_hit, baseline_oids = path_crosses_movable(
        baseline_path, movable_raw, object_id_grid
    )

    affordance_cross, affordance_hit, affordance_oids = path_crosses_movable(
        affordance_path, movable_raw, object_id_grid
    )

    affordance_path_xy = path_to_xy(affordance_path, resolution, origin_x, origin_y)
    baseline_path_xy = path_to_xy(baseline_path, resolution, origin_x, origin_y)

    movable_indices = [
        i for i, (r, c) in enumerate(affordance_path)
        if movable_raw[r, c]
    ]

    if len(movable_indices) > 0:
        first_movable_i = movable_indices[0]
        last_movable_i = movable_indices[-1]

        pre_push_xy = point_before_index(affordance_path_xy, first_movable_i, args.pre_push_dist)
        after_push_xy = point_after_index(affordance_path_xy, last_movable_i, args.after_push_dist)
    else:
        first_movable_i = None
        last_movable_i = None
        pre_push_xy = affordance_path_xy[0]
        after_push_xy = affordance_path_xy[-1]

    push_yaw = math.atan2(
        after_push_xy[1] - pre_push_xy[1],
        after_push_xy[0] - pre_push_xy[0]
    )

    movable_cells = np.argwhere(movable_raw)
    ball_center_rc = movable_cells.mean(axis=0)
    ball_rc = [int(round(ball_center_rc[0])), int(round(ball_center_rc[1]))]
    ball_xy = list(grid_rc_to_map_xy(ball_rc[0], ball_rc[1], resolution, origin_x, origin_y))

    result = {
        "poses_yaml": args.poses_yaml,
        "map_yaml": args.map_yaml,
        "affordance_dir": args.affordance_dir,
        "resolution": resolution,
        "origin": [origin_x, origin_y],
        "safety_margin_m": args.safety_margin,
        "safety_margin_cells": safety_cells,

        "start_pose_map": start_pose,
        "goal_pose_map": goal_pose,

        "start_rc_raw": list(start_rc_raw),
        "goal_rc_raw": list(goal_rc_raw),
        "start_rc_used": list(start_rc),
        "goal_rc_used": list(goal_rc),
        "start_xy_used": list(grid_rc_to_map_xy(start_rc[0], start_rc[1], resolution, origin_x, origin_y)),
        "goal_xy_used": list(grid_rc_to_map_xy(goal_rc[0], goal_rc[1], resolution, origin_x, origin_y)),

        "ball_center_grid_rc": ball_rc,
        "ball_center_xy": ball_xy,

        "baseline_success": baseline_path is not None,
        "baseline_cost": baseline_cost,
        "baseline_path_length_cells": None if baseline_path is None else len(baseline_path),
        "baseline_crosses_movable": baseline_cross,
        "baseline_cross_movable_cells": baseline_hit,
        "baseline_cross_object_ids": baseline_oids,

        "affordance_success": True,
        "affordance_cost": affordance_cost,
        "affordance_path_length_cells": len(affordance_path),
        "affordance_crosses_movable": affordance_cross,
        "affordance_cross_movable_cells": affordance_hit,
        "affordance_cross_object_ids": affordance_oids,

        "first_movable_path_index": first_movable_i,
        "last_movable_path_index": last_movable_i,
        "pre_push_xy": pre_push_xy,
        "after_push_xy": after_push_xy,
        "push_yaw": push_yaw,

        "baseline_path_rc": [] if baseline_path is None else [list(p) for p in baseline_path],
        "baseline_path_xy": baseline_path_xy,
        "affordance_path_rc": [list(p) for p in affordance_path],
        "affordance_path_xy": affordance_path_xy,

        "note": "Selected safe010 path with full path geometry. It does not use Gazebo model_states."
    }

    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2)

    canvas = np.zeros((*class_grid_raw.shape, 3), dtype=np.uint8)
    canvas[:] = (255, 255, 255)

    safety_zone_only = inflated_fixed_obstacle & (~fixed_obstacle_raw)
    canvas[safety_zone_only] = (180, 180, 180)
    canvas[fixed_obstacle_raw] = (0, 0, 0)
    canvas[movable_raw] = (0, 255, 0)

    draw_path(canvas, baseline_path, (0, 0, 255), 2)
    draw_path(canvas, affordance_path, (255, 0, 0), 2)

    sr, sc = start_rc
    gr, gc = goal_rc

    cv2.circle(canvas, (sc, sr), 5, (0, 255, 255), -1)
    cv2.circle(canvas, (gc, gr), 5, (255, 255, 0), -1)

    cv2.imwrite(args.out_png, np.flipud(canvas))

    print("Done.")
    print("Selected safety_margin:", args.safety_margin)
    print("Saved json:", args.out_json)
    print("Saved image:", args.out_png)
    print("Affordance path length:", len(affordance_path))
    print("Affordance crosses movable:", affordance_cross)
    print("Crossed object ids:", affordance_oids)
    print("Pre-push xy:", pre_push_xy)
    print("After-push xy:", after_push_xy)
    print("Push yaw:", push_yaw)


if __name__ == "__main__":
    main()
