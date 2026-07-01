#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
export_exp3_results.py

作用：
  整理实验三结果，生成论文可用的结果目录。

输入：
  outputs/exp3_path_centered_corridor/
    exp3_path_centered_corridor_result.json
    exp3_cost_sweep.csv
    selected_path_with_speed.yaml
    fixed_path_execution_log.csv
    exp3_path_centered_corridor_comparison.png
    detour_soft_costmap.png
    interaction_soft_costmap.png

输出：
  paper_results_exp3/
    README_exp3_results.md
    figures/
    tables/
    logs/
    configs/
"""

import os
import csv
import json
import yaml
import shutil
import argparse
from pathlib import Path


def safe_copy(src, dst):
    src = Path(src)
    dst = Path(dst)
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def read_csv_rows(path):
    path = Path(path)
    if not path.exists():
        return []

    with open(path, "r") as f:
        return list(csv.DictReader(f))


def float_or_none(x):
    try:
        return float(x)
    except Exception:
        return None


def summarize_execution_log(log_csv):
    rows = read_csv_rows(log_csv)

    if not rows:
        return {
            "log_exists": False,
            "num_samples": 0
        }

    tracking_errors = []
    linear_cmds = []
    angular_cmds = []
    statuses = {}
    zone_counts = {}
    speeds = {}

    t0 = float_or_none(rows[0].get("time"))
    t1 = float_or_none(rows[-1].get("time"))

    for r in rows:
        e = float_or_none(r.get("tracking_error"))
        if e is not None:
            tracking_errors.append(e)

        v = float_or_none(r.get("linear_cmd"))
        if v is not None:
            linear_cmds.append(v)

        w = float_or_none(r.get("angular_cmd"))
        if w is not None:
            angular_cmds.append(w)

        status = r.get("status", "unknown")
        statuses[status] = statuses.get(status, 0) + 1

        zone = r.get("speed_zone", "unknown")
        zone_counts[zone] = zone_counts.get(zone, 0) + 1

        sp = r.get("target_speed", "unknown")
        speeds[sp] = speeds.get(sp, 0) + 1

    duration = None
    if t0 is not None and t1 is not None:
        duration = t1 - t0

    reached_goal = "finished" in statuses
    stopped_by_tracking_error = "tracking_error_stop" in statuses

    return {
        "log_exists": True,
        "num_samples": len(rows),
        "duration_s": duration,
        "max_tracking_error_m": max(tracking_errors) if tracking_errors else None,
        "mean_tracking_error_m": sum(tracking_errors) / len(tracking_errors) if tracking_errors else None,
        "max_linear_cmd_mps": max(linear_cmds) if linear_cmds else None,
        "mean_linear_cmd_mps": sum(linear_cmds) / len(linear_cmds) if linear_cmds else None,
        "max_abs_angular_cmd_radps": max(abs(x) for x in angular_cmds) if angular_cmds else None,
        "status_counts": statuses,
        "speed_zone_counts": zone_counts,
        "target_speed_counts": speeds,
        "reached_goal": reached_goal,
        "stopped_by_tracking_error": stopped_by_tracking_error
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--exp3_dir",
        default="outputs/exp3_path_centered_corridor"
    )

    parser.add_argument(
        "--out_dir",
        default="paper_results_exp3"
    )

    args = parser.parse_args()

    exp3_dir = Path(args.exp3_dir)
    out_dir = Path(args.out_dir)

    out_fig = out_dir / "figures"
    out_tables = out_dir / "tables"
    out_logs = out_dir / "logs"
    out_configs = out_dir / "configs"

    out_fig.mkdir(parents=True, exist_ok=True)
    out_tables.mkdir(parents=True, exist_ok=True)
    out_logs.mkdir(parents=True, exist_ok=True)
    out_configs.mkdir(parents=True, exist_ok=True)

    result_json = exp3_dir / "exp3_path_centered_corridor_result.json"
    cost_sweep_csv = exp3_dir / "exp3_cost_sweep.csv"
    selected_yaml = exp3_dir / "selected_path_with_speed.yaml"
    execution_log = exp3_dir / "fixed_path_execution_log.csv"

    result = {}
    if result_json.exists():
        result = json.load(open(result_json, "r"))

    selected_path = {}
    if selected_yaml.exists():
        selected_path = yaml.safe_load(open(selected_yaml, "r"))

    exec_summary = summarize_execution_log(execution_log)

    # 复制图像
    safe_copy(
        exp3_dir / "exp3_path_centered_corridor_comparison.png",
        out_fig / "fig_exp3_path_centered_corridor_comparison.png"
    )

    safe_copy(
        exp3_dir / "detour_soft_costmap.png",
        out_fig / "fig_exp3_detour_soft_costmap.png"
    )

    safe_copy(
        exp3_dir / "interaction_soft_costmap.png",
        out_fig / "fig_exp3_interaction_soft_costmap.png"
    )

    # 复制表格和日志
    safe_copy(cost_sweep_csv, out_tables / "exp3_cost_sweep.csv")
    safe_copy(execution_log, out_logs / "fixed_path_execution_log.csv")
    safe_copy(result_json, out_configs / "exp3_path_centered_corridor_result.json")
    safe_copy(selected_yaml, out_configs / "selected_path_with_speed.yaml")

    # 汇总 CSV
    planning = result.get("planning", {})
    decision = result.get("decision", {})
    params = result.get("parameters", {})

    summary_csv = out_tables / "exp3_summary.csv"

    with open(summary_csv, "w", newline="") as f:
        fieldnames = [
            "selected_strategy",
            "selected_reason",
            "detour_total_cost",
            "interaction_total_cost",
            "interaction_cost",
            "interaction_path_length_m",
            "interaction_crosses_movable",
            "interaction_movable_hit_count",
            "normal_desired_clearance",
            "interaction_desired_clearance",
            "normal_speed",
            "interaction_speed",
            "num_waypoints",
            "execution_reached_goal",
            "execution_stopped_by_tracking_error",
            "execution_duration_s",
            "max_tracking_error_m",
            "mean_tracking_error_m",
            "max_linear_cmd_mps",
            "mean_linear_cmd_mps",
            "max_abs_angular_cmd_radps"
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        writer.writerow({
            "selected_strategy": decision.get("selected_strategy"),
            "selected_reason": decision.get("selected_reason"),
            "detour_total_cost": decision.get("detour_total_cost"),
            "interaction_total_cost": decision.get("interaction_total_cost"),
            "interaction_cost": decision.get("interaction_cost"),
            "interaction_path_length_m": planning.get("interaction_smooth_length_m"),
            "interaction_crosses_movable": planning.get("interaction_crosses_movable"),
            "interaction_movable_hit_count": planning.get("interaction_movable_hit_count"),
            "normal_desired_clearance": params.get("normal_desired_clearance"),
            "interaction_desired_clearance": params.get("interaction_desired_clearance"),
            "normal_speed": params.get("normal_speed"),
            "interaction_speed": params.get("interaction_speed"),
            "num_waypoints": selected_path.get("num_waypoints"),
            "execution_reached_goal": exec_summary.get("reached_goal"),
            "execution_stopped_by_tracking_error": exec_summary.get("stopped_by_tracking_error"),
            "execution_duration_s": exec_summary.get("duration_s"),
            "max_tracking_error_m": exec_summary.get("max_tracking_error_m"),
            "mean_tracking_error_m": exec_summary.get("mean_tracking_error_m"),
            "max_linear_cmd_mps": exec_summary.get("max_linear_cmd_mps"),
            "mean_linear_cmd_mps": exec_summary.get("mean_linear_cmd_mps"),
            "max_abs_angular_cmd_radps": exec_summary.get("max_abs_angular_cmd_radps")
        })

    # README
    readme = out_dir / "README_exp3_results.md"

    with open(readme, "w") as f:
        f.write("# Experiment 3 Results: Path-centered Corridor Soft-constrained Interactive Navigation\n\n")

        f.write("## Method\n\n")
        f.write("Experiment 3 uses clearance-aware weighted A*, cost-aware shortcut, constrained gradient smoothing, and a path-centered safety corridor. ")
        f.write("The selected trajectory is generated offline and executed by a fixed path follower without online replanning.\n\n")

        f.write("## Key Planning Result\n\n")
        f.write(f"- Selected strategy: `{decision.get('selected_strategy')}`\n")
        f.write(f"- Selected reason: `{decision.get('selected_reason')}`\n")
        f.write(f"- Detour total cost: `{decision.get('detour_total_cost')}`\n")
        f.write(f"- Interaction total cost: `{decision.get('interaction_total_cost')}`\n")
        f.write(f"- Interaction cost: `{decision.get('interaction_cost')}`\n")
        f.write(f"- Interaction crosses movable: `{planning.get('interaction_crosses_movable')}`\n")
        f.write(f"- Interaction movable hit count: `{planning.get('interaction_movable_hit_count')}`\n\n")

        f.write("## Execution Result\n\n")
        f.write(f"- Reached goal: `{exec_summary.get('reached_goal')}`\n")
        f.write(f"- Stopped by tracking error: `{exec_summary.get('stopped_by_tracking_error')}`\n")
        f.write(f"- Execution duration: `{exec_summary.get('duration_s')}` seconds\n")
        f.write(f"- Max tracking error: `{exec_summary.get('max_tracking_error_m')}` m\n")
        f.write(f"- Mean tracking error: `{exec_summary.get('mean_tracking_error_m')}` m\n")
        f.write(f"- Max linear command: `{exec_summary.get('max_linear_cmd_mps')}` m/s\n")
        f.write(f"- Mean linear command: `{exec_summary.get('mean_linear_cmd_mps')}` m/s\n\n")

        f.write("## Exported Files\n\n")
        f.write("- `figures/fig_exp3_path_centered_corridor_comparison.png`\n")
        f.write("- `figures/fig_exp3_detour_soft_costmap.png`\n")
        f.write("- `figures/fig_exp3_interaction_soft_costmap.png`\n")
        f.write("- `tables/exp3_summary.csv`\n")
        f.write("- `tables/exp3_cost_sweep.csv`\n")
        f.write("- `logs/fixed_path_execution_log.csv`\n")
        f.write("- `configs/selected_path_with_speed.yaml`\n")
        f.write("- `configs/exp3_path_centered_corridor_result.json`\n\n")

        f.write("## Important Execution Policy\n\n")
        f.write("The robot follows the offline selected path only. The follower does not call `move_base`, does not run a global planner, and does not perform online replanning. If the tracking error becomes too large, the robot stops and reports an error.\n")

    print("")
    print("Done.")
    print("Exported Exp3 paper results to:", out_dir)
    print("")
    print("Summary:")
    print(json.dumps(exec_summary, indent=2))
    print("")
    print("Check:")
    print("  tree paper_results_exp3 -L 3")
    print("  cat paper_results_exp3/tables/exp3_summary.csv")
    print("  cat paper_results_exp3/README_exp3_results.md")


if __name__ == "__main__":
    main()
