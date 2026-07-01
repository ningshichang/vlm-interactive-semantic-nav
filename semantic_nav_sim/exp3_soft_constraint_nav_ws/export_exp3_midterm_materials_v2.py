#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
export_exp3_midterm_materials_v2.py

用途：
  整理实验三中期答辩 PPT 材料。

适配当前目录：
  cost=5  规划结果：
    outputs/exp3_path_centered_corridor_cost5_interaction_success/

  cost=15 规划结果：
    outputs/exp3_path_centered_corridor_cost15_detour/

  Gazebo 执行轨迹图：
    outputs/exp3_path_centered_corridor/
"""

import csv
import json
import shutil
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def safe_copy(src, dst):
    src = Path(src)
    dst = Path(dst)

    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print("[COPY]", src, "->", dst)
        return True
    else:
        print("[WARN] missing:", src)
        return False


def load_json(path):
    path = Path(path)
    if path.exists():
        return json.load(open(path, "r"))
    return None


def export_run(run_name, planning_dir, trajectory_png, out_dir):
    out_fig = out_dir / "figures"
    out_logs = out_dir / "logs"
    out_configs = out_dir / "configs"

    result_json = planning_dir / "exp3_path_centered_corridor_result.json"
    result = load_json(result_json)

    safe_copy(
        planning_dir / "exp3_path_centered_corridor_comparison.png",
        out_fig / f"fig_exp3_planning_comparison_{run_name}.png"
    )

    safe_copy(
        trajectory_png,
        out_fig / f"fig_exp3_execution_trajectory_{run_name}.png"
    )

    safe_copy(
        planning_dir / "detour_soft_costmap.png",
        out_fig / f"fig_exp3_detour_soft_costmap_{run_name}.png"
    )

    safe_copy(
        planning_dir / "interaction_soft_costmap.png",
        out_fig / f"fig_exp3_interaction_soft_costmap_{run_name}.png"
    )

    safe_copy(
        planning_dir / "selected_path_with_speed.yaml",
        out_configs / f"selected_path_with_speed_{run_name}.yaml"
    )

    for log in sorted(planning_dir.glob("fixed_path_execution_log*.csv")):
        safe_copy(log, out_logs / f"{run_name}_{log.name}")

    row = {
        "run_name": run_name,
        "planning_dir": str(planning_dir),
        "trajectory_png": str(trajectory_png),
        "selected_strategy": None,
        "selected_reason": None,
        "detour_total_cost": None,
        "interaction_path_length_m": None,
        "interaction_cost": None,
        "interaction_total_cost": None,
    }

    if result is not None:
        row["selected_strategy"] = result.get("selected_strategy")
        row["selected_reason"] = result.get("selected_reason")
        row["detour_total_cost"] = result.get("detour_total_cost")
        row["interaction_path_length_m"] = result.get("interaction_path_length_m")
        row["interaction_cost"] = result.get("interaction_cost")
        row["interaction_total_cost"] = result.get("interaction_total_cost")

    return row


def make_cost_sweep_plot(csv_path, out_png):
    csv_path = Path(csv_path)

    if not csv_path.exists():
        print("[WARN] missing cost sweep csv:", csv_path)
        return

    df = pd.read_csv(csv_path)

    plt.figure(figsize=(9.5, 5.2), dpi=240)

    plt.plot(
        df["interaction_cost"],
        df["detour_total_cost"],
        marker="o",
        linewidth=2.2,
        label="Detour total cost"
    )

    plt.plot(
        df["interaction_cost"],
        df["interaction_total_cost"],
        marker="s",
        linewidth=2.2,
        label="Interaction total cost"
    )

    for _, row in df.iterrows():
        x = row["interaction_cost"]
        y = min(row["detour_total_cost"], row["interaction_total_cost"])
        strategy = str(row["selected_strategy"])
        plt.text(x, y - 0.65, strategy, ha="center", va="top", fontsize=8)

    plt.xlabel("Interaction cost", fontsize=11)
    plt.ylabel("Total cost", fontsize=11)
    plt.title("Soft-constraint decision under different interaction costs", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(fontsize=9)
    plt.tight_layout()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close()

    print("[SAVE]", out_png)


def main():
    out_dir = Path("../ppt_midterm_materials/exp3")
    out_fig = out_dir / "figures"
    out_tables = out_dir / "tables"
    out_logs = out_dir / "logs"
    out_configs = out_dir / "configs"

    out_fig.mkdir(parents=True, exist_ok=True)
    out_tables.mkdir(parents=True, exist_ok=True)
    out_logs.mkdir(parents=True, exist_ok=True)
    out_configs.mkdir(parents=True, exist_ok=True)

    cost5_dir = Path("outputs/exp3_path_centered_corridor_cost5_interaction_success")
    cost15_dir = Path("outputs/exp3_path_centered_corridor_cost15_detour")
    current_dir = Path("outputs/exp3_path_centered_corridor")

    cost5_traj = current_dir / "exp3_navigation_trajectory_clean_cost5_interaction.png"
    cost15_traj = current_dir / "exp3_navigation_trajectory_clean_cost15_detour.png"

    rows = []

    rows.append(export_run(
        "cost5_interaction",
        cost5_dir,
        cost5_traj,
        out_dir
    ))

    rows.append(export_run(
        "cost15_detour",
        cost15_dir,
        cost15_traj,
        out_dir
    ))

    # summary csv
    summary_csv = out_tables / "exp3_strategy_summary_for_ppt.csv"

    with open(summary_csv, "w", newline="") as f:
        fieldnames = [
            "run_name",
            "planning_dir",
            "trajectory_png",
            "selected_strategy",
            "selected_reason",
            "detour_total_cost",
            "interaction_path_length_m",
            "interaction_cost",
            "interaction_total_cost",
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)

    print("[SAVE]", summary_csv)

    # cost sweep
    sweep_src = cost5_dir / "exp3_cost_sweep.csv"
    if not sweep_src.exists():
        sweep_src = current_dir / "exp3_cost_sweep.csv"

    safe_copy(
        sweep_src,
        out_tables / "exp3_cost_sweep_for_ppt.csv"
    )

    make_cost_sweep_plot(
        sweep_src,
        out_fig / "fig_exp3_cost_sweep_hd.png"
    )

    # copy result json
    safe_copy(
        cost5_dir / "exp3_path_centered_corridor_result.json",
        out_dir / "exp3_result_cost5_interaction.json"
    )

    safe_copy(
        cost15_dir / "exp3_path_centered_corridor_result.json",
        out_dir / "exp3_result_cost15_detour.json"
    )

    # README
    readme = out_dir / "README_exp3_for_ppt.md"

    with open(readme, "w") as f:
        f.write("# 实验三：软约束交互导航与 Gazebo 执行验证\n\n")

        f.write("## 实验目的\n\n")
        f.write("实验三用于验证系统能否在 movable affordance 的基础上，根据交互代价和绕行代价进行导航策略选择。与实验二直接把 movable 区域设为可通行不同，实验三进一步引入软约束代价，使机器人可以在“绕行”和“交互通过”之间进行选择。\n\n")

        f.write("## 方法概述\n\n")
        f.write("系统分别生成 detour path 和 interaction path。detour path 表示机器人绕开可移动物体，interaction path 表示机器人穿过可移动区域并执行交互。系统比较两条路径的总代价，其中 interaction path 的总代价由路径长度和交互代价共同组成。\n\n")

        f.write("## 核心决策公式\n\n")
        f.write("detour_total_cost = detour_path_length\n\n")
        f.write("interaction_total_cost = interaction_path_length + interaction_cost\n\n")
        f.write("当 interaction_total_cost < detour_total_cost 时，选择 interaction；否则选择 detour。\n\n")

        f.write("## 实验结果\n\n")
        f.write("当 interaction cost = 5 时，系统选择 interaction；当 interaction cost = 15 时，系统选择 detour。结果说明系统不是固定选择穿过或绕行，而是能够根据交互代价动态切换策略。\n\n")

        f.write("## Gazebo 执行验证\n\n")
        f.write("系统使用 Fetch 机器人在 Gazebo 中进行固定路径跟踪验证。执行轨迹图中，蓝色表示规划路径，红色表示机器人实际执行轨迹。结果表明规划路径可以被机器人实际跟踪执行。\n")

    print("[SAVE]", readme)

    print("")
    print("Done.")
    print("Exported to:", out_dir)
    print("")
    print("Check:")
    print("  tree ../ppt_midterm_materials/exp3 -L 3")
    print("  cat ../ppt_midterm_materials/exp3/tables/exp3_strategy_summary_for_ppt.csv")
    print("  cat ../ppt_midterm_materials/exp3/tables/exp3_cost_sweep_for_ppt.csv")


if __name__ == "__main__":
    main()
