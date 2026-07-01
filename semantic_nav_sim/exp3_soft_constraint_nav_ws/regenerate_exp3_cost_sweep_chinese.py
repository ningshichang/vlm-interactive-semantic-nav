#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
regenerate_exp3_cost_sweep_chinese.py

用途：
  将实验三 cost sweep 结果重新生成为中文 PPT 图表。

输入：
  ../ppt_midterm_materials/exp3/tables/exp3_cost_sweep_for_ppt.csv

输出：
  ../ppt_midterm_materials/exp3/figures/fig_exp3_cost_sweep_chinese_hd.png
  ../ppt_midterm_materials/exp3/tables/exp3_cost_sweep_chinese_for_ppt.csv
  ../ppt_midterm_materials/exp3/tables/exp3_key_decision_chinese_for_ppt.csv
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager, rcParams


def setup_chinese_font():
    font_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]

    for fp in font_candidates:
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            font_name = font_manager.FontProperties(fname=fp).get_name()
            rcParams["font.family"] = font_name
            rcParams["axes.unicode_minus"] = False
            print("使用中文字体:", font_name)
            return

    print("[WARN] 未找到中文字体，如果图中文字显示为方框，请安装 fonts-noto-cjk。")
    rcParams["axes.unicode_minus"] = False


def main():
    setup_chinese_font()

    in_csv = Path("../ppt_midterm_materials/exp3/tables/exp3_cost_sweep_for_ppt.csv")
    out_fig = Path("../ppt_midterm_materials/exp3/figures/fig_exp3_cost_sweep_chinese_hd.png")
    out_csv = Path("../ppt_midterm_materials/exp3/tables/exp3_cost_sweep_chinese_for_ppt.csv")
    out_key_csv = Path("../ppt_midterm_materials/exp3/tables/exp3_key_decision_chinese_for_ppt.csv")

    if not in_csv.exists():
        raise FileNotFoundError(f"找不到输入表格: {in_csv}")

    df = pd.read_csv(in_csv)

    strategy_map = {
        "interaction": "交互",
        "detour": "绕行",
    }

    # 生成中文表格
    df_cn = df.copy()
    df_cn["selected_strategy"] = df_cn["selected_strategy"].map(strategy_map).fillna(df_cn["selected_strategy"])

    df_cn = df_cn.rename(columns={
        "interaction_cost": "交互代价",
        "detour_total_cost": "绕行总代价",
        "interaction_path_length_m": "交互路径长度/m",
        "interaction_total_cost": "交互总代价",
        "selected_strategy": "选择策略",
    })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_cn.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # 生成只用于 PPT 的关键对比表：cost=5 和 cost=15
    key_df = df_cn[df_cn["交互代价"].isin([5.0, 15.0])].copy()
    key_df.to_csv(out_key_csv, index=False, encoding="utf-8-sig")

    # 生成中文图
    out_fig.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5.6), dpi=260)

    plt.plot(
        df["interaction_cost"],
        df["detour_total_cost"],
        marker="o",
        linewidth=2.4,
        markersize=6,
        label="绕行总代价"
    )

    plt.plot(
        df["interaction_cost"],
        df["interaction_total_cost"],
        marker="s",
        linewidth=2.4,
        markersize=6,
        label="交互总代价"
    )

    # 策略标注：全部中文
    for _, row in df.iterrows():
        x = row["interaction_cost"]
        strategy = strategy_map.get(str(row["selected_strategy"]), str(row["selected_strategy"]))

        if strategy == "交互":
            y = row["interaction_total_cost"]
            offset = -0.75
        else:
            y = row["detour_total_cost"]
            offset = -0.75

        plt.text(
            x,
            y + offset,
            strategy,
            ha="center",
            va="top",
            fontsize=9
        )

    # 标出策略切换阈值
    detour_cost = float(df["detour_total_cost"].iloc[0])
    interaction_path_len = float(df["interaction_path_length_m"].iloc[0])
    threshold = detour_cost - interaction_path_len

    plt.axvline(
        threshold,
        linestyle="--",
        linewidth=1.6,
        alpha=0.75,
        label=f"策略切换阈值≈{threshold:.2f}"
    )

    plt.xlabel("交互代价", fontsize=13)
    plt.ylabel("总代价", fontsize=13)
    plt.title("当前导航任务下不同交互代价的策略选择", fontsize=15)

    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(fontsize=11, loc="upper left")
    plt.tight_layout()

    plt.savefig(out_fig)
    plt.close()

    print("已生成中文 cost sweep 图:")
    print(" ", out_fig)
    print("已生成中文完整表格:")
    print(" ", out_csv)
    print("已生成中文关键对比表:")
    print(" ", out_key_csv)


if __name__ == "__main__":
    main()
