# 实验三：软约束交互导航与 Gazebo 执行验证

## 实验目的

实验三用于验证系统能否在 movable affordance 的基础上，根据交互代价和绕行代价进行导航策略选择。与实验二直接把 movable 区域设为可通行不同，实验三进一步引入软约束代价，使机器人可以在“绕行”和“交互通过”之间进行选择。

## 方法概述

系统分别生成 detour path 和 interaction path。detour path 表示机器人绕开可移动物体，interaction path 表示机器人穿过可移动区域并执行交互。系统比较两条路径的总代价，其中 interaction path 的总代价由路径长度和交互代价共同组成。

## 核心决策公式

detour_total_cost = detour_path_length

interaction_total_cost = interaction_path_length + interaction_cost

当 interaction_total_cost < detour_total_cost 时，选择 interaction；否则选择 detour。

## 实验结果

当 interaction cost = 5 时，系统选择 interaction；当 interaction cost = 15 时，系统选择 detour。结果说明系统不是固定选择穿过或绕行，而是能够根据交互代价动态切换策略。

## Gazebo 执行验证

系统使用 Fetch 机器人在 Gazebo 中进行固定路径跟踪验证。执行轨迹图中，蓝色表示规划路径，红色表示机器人实际执行轨迹。结果表明规划路径可以被机器人实际跟踪执行。
