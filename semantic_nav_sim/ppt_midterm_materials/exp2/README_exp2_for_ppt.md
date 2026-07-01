# 实验二：Movable Affordance 标注与路径规划

## 实验目的

实验二用于验证语义地图中的物体 affordance 标签是否能够影响二维路径规划结果。系统首先在实验一构建的开放词汇二维语义地图中检索 soccer ball 区域，然后根据人工配置文件将该区域标记为 movable。

## 方法概述

系统构建两种 A* 规划地图：baseline 地图仍将 soccer ball 区域视为普通障碍物；movable-affordance 地图将 soccer ball 区域视为可通行区域。通过比较两条路径，可以观察 movable affordance 对路径规划的影响。

## 结果说明

- Movable object: `soccer_ball`
- Query: `soccer ball`
- Affordance: `movable`
- Object cells: `180`
- Movable cells after inflation: `656`
- Baseline path length: `22.379646455628258` m
- Movable-affordance path length: `11.69177848998411` m
- Baseline crosses movable: `False`
- Affordance path crosses movable: `True`

## PPT 建议表达

实验二在实验一的二维开放词汇语义地图基础上，为 soccer ball 手动赋予 movable affordance 标签。结果表明，baseline A* 会绕开 soccer ball 区域，而 movable-affordance A* 可以穿过该区域并得到更短路径。这说明 affordance 标签可以改变语义地图中的可通行性表达，并进一步影响路径规划结果。
