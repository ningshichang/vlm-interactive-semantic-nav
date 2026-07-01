import os
import heapq
import numpy as np
import matplotlib.pyplot as plt

FREE = 0
MOVABLE = 180
OBSTACLE = 254


def add_rect(m, x1, y1, x2, y2, value):
    h, w = m.shape
    x1, x2 = sorted([max(0, min(w - 1, x1)), max(0, min(w - 1, x2))])
    y1, y2 = sorted([max(0, min(h - 1, y1)), max(0, min(h - 1, y2))])
    m[y1:y2 + 1, x1:x2 + 1] = value


def create_blocked_scene():
    """
    构造一个必须经过 movable object 才能到达目标的场景。

    左侧 start，右侧 goal。
    中间是一道竖直障碍墙。
    这道墙中间不是固定墙，而是一个可移动物体。
    普通 occupancy map 会把它当障碍，因此无路可走。
    semantic costmap 会把它当高代价区域，因此可以规划通过。
    """

    h, w = 140, 200
    semantic = np.zeros((h, w), dtype=np.uint8)

    # 房间边界
    add_rect(semantic, 0, 0, w - 1, 3, OBSTACLE)
    add_rect(semantic, 0, h - 4, w - 1, h - 1, OBSTACLE)
    add_rect(semantic, 0, 0, 3, h - 1, OBSTACLE)
    add_rect(semantic, w - 4, 0, w - 1, h - 1, OBSTACLE)

    # 中间不可移动障碍物，上下两段
    add_rect(semantic, 95, 4, 105, 60, OBSTACLE)
    add_rect(semantic, 95, 80, 105, 135, OBSTACLE)

    # 中间唯一通道被可移动物体挡住
    add_rect(semantic, 94, 61, 106, 79, MOVABLE)

    # 其他不可移动家具
    add_rect(semantic, 130, 25, 160, 45, OBSTACLE)
    add_rect(semantic, 35, 100, 70, 120, OBSTACLE)

    start = (20, 70)
    goal = (180, 70)

    # 普通 occupancy map：把 movable 也当作 obstacle
    occupancy_as_costmap = np.zeros_like(semantic)
    occupancy_as_costmap[semantic > 0] = OBSTACLE

    return occupancy_as_costmap, semantic, start, goal


def cell_cost(v, use_semantic=True):
    if v >= OBSTACLE:
        return np.inf

    if use_semantic and v >= MOVABLE:
        return 10.0

    return 1.0


def heuristic(a, b):
    return np.hypot(a[0] - b[0], a[1] - b[1])


def astar(costmap, start, goal, use_semantic=True):
    h, w = costmap.shape

    if costmap[start[1], start[0]] >= OBSTACLE:
        return None

    if costmap[goal[1], goal[0]] >= OBSTACLE:
        return None

    neighbors = [
        (-1, 0, 1.0), (1, 0, 1.0),
        (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.414), (-1, 1, 1.414),
        (1, -1, 1.414), (1, 1, 1.414)
    ]

    open_set = []
    heapq.heappush(open_set, (0.0, start))

    came_from = {}
    g_score = {start: 0.0}
    visited = set()

    while open_set:
        _, cur = heapq.heappop(open_set)

        if cur in visited:
            continue
        visited.add(cur)

        if cur == goal:
            path = [cur]
            while cur in came_from:
                cur = came_from[cur]
                path.append(cur)
            path.reverse()
            return path

        cx, cy = cur

        for dx, dy, move_cost in neighbors:
            nx, ny = cx + dx, cy + dy

            if not (0 <= nx < w and 0 <= ny < h):
                continue

            extra = cell_cost(costmap[ny, nx], use_semantic=use_semantic)

            if np.isinf(extra):
                continue

            ng = g_score[cur] + move_cost * extra
            nb = (nx, ny)

            if ng < g_score.get(nb, np.inf):
                came_from[nb] = cur
                g_score[nb] = ng
                f = ng + heuristic(nb, goal)
                heapq.heappush(open_set, (f, nb))

    return None


def analyze_path(costmap, path):
    if path is None:
        return {
            "success": False,
            "path_length": None,
            "movable_cells": None
        }

    movable_cells = 0
    for x, y in path:
        if MOVABLE <= costmap[y, x] < OBSTACLE:
            movable_cells += 1

    return {
        "success": True,
        "path_length": len(path),
        "movable_cells": movable_cells
    }


def map_to_image(costmap):
    img = np.ones_like(costmap, dtype=float)
    img[costmap == MOVABLE] = 0.55
    img[costmap == OBSTACLE] = 0.0
    return img


def draw_single_result(costmap, path, start, goal, title, save_path):
    img = map_to_image(costmap)

    plt.figure(figsize=(8, 6))
    plt.imshow(img, cmap="gray", origin="upper")

    if path is not None:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        plt.plot(xs, ys, linewidth=2, label="path")
    else:
        plt.text(
            75, 70,
            "No path",
            fontsize=18,
            bbox=dict(facecolor="white", alpha=0.8)
        )

    plt.scatter([start[0]], [start[1]], marker="o", s=80, label="start")
    plt.scatter([goal[0]], [goal[1]], marker="*", s=140, label="goal")
    plt.title(title)
    plt.axis("off")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def draw_compare_result(occ_map, occ_path, semantic_map, semantic_path, start, goal, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    panels = [
        (axes[0], occ_map, occ_path, "Baseline: Occupancy Map"),
        (axes[1], semantic_map, semantic_path, "Ours: Semantic Costmap"),
    ]

    for ax, costmap, path, title in panels:
        img = map_to_image(costmap)
        ax.imshow(img, cmap="gray", origin="upper")

        if path is not None:
            xs = [p[0] for p in path]
            ys = [p[1] for p in path]
            ax.plot(xs, ys, linewidth=2)
        else:
            ax.text(
                75, 70,
                "No path",
                fontsize=18,
                bbox=dict(facecolor="white", alpha=0.8)
            )

        ax.scatter([start[0]], [start[1]], marker="o", s=80)
        ax.scatter([goal[0]], [goal[1]], marker="*", s=140)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def main():
    os.makedirs("outputs", exist_ok=True)

    occ_map, semantic_map, start, goal = create_blocked_scene()

    print("Running baseline planner on occupancy map...")
    occ_path = astar(occ_map, start, goal, use_semantic=False)
    occ_result = analyze_path(occ_map, occ_path)

    print("Running planner on semantic costmap...")
    semantic_path = astar(semantic_map, start, goal, use_semantic=True)
    semantic_result = analyze_path(semantic_map, semantic_path)

    print("\nBaseline occupancy result:")
    print(occ_result)

    print("\nSemantic costmap result:")
    print(semantic_result)

    draw_single_result(
        occ_map,
        occ_path,
        start,
        goal,
        "Baseline: Occupancy Map",
        "outputs/baseline_occupancy_path.png"
    )

    draw_single_result(
        semantic_map,
        semantic_path,
        start,
        goal,
        "Ours: Semantic Costmap",
        "outputs/semantic_costmap_path.png"
    )

    draw_compare_result(
        occ_map,
        occ_path,
        semantic_map,
        semantic_path,
        start,
        goal,
        "outputs/compare_occupancy_vs_semantic.png"
    )

    print("\nSaved:")
    print("outputs/baseline_occupancy_path.png")
    print("outputs/semantic_costmap_path.png")
    print("outputs/compare_occupancy_vs_semantic.png")


if __name__ == "__main__":
    main()
