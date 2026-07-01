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


def create_scene():
    h, w = 140, 200
    costmap = np.zeros((h, w), dtype=np.uint8)

    # 房间边界
    add_rect(costmap, 0, 0, w - 1, 3, OBSTACLE)
    add_rect(costmap, 0, h - 4, w - 1, h - 1, OBSTACLE)
    add_rect(costmap, 0, 0, 3, h - 1, OBSTACLE)
    add_rect(costmap, w - 4, 0, w - 1, h - 1, OBSTACLE)

    # 中间不可移动障碍物，留出通道
    add_rect(costmap, 95, 4, 105, 60, OBSTACLE)
    add_rect(costmap, 95, 80, 105, 135, OBSTACLE)

    # 通道里放一个可移动障碍物
    add_rect(costmap, 94, 61, 106, 79, MOVABLE)

    # 其他家具
    add_rect(costmap, 130, 25, 160, 45, OBSTACLE)
    add_rect(costmap, 35, 100, 70, 120, OBSTACLE)
    add_rect(costmap, 145, 90, 158, 104, MOVABLE)

    occ = np.zeros_like(costmap)
    occ[costmap > 0] = 1

    start = (20, 70)
    goal = (180, 70)

    return occ, costmap, start, goal


def cell_cost(v):
    if v >= OBSTACLE:
        return np.inf
    if v >= MOVABLE:
        return 10.0
    return 1.0


def heuristic(a, b):
    return np.hypot(a[0] - b[0], a[1] - b[1])


def astar(costmap, start, goal):
    h, w = costmap.shape
    open_set = []
    heapq.heappush(open_set, (0.0, start))

    came_from = {}
    g_score = {start: 0.0}
    visited = set()

    neighbors = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.414), (-1, 1, 1.414),
        (1, -1, 1.414), (1, 1, 1.414)
    ]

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

            extra = cell_cost(costmap[ny, nx])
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


def save_map(costmap, path, start, goal, filename, title):
    img = np.ones_like(costmap, dtype=float)
    img[costmap == MOVABLE] = 0.55
    img[costmap == OBSTACLE] = 0.0

    plt.figure(figsize=(8, 6))
    plt.imshow(img, cmap="gray", origin="upper")

    if path is not None:
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        plt.plot(xs, ys, linewidth=2)

    plt.scatter([start[0]], [start[1]], marker="o", s=80)
    plt.scatter([goal[0]], [goal[1]], marker="*", s=120)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()


def main():
    os.makedirs("outputs", exist_ok=True)

    occ, semantic_costmap, start, goal = create_scene()

    path = astar(semantic_costmap, start, goal)

    if path is None:
        print("规划失败：没有找到路径")
    else:
        movable_cells = sum(
            1 for x, y in path
            if semantic_costmap[y, x] >= MOVABLE and semantic_costmap[y, x] < OBSTACLE
        )
        print("规划成功")
        print("路径长度:", len(path))
        print("经过可移动障碍物栅格数量:", movable_cells)

    occ_show = np.zeros_like(semantic_costmap)
    occ_show[occ == 1] = OBSTACLE

    save_map(
        occ_show,
        None,
        start,
        goal,
        "outputs/occupancy_map.png",
        "Geometric Occupancy Map"
    )

    save_map(
        semantic_costmap,
        None,
        start,
        goal,
        "outputs/semantic_costmap.png",
        "Semantic Costmap"
    )

    save_map(
        semantic_costmap,
        path,
        start,
        goal,
        "outputs/planned_path.png",
        "A* Path on Semantic Costmap"
    )

    print("已保存:")
    print("outputs/occupancy_map.png")
    print("outputs/semantic_costmap.png")
    print("outputs/planned_path.png")


if __name__ == "__main__":
    main()
