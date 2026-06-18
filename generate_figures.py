# -*- coding: utf-8 -*-
"""Генерация рисунков и замеры времени для курсовой работы."""
import time
import random
from math import inf
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from shortest_path import (build_full_matrix, knn_graph, dijkstra,
                           bellman_ford, floyd_warshall, fw_path)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "figure.dpi": 150,
})
BLUE = "#1f4e79"
RED = "#c0392b"
GREY = "#9aa3ad"
LIGHT = "#dfe6ee"

# ---------------------------------------------------------------------------
# Рис. A. Слоистый граф контрольного примера (рис. 2)
# ---------------------------------------------------------------------------
def fig_stage():
    pos = {
        "0": (0, 1.5),
        "1": (1.6, 3.0), "2": (1.6, 1.5), "3": (1.6, 0.0),
        "4": (3.2, 2.5), "5": (3.2, 1.5), "3'": (3.2, 0.3),
        "6": (4.8, 1.5),
    }
    edges = [
        ("0", "1", 3), ("0", "2", 5), ("0", "3", 4),
        ("1", "4", 4), ("1", "5", 5),
        ("2", "4", 4), ("2", "5", 3),
        ("3", "4", 5), ("3", "5", 5), ("3", "3'", 0),
        ("4", "6", 4), ("5", "6", 3), ("3'", "6", 3),
    ]
    optimal = {("0", "3"), ("3", "3'"), ("3'", "6")}
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    # стадии
    for x, lab in [(0, "Исток"), (1.6, "Стадия I"), (3.2, "Стадия II"), (4.8, "Стадия III")]:
        ax.text(x, 3.7, lab, ha="center", fontsize=10, color=GREY)
    for u, v, w in edges:
        x1, y1 = pos[u]; x2, y2 = pos[v]
        on = (u, v) in optimal
        arr = FancyArrowPatch((x1, y1), (x2, y2),
                              arrowstyle="-|>", mutation_scale=14,
                              shrinkA=16, shrinkB=16,
                              color=RED if on else GREY,
                              lw=2.4 if on else 1.2, zorder=1)
        ax.add_patch(arr)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.12, str(w), ha="center", fontsize=10,
                color=RED if on else "#333", fontweight="bold" if on else "normal")
    for lab, (x, y) in pos.items():
        opt_node = lab in {"0", "3", "3'", "6"}
        c = plt.Circle((x, y), 0.26, color=RED if opt_node else BLUE,
                       ec="white", lw=1.5, zorder=2)
        ax.add_patch(c)
        ax.text(x, y, lab, ha="center", va="center", color="white",
                fontsize=11, fontweight="bold", zorder=3)
    ax.set_xlim(-0.6, 5.4); ax.set_ylim(-0.6, 4.0)
    ax.axis("off")
    ax.set_title("Слоистый граф контрольного примера и оптимальный путь 0→3→6 (L = 7)")
    plt.tight_layout()
    plt.savefig("fig_stage.png", bbox_inches="tight")
    plt.close()
    print("fig_stage.png готов")


# ---------------------------------------------------------------------------
# Рис. B. Сеть 25 городов (MDS-раскладка) + кратчайший путь 05→25
# ---------------------------------------------------------------------------
def classical_mds(D):
    n = len(D)
    D2 = np.array(D) ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    vals, vecs = np.linalg.eigh(B)
    idx = np.argsort(vals)[::-1][:2]
    L = np.diag(np.sqrt(np.maximum(vals[idx], 0)))
    return vecs[:, idx] @ L


def fig_network():
    D, n = build_full_matrix()
    coords = classical_mds(D)
    # ориентируем «как карту»: восток — направо
    if coords[16, 0] < coords[4, 0]:
        coords[:, 0] *= -1
    adj, M = knn_graph(D, n, 4)
    src, dst = 4, 24
    _, _ = dijkstra(adj, n, src, dst)
    fwm, fnx = floyd_warshall(M, n)
    path = fw_path(fnx, src, dst)
    path_edges = set(zip(path, path[1:])) | set(zip(path[1:], path))

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    drawn = set()
    for u in range(n):
        for v, w in adj[u]:
            if (u, v) in drawn or (v, u) in drawn:
                continue
            drawn.add((u, v))
            on = (u, v) in path_edges
            ax.plot([coords[u, 0], coords[v, 0]], [coords[u, 1], coords[v, 1]],
                    color=RED if on else LIGHT, lw=3.0 if on else 1.0, zorder=1 if not on else 2)
    for i in range(n):
        term = i in (src, dst)
        ax.scatter(coords[i, 0], coords[i, 1], s=320 if term else 200,
                   color=RED if term else BLUE, edgecolors="white", lw=1.5, zorder=3)
        ax.text(coords[i, 0], coords[i, 1], f"{i+1}", ha="center", va="center",
                color="white", fontsize=8.5, fontweight="bold", zorder=4)
    ax.set_title("Сеть 25 городов (k = 4 ближайших соседа).\n"
                 "Красным — кратчайший путь 05→25, L = 591")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig("fig_network.png", bbox_inches="tight")
    plt.close()
    print("fig_network.png готов")


# ---------------------------------------------------------------------------
# Рис. C. Эмпирическое время работы алгоритмов от размера графа
# ---------------------------------------------------------------------------
def random_graph(n, deg, seed=0):
    rnd = random.Random(seed)
    adj = [[] for _ in range(n)]
    M = [[inf] * n for _ in range(n)]
    for i in range(n):
        M[i][i] = 0
    es = set()
    for i in range(n):
        for _ in range(deg):
            j = rnd.randrange(n)
            if j != i and (i, j) not in es:
                w = rnd.randint(1, 100)
                es.add((i, j))
                adj[i].append((j, w))
                M[i][j] = w
    return adj, M


def fig_benchmark():
    sizes = [50, 100, 200, 400, 800, 1200]
    t_dij, t_bf, t_fw = [], [], []
    rows = []
    for n in sizes:
        adj, M = random_graph(n, deg=6, seed=1)
        reps = 5 if n <= 400 else 2
        t0 = time.perf_counter()
        for _ in range(reps):
            dijkstra(adj, n, 0, n - 1)
        td = (time.perf_counter() - t0) / reps
        t0 = time.perf_counter()
        for _ in range(reps):
            bellman_ford(adj, n, 0, n - 1)
        tb = (time.perf_counter() - t0) / reps
        if n <= 800:
            t0 = time.perf_counter()
            floyd_warshall(M, n)
            tf = time.perf_counter() - t0
        else:
            tf = float("nan")
        t_dij.append(td); t_bf.append(tb); t_fw.append(tf)
        rows.append((n, td, tb, tf))
        print(f"n={n:5d}  Дейкстра={td*1e3:8.2f} мс  "
              f"Беллман={tb*1e3:8.2f} мс  Флойд={tf*1e3:8.2f} мс")

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(sizes, [t*1e3 for t in t_dij], "o-", color=BLUE, lw=2, label="Дейкстра  O((V+E)log V)")
    ax.plot(sizes, [t*1e3 for t in t_bf], "s-", color=RED, lw=2, label="Беллман—Форд  O(V·E)")
    fw_x = [s for s, t in zip(sizes, t_fw) if t == t]
    fw_y = [t*1e3 for t in t_fw if t == t]
    ax.plot(fw_x, fw_y, "^-", color="#27ae60", lw=2, label="Флойд—Уоршелл  O(V³)")
    ax.set_xlabel("Число вершин V")
    ax.set_ylabel("Время, мс (лог. шкала)")
    ax.set_yscale("log")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(frameon=False)
    ax.set_title("Эмпирическое время работы (разрежённый граф, средняя степень 6)")
    plt.tight_layout()
    plt.savefig("fig_benchmark.png", bbox_inches="tight")
    plt.close()
    print("fig_benchmark.png готов")
    return rows


if __name__ == "__main__":
    fig_stage()
    fig_network()
    rows = fig_benchmark()
    import json
    with open("bench.json", "w") as f:
        json.dump(rows, f)
