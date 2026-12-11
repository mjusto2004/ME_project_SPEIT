"""Schematic: receptive field of the GNN (edges) and of the GNO (physical radius) on two meshes.

A 2D cross-section of the 1 m cube is meshed at two spacings (about 10 cm, as for res 10, and
4 cm, as for res 25). For a node at the centre, the nodes reached after each round are coloured:
for the GNN, neighbours are mesh edges; for the GNO, all nodes within 0.15 m.

Usage (from the repository root): python report/scripts/fig_receptive_field.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from scipy.spatial import Delaunay, cKDTree

FIG = Path("report/figures")
ROUNDS, RADIUS, MAX_NEIGH = 2, 0.15, 24
COLORS = ["#d62828", "#f77f00", "#fcbf49"]  # centre, round 1, round 2


def mesh(spacing, seed=0):
    """Jittered grid on the unit square, triangulated."""
    rng = np.random.default_rng(seed)
    n = int(round(1 / spacing)) + 1
    g = np.linspace(0, 1, n)
    pts = np.array([(x, y) for x in g for y in g])
    inner = (pts > 1e-9).all(1) & (pts < 1 - 1e-9).all(1)
    pts[inner] += rng.uniform(-0.25, 0.25, (inner.sum(), 2)) * spacing
    tri = Delaunay(pts)
    edges = set()
    for a, b, c in tri.simplices:
        edges |= {tuple(sorted(e)) for e in ((a, b), (b, c), (a, c))}
    return pts, np.array(sorted(edges))


def hops(n, neighbours, start, rounds):
    """Round at which each node is first reached (-1 if never)."""
    level = np.full(n, -1)
    level[start] = 0
    front = [start]
    for k in range(1, rounds + 1):
        nxt = []
        for i in front:
            for j in neighbours[i]:
                if level[j] < 0:
                    level[j] = k
                    nxt.append(j)
        front = nxt
    return level


def panel(ax, pts, edges, level, centre, title, reach_circles=()):
    ax.add_collection(matplotlib.collections.LineCollection(pts[edges], colors="#cccccc", lw=0.5, zorder=1))
    ax.scatter(*pts[level < 0].T, s=4, color="#999999", zorder=2)
    for k in range(ROUNDS, -1, -1):
        sel = level == k
        ax.scatter(*pts[sel].T, s=30 if k == 0 else 14, color=COLORS[k], edgecolor="k", lw=0.3, zorder=3 + (k == 0))
    for r in reach_circles:
        ax.add_patch(Circle(pts[centre], r, fill=False, ls="--", lw=0.9, color="#333333", zorder=5))
    reach = np.linalg.norm(pts[level >= 0] - pts[centre], axis=1).max()
    ax.text(0.02, 0.02, f"reach after {ROUNDS} rounds: {100 * reach:.0f} cm", transform=ax.transAxes,
            fontsize=8, bbox=dict(fc="white", ec="none", alpha=0.85), zorder=6)
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), aspect="equal", xticks=[], yticks=[])
    ax.set_title(title, fontsize=9)


def main():
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.4))
    for col, (spacing, name) in enumerate([(0.1, "training-like mesh (edge ≈ 10 cm, res 10)"),
                                           (0.04, "fine mesh (edge ≈ 4 cm, res 25)")]):
        pts, edges = mesh(spacing)
        n = len(pts)
        centre = int(np.argmin(np.linalg.norm(pts - 0.5, axis=1)))

        graph = [[] for _ in range(n)]
        for a, b in edges:
            graph[a].append(b)
            graph[b].append(a)
        panel(axs[0, col], pts, edges, hops(n, graph, centre, ROUNDS), centre, f"GNN, {name}")

        rng = np.random.default_rng(1)
        ball = cKDTree(pts).query_ball_point(pts, RADIUS)
        ball = [[j for j in b if j != i] for i, b in enumerate(ball)]
        ball = [list(rng.choice(b, MAX_NEIGH, replace=False)) if len(b) > MAX_NEIGH else b for b in ball]
        panel(axs[1, col], pts, edges, hops(n, ball, centre, ROUNDS), centre, f"GNO, {name}",
              reach_circles=[RADIUS * k for k in range(1, ROUNDS + 1)])

    handles = [plt.Line2D([], [], ls="", marker="o", mfc=c, mec="k", mew=0.3, ms=6) for c in COLORS]
    handles.append(plt.Line2D([], [], ls="--", color="#333333", lw=0.9))
    fig.legend(handles, ["centre node", "reached after round 1", "reached after round 2",
                         f"balls of radius {100 * RADIUS:.0f} and {200 * RADIUS:.0f} cm"],
               loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "receptive_field.png", dpi=200)


if __name__ == "__main__":
    main()
