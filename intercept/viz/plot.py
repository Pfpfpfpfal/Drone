"""Итоговый график траекторий эпизода (png)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402

from ..core.geometry import Cylinder  # noqa: E402
from .render import Trails  # noqa: E402


def plot_episode(world, trails: Trails, path: str | Path, title: str = "") -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    for o in world.obstacles:
        if isinstance(o, Cylinder):
            ax.add_patch(Circle(o.center[:2], o.radius, color="0.55"))
        else:
            hx, hy = o.size[0] / 2, o.size[1] / 2
            c, s = np.cos(o.yaw), np.sin(o.yaw)
            pts = [
                o.center[:2] + [c * x - s * y, s * x + c * y]
                for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
            ]
            ax.add_patch(Polygon(pts, color="0.55"))
    for k, g in enumerate(world.goals):
        col = "green" if k == world.goal_true else "black"
        ax.add_patch(Circle(g.pos[:2], g.radius, fill=False, ec=col, lw=2))
        ax.annotate(f"G{k + 1}", g.pos[:2] + [g.radius, g.radius], color=col)
    e = np.array(trails.evader)
    if len(e):
        ax.plot(e[:, 0], e[:, 1], "r-", lw=2, label="X")
    for i, tr in enumerate(trails.pursuers):
        if len(tr):
            a = np.array(tr)
            ax.plot(a[:, 0], a[:, 1], "-", lw=1, color="tab:blue", alpha=0.6)
            ax.plot(*a[-1, :2], "o", color="tab:blue", ms=5, label="перехватчики" if i == 0 else None)
    ax.plot(*world.evader_start[:2], "rs")
    ax.set_xlim(0, world.size[0])
    ax.set_ylim(0, world.size[1])
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=7)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
