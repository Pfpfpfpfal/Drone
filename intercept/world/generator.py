"""Генератор карт по seed."""

from __future__ import annotations

import numpy as np

from ..config import WorldConfig
from ..core.geometry import Box, Cylinder, Obstacle
from ..core.types import Goal
from .grid import OccupancyGrid
from .world import World


class WorldGenerationError(RuntimeError):
    pass


def _place_endpoints(cfg: WorldConfig, rng: np.random.Generator):
    sx, sy, _ = cfg.size
    m = cfg.border_margin
    start = np.array(
        [rng.uniform(m, max(sx * cfg.start_x_frac, m + 1)), rng.uniform(m, sy - m), cfg.flight_z]
    )
    goals: list[np.ndarray] = []
    for _ in range(1000):
        if len(goals) == cfg.n_goals:
            break
        g = np.array([rng.uniform(sx * (1 - cfg.goals_x_frac), sx - m), rng.uniform(m, sy - m), cfg.flight_z])
        if all(np.linalg.norm(g - o) >= cfg.goal_spacing for o in goals):
            goals.append(g)
    if len(goals) < cfg.n_goals:
        raise WorldGenerationError("не удалось разместить цели: уменьшите goal_spacing или n_goals")
    return start, goals


def _scatter_obstacles(
    cfg: WorldConfig, keepout: list[tuple[np.ndarray, float]], rng: np.random.Generator
) -> list[Obstacle]:
    """Случайно ставим колонны/боксы без пересечений и с зазором min_gap, пока не наберём density."""
    oc = cfg.obstacles
    sx, sy, _ = cfg.size
    target = cfg.density * sx * sy
    centers = np.zeros((0, 2))
    radii = np.zeros(0)
    obstacles: list[Obstacle] = []
    area = 0.0
    keep_c = np.array([k[0][:2] for k in keepout])
    keep_r = np.array([k[1] for k in keepout])
    attempts = 0
    while area < target and attempts < 20000:
        attempts += 1
        kind = oc.kinds[rng.integers(len(oc.kinds))]
        h = rng.uniform(*oc.height_range)
        if kind == "cylinder":
            r = rng.uniform(*oc.radius_range)
            size = None
            br = r
        else:
            size = np.array([rng.uniform(*oc.box_size_range), rng.uniform(*oc.box_size_range), h])
            br = np.hypot(size[0], size[1]) / 2
        c = np.array([rng.uniform(br, sx - br), rng.uniform(br, sy - br)])
        if len(centers) and np.any(np.linalg.norm(centers - c, axis=1) < radii + br + oc.min_gap):
            continue
        if np.any(np.linalg.norm(keep_c - c, axis=1) < keep_r + br):
            continue
        center3 = np.array([c[0], c[1], h / 2])
        if kind == "cylinder":
            o: Obstacle = Cylinder(center3, float(r), float(h))
        else:
            o = Box(center3, size, float(rng.uniform(0, np.pi)))
        obstacles.append(o)
        centers = np.vstack([centers, c])
        radii = np.append(radii, br)
        area += o.footprint_area
    return obstacles


def _sample_swarm(
    world: World, n: int, cfg: WorldConfig, grid: OccupancyGrid, comp: np.ndarray, rng: np.random.Generator
) -> np.ndarray | None:
    pts: list[np.ndarray] = []
    x0, x1 = cfg.swarm_x_range
    m = cfg.border_margin
    start_label = comp[grid.to_cell(world.evader_start[:2])]
    for _ in range(2000):
        if len(pts) == n:
            break
        p = np.array(
            [rng.uniform(x0 * cfg.size[0], x1 * cfg.size[0]), rng.uniform(m, cfg.size[1] - m), cfg.flight_z]
        )
        if (
            grid.occ[grid.to_cell(p[:2])]
            or comp[grid.to_cell(p[:2])] != start_label
            or world.clearance(p) < cfg.drone_clearance
        ):
            continue
        if all(np.linalg.norm(p - q) >= cfg.swarm_spacing for q in pts):
            pts.append(p)
    return np.array(pts).reshape(-1, 3) if len(pts) == n else None


def generate_world(
    cfg: WorldConfig, n_pursuers: int, rng: np.random.Generator, seed: int | None = None, max_tries: int = 50
) -> World:
    """Сгенерировать валидную карту: цели вне препятствий, путь S->Gk существует для всех k."""
    inflate = cfg.drone_clearance
    for _ in range(max_tries):
        start, goals_p = _place_endpoints(cfg, rng)
        keepout = [(start, 6.0)] + [(g, cfg.goal_radius + 3.0) for g in goals_p]
        obstacles = _scatter_obstacles(cfg, keepout, rng)
        world = World(
            size=np.array(cfg.size, float),
            obstacles=obstacles,
            goals=[Goal(g, cfg.goal_radius) for g in goals_p],
            goal_true=int(rng.integers(cfg.n_goals)),
            evader_start=start,
            flight_z=cfg.flight_z,
            seed=seed,
        )
        grid = OccupancyGrid.from_world(world, cfg.grid_res, inflate)
        comp, _ = grid.components()
        labels = {comp[grid.to_cell(p[:2])] for p in [start, *goals_p]}
        if 0 in labels or len(labels) != 1:
            continue
        if any(grid.occ[grid.to_cell(p[:2])] or world.clearance(p) < inflate for p in [start, *goals_p]):
            continue
        swarm = _sample_swarm(world, n_pursuers, cfg, grid, comp, rng)
        if swarm is None:
            continue
        world.pursuer_starts = swarm
        return world
    raise WorldGenerationError(f"не удалось сгенерировать карту за {max_tries} попыток")


def worlds_equal(a: World, b: World) -> bool:
    return a.to_dict() == b.to_dict()
