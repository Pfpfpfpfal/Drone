import time

import numpy as np
import pytest

from intercept.config import WorldConfig
from intercept.world.generator import generate_world, worlds_equal
from intercept.world.grid import OccupancyGrid
from intercept.world.world import World


def gen(seed, density=0.1, n=4):
    return generate_world(WorldConfig(density=density), n, np.random.default_rng(seed), seed)


def check_valid(w: World, cfg: WorldConfig):
    grid = OccupancyGrid.from_world(w, cfg.grid_res, cfg.drone_clearance)
    pts = [w.evader_start] + [g.pos for g in w.goals]
    for p in pts:
        assert w.clearance(p) >= cfg.drone_clearance
        assert w.in_bounds(p, cfg.border_margin - 1e-9)
    for p in w.pursuer_starts:
        assert w.clearance(p) >= cfg.drone_clearance
    for g in w.goals:
        assert grid.plan(w.evader_start[:2], g.pos[:2]) is not None
    assert len(w.goals) == cfg.n_goals and len(w.pursuer_starts) == 4


@pytest.mark.slow
def test_1000_maps_valid():
    cfg = WorldConfig()
    for i in range(1000):
        d = (0.0, 0.1)[i % 2]
        w = generate_world(WorldConfig(density=d), 4, np.random.default_rng(i), i)
        check_valid(w, cfg)


@pytest.mark.parametrize("seed", range(5))
def test_dense_maps_valid(seed):
    w = gen(seed, 0.25)
    assert w.density() >= 0.25 * 0.85
    check_valid(w, WorldConfig())


def test_same_seed_same_map():
    assert worlds_equal(gen(7), gen(7))
    assert not worlds_equal(gen(7), gen(8))


def test_serialization_roundtrip():
    w = gen(3)
    assert worlds_equal(w, World.from_dict(w.to_dict()))


def test_world_raycast_includes_boundary():
    w = gen(1, 0.0)
    t = w.raycast([50, 50, 10], [[1, 0, 0], [0, -1, 0]])
    assert t == pytest.approx([50, 50])


def test_astar_path_free_and_fast():
    cfg = WorldConfig(density=0.25)
    w = generate_world(cfg, 4, np.random.default_rng(2), 2)
    grid = OccupancyGrid.from_world(w, 0.5, cfg.drone_clearance)
    for g in w.goals:
        path = grid.plan(w.evader_start[:2], g.pos[:2], smooth=True)
        assert path is not None
        for a, b in zip(path[:-1], path[1:], strict=True):
            assert not w.obstacle_set.segment_intersects(
                np.append(a, w.flight_z), np.append(b, w.flight_z), margin=0.3
            )
    t0 = time.perf_counter()
    for g in w.goals * 5:
        grid.plan(w.evader_start[:2], g.pos[:2])
    assert (time.perf_counter() - t0) / 15 < 0.05


def test_empty_map_astar_is_straight_after_smoothing():
    w = gen(1, 0.0)
    grid = OccupancyGrid.from_world(w, 0.5, 0.7)
    path = grid.plan(w.evader_start[:2], w.goals[0].pos[:2])
    assert len(path) == 2


def test_distance_field_matches_path_cost():
    w = gen(4, 0.1)
    grid = OccupancyGrid.from_world(w, 0.5, 0.7)
    g = w.goals[0].pos[:2]
    raw = grid.plan(w.evader_start[:2], g, smooth=False)
    length = np.linalg.norm(np.diff(raw, axis=0), axis=1).sum()
    assert grid.cost_to_go(g, w.evader_start[:2]) == pytest.approx(length, rel=0.02)
