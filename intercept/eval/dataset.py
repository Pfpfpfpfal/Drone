"""Шардированный NPZ-датасет; разделение по map_id до генерации полётов.

Один шард — один эпизод. Загрузчик ленивый, allow_pickle=False. Растр ENU:
ось 1 — x, ось 2 — y; клетки в локальной системе X без поворота по курсу.
"""

from __future__ import annotations

import copy
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..config import ConfigError, _from_dict, config_from_dict, load_config, load_settings
from ..world.generator import generate_world
from .episode import run_episode


@dataclass
class DatasetConfig:
    base_config: str = "classic_full.yaml"
    maps: int = 5000
    episodes_per_map: int = 10
    policies: list[str] = field(default_factory=lambda: ["direct", "deceptive", "evasive"])
    swarm_sizes: list[int] = field(default_factory=lambda: [0, 4])
    densities: list[float] = field(default_factory=lambda: [0.0, 0.1, 0.25])
    split: list[float] = field(default_factory=lambda: [0.8, 0.1, 0.1])
    seed: int = 0
    sample_dt: float = 0.5
    raster_size: int = 32
    raster_resolution: float = 1.0
    workers: int = 16
    output: str = "out/dataset"

    def validate(self):
        e = []
        for n in ("maps", "episodes_per_map", "workers", "raster_size", "sample_dt", "raster_resolution"):
            if getattr(self, n) <= 0:
                e.append(f"{n}: должно быть > 0")
        if self.seed < 0:
            e.append("seed: должно быть >= 0")
        if len(self.split) != 3 or any(v <= 0 for v in self.split) or abs(sum(self.split) - 1) > 1e-8:
            e.append("split: три положительных доли train/val/test с суммой 1")
        for n in ("policies", "swarm_sizes", "densities"):
            values = getattr(self, n)
            if not values or len(set(values)) != len(values):
                e.append(f"{n}: нужен непустой список без повторов")
        if any(n < 0 for n in self.swarm_sizes):
            e.append("swarm_sizes: должны быть >= 0")
        if any(d < 0 or d > 0.5 for d in self.densities):
            e.append("densities: должны быть в [0, 0.5]")
        if any(p not in ("direct", "deceptive", "evasive") for p in self.policies):
            e.append("policies: допустимы direct, deceptive, evasive")
        return e


def local_raster(world, pos, size: int, resolution: float, inflate: float = 0.5) -> np.ndarray:
    offsets = (np.arange(size) + 0.5 - size / 2) * resolution
    x, y = np.meshgrid(offsets, offsets, indexing="ij")
    points = np.column_stack([x.ravel() + pos[0], y.ravel() + pos[1], np.full(size * size, pos[2])])
    blocked = world.obstacle_set.sdf(points) < inflate
    blocked |= np.any((points < inflate) | (points > world.size - inflate), axis=1)
    return blocked.reshape(size, size).astype(np.uint8)


def _map_worker(job):
    dc, base_data, map_index, split, out = job
    dc = DatasetConfig(**dc)
    cfg = config_from_dict(base_data)
    map_seed = int(np.random.SeedSequence([dc.seed, map_index, 0]).generate_state(1)[0])
    cfg.world.density = dc.densities[map_index % len(dc.densities)]
    world = generate_world(cfg.world, max(dc.swarm_sizes), np.random.default_rng(map_seed), map_seed)
    map_id = f"map_{map_index:06d}"
    map_dir = Path(out) / "maps"
    (map_dir / f"{map_id}.json").write_text(json.dumps(world.to_dict()))
    entries = []
    variants = list(itertools.product(dc.policies, dc.swarm_sizes))
    for i in range(dc.episodes_per_map):
        policy, n = variants[(i + map_index) % len(variants)]
        seed = int(np.random.SeedSequence([dc.seed, map_index, i, 1]).generate_state(1)[0])
        episode_world = copy.deepcopy(world)
        episode_world.pursuer_starts = world.pursuer_starts[:n].copy()
        episode_world.goal_true = int(np.random.default_rng(seed).integers(world.n_goals))
        cfg.swarm.n, cfg.evader.policy, cfg.seed = n, policy, seed
        result = run_episode(cfg, seed, world=episode_world, collect_predictions=False)
        rows = result.rows
        times = np.array([r["t"] for r in rows])
        idx = np.unique(np.r_[np.searchsorted(times, np.arange(0, times[-1], dc.sample_dt)), len(rows) - 1])
        chosen = [rows[j] for j in idx]
        trajectory = np.array([[r[f"evader_{a}"] for a in "xyz"] for r in chosen], np.float32)
        velocity = np.array([[r[f"evader_v{a}"] for a in "xyz"] for r in chosen], np.float32)
        pursuers = np.array(
            [[[r[f"p{k}_{a}"] for a in "xyz"] for k in range(n)] for r in chosen], np.float32
        ).reshape(len(chosen), n, 3)
        alive = np.array([[r[f"p{k}_alive"] for k in range(n)] for r in chosen], bool).reshape(len(chosen), n)
        raster = np.stack(
            [
                local_raster(world, p, dc.raster_size, dc.raster_resolution, cfg.game.drone_radius)
                for p in trajectory
            ]
        )
        meta = {
            "map_id": map_id,
            "map_seed": map_seed,
            "seed": seed,
            "split": split,
            "policy": policy,
            "swarm_size": n,
            "outcome": result.summary["outcome"],
            "raster_resolution": dc.raster_resolution,
            "sample_dt": dc.sample_dt,
            "config": asdict(cfg),
        }
        file = f"{split}/{map_id}_episode_{i:04d}.npz"
        np.savez_compressed(
            Path(out) / file,
            t=times[idx],
            trajectory=trajectory,
            velocity=velocity,
            raster=raster,
            goals=np.array([g.pos for g in world.goals], np.float32),
            goal_radii=np.array([g.radius for g in world.goals], np.float32),
            true_goal=np.array(episode_world.goal_true),
            pursuers=pursuers,
            alive=alive,
            metadata=np.array(json.dumps(meta)),
        )
        entries.append({k: v for k, v in meta.items() if k != "config"} | {"file": file})
    return entries


def make_dataset(
    config_path: str | Path,
    output: str | Path | None = None,
    workers: int | None = None,
    maps: int | None = None,
    episodes_per_map: int | None = None,
) -> dict:
    path = Path(config_path).resolve()
    dc = load_settings(DatasetConfig, path, "dataset")
    for name, value in (("workers", workers), ("maps", maps), ("episodes_per_map", episodes_per_map)):
        if value is not None:
            setattr(dc, name, value)
    dc = _from_dict(DatasetConfig, asdict(dc), "dataset")
    base = load_config(path.parent / dc.base_config)
    base.evader.style_randomization.enabled = True
    for n, policy, density in itertools.product(dc.swarm_sizes, dc.policies, dc.densities):
        check = asdict(base)
        check["swarm"]["n"], check["evader"]["policy"], check["world"]["density"] = n, policy, density
        config_from_dict(check)
    out = Path(output or dc.output)
    if out.exists() and any(out.iterdir()):
        raise ConfigError(f"dataset.output: каталог {out} должен быть пустым (защита от смешивания выборок)")
    for d in ("train", "val", "test", "maps"):
        (out / d).mkdir(parents=True, exist_ok=True)
    # Целые размеры: метод наибольших остатков. Карта всегда принадлежит одному split.
    raw = np.array(dc.split) * dc.maps
    counts = np.floor(raw).astype(int)
    for j in np.argsort(-(raw - counts))[: dc.maps - int(counts.sum())]:
        counts[j] += 1
    order = np.random.default_rng(dc.seed).permutation(dc.maps)
    map_splits = {}
    start = 0
    for name, count in zip(("train", "val", "test"), counts, strict=True):
        for index in order[start : start + count]:
            map_splits[int(index)] = name
        start += count
    jobs = [(asdict(dc), asdict(base), i, map_splits[i], str(out)) for i in range(dc.maps)]
    manifest = {"version": 1, "config": asdict(dc), "maps": map_splits, "episodes": []}
    if dc.workers == 1:
        for entries in map(_map_worker, jobs):
            manifest["episodes"].extend(entries)
    else:
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[key] = "1"
        import multiprocessing as mp

        with ProcessPoolExecutor(dc.workers, mp_context=mp.get_context("spawn")) as pool:
            for entries in pool.map(_map_worker, jobs, chunksize=1):
                manifest["episodes"].extend(entries)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


class TrajectoryDataset:
    def __init__(self, directory: str | Path, split: str | None = None):
        if split not in (None, "train", "val", "test"):
            raise ValueError("split: допустимо train, val, test или None")
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        self.entries = [e for e in self.manifest["episodes"] if split is None or e["split"] == split]

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        with np.load(self.directory / self.entries[index]["file"], allow_pickle=False) as data:
            episode = {key: data[key] for key in data.files if key != "metadata"}
            episode["metadata"] = json.loads(str(data["metadata"].item()))
        return episode


def load_dataset(directory: str | Path, split: str | None = None) -> TrajectoryDataset:
    return TrajectoryDataset(directory, split)
