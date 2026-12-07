"""Сетка экспериментов: общие seed, процессы, эпизоды, JSON/Markdown/PNG."""

from __future__ import annotations

import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np

from ..config import ConfigError, config_from_dict, load_config, load_settings
from .episode import run_episode
from .statistics import bootstrap_mean, wilson


@dataclass
class BenchmarkConfig:
    strategies: list[str] = field(
        default_factory=lambda: [
            "classic_pursuit.yaml",
            "classic_pn.yaml",
            "classic_apollonius.yaml",
            "classic_full.yaml",
        ]
    )
    speed_ratios: list[float] = field(default_factory=lambda: [0.7, 0.85, 1.0])
    swarm_sizes: list[int] = field(default_factory=lambda: [2, 4, 8])
    densities: list[float] = field(default_factory=lambda: [0.0, 0.1, 0.25])
    evader_policies: list[str] = field(default_factory=lambda: ["direct", "deceptive", "evasive"])
    seeds: list[int] = field(default_factory=lambda: list(range(200)))
    workers: int = 16
    output: str = "out/benchmark"
    save_episodes: bool = True
    prediction_interval: float = 0.5
    metric_horizon: float = 3.0
    confidence_threshold: float = 0.8
    bootstrap_samples: int = 2000

    def validate(self):
        e = []
        for n in ("strategies", "speed_ratios", "swarm_sizes", "densities", "evader_policies", "seeds"):
            values = getattr(self, n)
            if not values or len(set(values)) != len(values):
                e.append(f"{n}: нужен непустой список без повторов")
        if any(s < 0 for s in self.seeds):
            e.append("seeds: должны быть >= 0")
        for n in ("workers", "bootstrap_samples", "prediction_interval", "metric_horizon"):
            if getattr(self, n) <= 0:
                e.append(f"{n}: должно быть > 0")
        if not 0 < self.confidence_threshold < 1:
            e.append("confidence_threshold: должно быть в (0, 1)")
        return e


def _worker(job):
    cell, data, seed, output, settings = job
    result = run_episode(
        config_from_dict(data),
        seed,
        output,
        prediction_interval=settings[0],
        metric_horizon=settings[1],
        confidence_threshold=settings[2],
    )
    # Большие траектории остаются у worker; родителю достаточно скаляров.
    summary = {k: v for k, v in result.summary.items() if k not in ("config", "events")}
    return cell, summary


def run_benchmark(
    config_path: str | Path, output: str | Path | None = None, workers: int | None = None
) -> list[dict]:
    start_time = perf_counter()
    path = Path(config_path).resolve()
    bc = load_settings(BenchmarkConfig, path, "benchmark")
    if workers is not None:
        bc.workers = workers
    if bc.workers < 1:
        raise ConfigError("benchmark.workers: должно быть > 0")
    out = Path(output or bc.output)
    out.mkdir(parents=True, exist_ok=True)
    cells, jobs = [], []
    settings = bc.prediction_interval, bc.metric_horizon, bc.confidence_threshold
    for strat, ratio, n, density, policy in itertools.product(
        bc.strategies, bc.speed_ratios, bc.swarm_sizes, bc.densities, bc.evader_policies
    ):
        cfg = load_config(path.parent / strat)
        cfg.swarm.speed_ratio, cfg.swarm.n = ratio, n
        cfg.world.density, cfg.evader.policy = density, policy
        data = asdict(cfg)
        config_from_dict(data)  # проверяем всю сетку до запуска процессов
        index = len(cells)
        cells.append(
            {
                "cell": index,
                "strategy": strat,
                "speed_ratio": ratio,
                "n": n,
                "density": density,
                "evader": policy,
                "episodes": [],
                "config": data,
            }
        )
        for seed in bc.seeds:
            dest = str(out / f"cell_{index:04d}" / f"seed_{seed}") if bc.save_episodes else None
            jobs.append((index, data, seed, dest, settings))
    (out / "benchmark.json").write_text(json.dumps(asdict(bc), indent=2))
    if bc.workers == 1:
        for cell, summary in map(_worker, jobs):
            cells[cell]["episodes"].append(summary)
    else:
        # Ограничиваем BLAS до создания spawned workers; иначе 16×16 потоков.
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[key] = "1"
        import multiprocessing as mp

        with ProcessPoolExecutor(bc.workers, mp_context=mp.get_context("spawn")) as pool:
            for cell, summary in pool.map(_worker, jobs, chunksize=1):
                cells[cell]["episodes"].append(summary)
    for cell in cells:
        eps = cell["episodes"]
        captures = [s for s in eps if s["outcome"] == "capture"]
        cell["capture_rate"] = len(captures) / len(eps)
        cell["capture_ci"] = wilson(len(captures), len(eps))
        for kind in ("breakthrough", "timeout", "crash"):
            count = sum(s["outcome"] == kind for s in eps)
            cell[f"{kind}_rate"] = count / len(eps)
            cell[f"{kind}_ci"] = wilson(count, len(eps))
        rng = np.random.default_rng(np.random.SeedSequence([0, cell["cell"]]))
        cell["time_mean"] = float(np.mean([s["time"] for s in eps]))
        cell["time_ci"] = bootstrap_mean([s["time"] for s in eps], rng, bc.bootstrap_samples)
        cell["capture_time_mean"] = float(np.mean([s["time"] for s in captures])) if captures else None
        cell["capture_time_ci"] = bootstrap_mean([s["time"] for s in captures], rng, bc.bootstrap_samples)
        for key in (
            "capture_margin",
            "collisions",
            "lost_time",
            "ade_top1",
            "fde_top1",
            "confident_at",
            "step_seconds_mean",
        ):
            values = [s[key] for s in eps if s[key] is not None]
            cell[f"{key}_mean"] = float(np.mean(values)) if values else None
    (out / "results.json").write_text(json.dumps(cells, indent=2, allow_nan=False) + "\n")
    _report(cells, out)
    (out / "runtime.json").write_text(
        json.dumps(
            {
                "workers": bc.workers,
                "cells": len(cells),
                "episodes": len(jobs),
                "wall_seconds": perf_counter() - start_time,
            },
            indent=2,
        )
        + "\n"
    )
    return cells


def _report(cells, out):
    lines = [
        "# Классические стратегии: бенчмарк",
        "",
        "95% ДИ: Уилсон для доли перехватов, percentile bootstrap для среднего времени эпизода.",
        "Seed одинаковы для всех стратегий каждой ячейки. Авария X не считается перехватом.",
        "",
        "| Стратегия | vP/vE | N | Плотность | X | Эпизоды | Перехват [ДИ] | Время, с [ДИ] |",
        "|---|---:|---:|---:|---|---:|---|---|",
    ]
    for c in cells:
        lo, hi = c["capture_ci"]
        tl, th = c["time_ci"]
        lines.append(
            f"| {c['strategy']} | {c['speed_ratio']} | {c['n']} | {c['density']} | "
            f"{c['evader']} | {len(c['episodes'])} | {c['capture_rate']:.3f} [{lo:.3f}, {hi:.3f}] | "
            f"{c['time_mean']:.2f} [{tl:.2f}, {th:.2f}] |"
        )
    lines += [
        "",
        "ADE/FDE, время потери, запас, уверенность, время расчёта шага и исходы — в results.json.",
        "capture_time_* относится только к перехватам; time_* — ко всем исходам.",
        "Отсутствующая оценка или отсутствие полного будущего для ADE/FDE обозначаются null.",
    ]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Каждая панель — одна физическая ячейка, стратегии сравниваются внутри неё.
    keys = list(dict.fromkeys((c["speed_ratio"], c["n"], c["density"], c["evader"]) for c in cells))
    for i, key in enumerate(keys):
        group = [c for c in cells if (c["speed_ratio"], c["n"], c["density"], c["evader"]) == key]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        x = np.arange(len(group))
        for ax, metric, ci, title in zip(
            axes,
            ("capture_rate", "time_mean"),
            ("capture_ci", "time_ci"),
            ("Capture rate", "Episode time, s"),
            strict=True,
        ):
            y = np.array([c[metric] for c in group])
            bounds = np.array([c[ci] for c in group])
            ax.errorbar(x, y, yerr=np.maximum(0, np.array([y - bounds[:, 0], bounds[:, 1] - y])), fmt="o")
            ax.set_xticks(x, [Path(c["strategy"]).stem.replace("classic_", "") for c in group], rotation=30)
            ax.set_title(title + " (95% CI)")
            ax.grid(alpha=0.3)
        axes[0].set_ylim(-0.05, 1.05)
        fig.suptitle(f"vP/vE={key[0]}, N={key[1]}, density={key[2]}, X={key[3]}")
        fig.savefig(out / f"comparison_{i:04d}.png", dpi=120)
        plt.close(fig)
