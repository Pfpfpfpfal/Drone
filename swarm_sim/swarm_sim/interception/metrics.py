"""Запись эпизода игры и экспорт результатов.

Отдельно от MetricsLogger: тот привязан к лидеру и ошибке формации.

Файлы эпизода:
    trajectory.csv — состояние каждого участника на каждом шаге;
    summary.json   — итоговая запись эпизода (InterceptionGame.summary()).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterator, List

import numpy as np

from .state import GameState

if TYPE_CHECKING:
    from .game import InterceptionGame

TRAJECTORY_HEADER = [
    "time", "step", "agent_id", "role",
    "x", "y", "z", "vx", "vy", "vz", "outcome",
]


class EpisodeRecorder:
    """Последовательность снимков GameState: траектории и ряды метрик."""

    def __init__(self) -> None:
        self.frames: List[GameState] = []

    def record(self, state: GameState) -> None:
        self.frames.append(state)

    def times(self) -> np.ndarray:
        return np.array([f.t for f in self.frames])

    def positions(self, agent_id: int) -> np.ndarray:
        """Траектория участника, массив (N, 3)."""
        return np.array([f.agent(agent_id).position for f in self.frames])

    def goal_distances(self) -> np.ndarray:
        """Расстояние нарушителя до цели в каждом кадре."""
        return np.array([f.intruder_goal_distance() for f in self.frames])

    def nearest_distances(self) -> np.ndarray:
        """Расстояние от нарушителя до ближайшего перехватчика в каждом кадре."""
        return np.array([f.nearest_interceptor()[1] for f in self.frames])

    def trajectory_rows(self) -> Iterator[Dict]:
        for step, f in enumerate(self.frames):
            for a in f.agents:
                yield {
                    "time": round(f.t, 4),
                    "step": step,
                    "agent_id": a.id,
                    "role": a.role,
                    "x": round(a.x, 4),
                    "y": round(a.y, 4),
                    "z": round(a.z, 4),
                    "vx": round(float(a.velocity[0]), 4),
                    "vy": round(float(a.velocity[1]), 4),
                    "vz": round(float(a.velocity[2]), 4),
                    "outcome": f.outcome.value,
                }

    def write_trajectory_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=TRAJECTORY_HEADER)
            writer.writeheader()
            writer.writerows(self.trajectory_rows())
        return path


def write_summary_json(summary: Dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def export_episode(game: "InterceptionGame", out_dir: str | Path) -> Dict[str, Path]:
    """Сохранение trajectory.csv и summary.json в каталог out_dir."""
    out_dir = Path(out_dir)
    return {
        "trajectory": game.recorder.write_trajectory_csv(out_dir / "trajectory.csv"),
        "summary": write_summary_json(
            {"scenario": game.name, **game.summary()}, out_dir / "summary.json"
        ),
    }
