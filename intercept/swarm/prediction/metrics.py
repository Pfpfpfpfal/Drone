"""Метрики прогноза: ADE / FDE по лучшей и по самой вероятной гипотезе."""

from __future__ import annotations

import numpy as np

from ..types import Prediction


def prediction_errors(pred: Prediction, truth: np.ndarray, horizon: float) -> dict[str, float]:
    """Сравнить гипотезы с фактическим будущим X.

    truth: (n, 3) истинные положения через 0, dt, 2dt, … (шаг как в прогнозе).
    Считается по первым `horizon` секундам (и не дальше, чем есть истина и валидные точки гипотезы).
    """
    n = min(len(truth), int(horizon / pred.dt) + 1, pred.trajectories.shape[1], int(min(pred.valid)))
    if n < 1:
        raise ValueError("prediction_errors: нет общих валидных точек")
    ades, fdes = [], []
    for m in range(pred.n_hyp):
        d = np.linalg.norm(pred.trajectories[m, :n] - truth[:n], axis=1)
        ades.append(float(d.mean()))
        fdes.append(float(d[-1]))
    top = pred.main
    return {
        "ade_top1": ades[top],
        "fde_top1": fdes[top],
        "min_ade": float(min(ades)),
        "min_fde": float(min(fdes)),
    }
