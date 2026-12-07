"""Метрики прогноза: ADE / FDE по лучшей и по самой вероятной гипотезе."""

from __future__ import annotations

import numpy as np

from ..types import Prediction


def prediction_errors(pred: Prediction, truth: np.ndarray, horizon: float) -> dict[str, float]:
    """Сравнить гипотезы с фактическим будущим X.

    truth: (n, 3) истинные положения через 0, dt, 2dt, … (шаг как в прогнозе).
    Считается по первым `horizon` секундам (и не дальше, чем есть истина и валидные точки гипотезы).
    """
    n = min(len(truth), int(horizon / pred.dt) + 1)
    errs, ades, fdes = [], [], []
    for m in range(pred.n_hyp):
        k = min(n, int(pred.valid[m]))
        d = np.linalg.norm(pred.trajectories[m, :n] - truth[:n], axis=1)
        d_valid = d[:k] if k >= 1 else d[:1]
        ades.append(float(d_valid.mean()))
        fdes.append(float(d[min(n, pred.trajectories.shape[1]) - 1]))
        errs.append(d)
    top = pred.main
    return {
        "ade_top1": ades[top],
        "fde_top1": fdes[top],
        "min_ade": float(min(ades)),
        "min_fde": float(min(fdes)),
    }
