"""Запись эпизода в mp4/gif."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np


class VideoRecorder:
    def __init__(self, path: str | Path, fps: float = 20):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        kwargs = {"fps": fps}
        if self.path.suffix == ".mp4":
            kwargs.update(codec="libx264", macro_block_size=1, quality=7)
        self._writer = imageio.get_writer(str(self.path), **kwargs)

    def add(self, frame: np.ndarray) -> None:
        self._writer.append_data(frame)

    def close(self) -> None:
        self._writer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
