"""Synthetic-video fixtures: programmed blob motion with known ground truth."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

__all__ = ["grid_positions", "make_blob_video", "rigid_rotation", "uniform_translation"]


def grid_positions(nx: int, ny: int, *, spacing: float, origin: tuple[float, float]
                   ) -> np.ndarray:
    xs, ys = np.meshgrid(
        origin[0] + spacing * np.arange(nx),
        origin[1] + spacing * np.arange(ny),
    )
    return np.column_stack([xs.ravel(), ys.ravel()])


def rigid_rotation(initial: np.ndarray, center: tuple[float, float],
                   omega: float) -> Callable[[float], np.ndarray]:
    """Positions rotating about ``center`` at angular rate ``omega`` (rad/s)."""
    offset = initial - np.asarray(center)

    def at(t: float) -> np.ndarray:
        c, s = np.cos(omega * t), np.sin(omega * t)
        rot = np.array([[c, -s], [s, c]])
        return offset @ rot.T + np.asarray(center)

    return at


def uniform_translation(initial: np.ndarray, velocity: tuple[float, float]
                        ) -> Callable[[float], np.ndarray]:
    def at(t: float) -> np.ndarray:
        return initial + np.asarray(velocity) * t

    return at


def make_blob_video(
    path: Path,
    positions_at: Callable[[float], np.ndarray],
    *,
    n_frames: int = 20,
    size: tuple[int, int] = (240, 320),
    fps: float = 10.0,
    blob_sigma: float = 3.0,
    amplitude: int = 255,
    noise: float = 8.0,
) -> Path:
    """Write an MJPG AVI of bright Gaussian blobs at programmed positions.

    ``positions_at(t)`` returns (N, 2) sensor (x, y) at time ``t`` seconds.
    ``noise`` adds per-frame Gaussian background noise (seeded by frame
    index): a pure black background is adversarial for TM_CCORR_NORMED
    (near-zero variance regions make normalized correlation spike on
    compression noise), which real footage never exhibits.
    """
    import cv2

    height, width = size
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
    )
    if not writer.isOpened():
        raise OSError(f"could not open VideoWriter for {path}")
    yy, xx = np.mgrid[0:height, 0:width]
    try:
        for i in range(n_frames):
            rng = np.random.default_rng(i)
            frame = np.abs(rng.normal(0.0, noise, (height, width))) \
                if noise > 0 else np.zeros((height, width))
            for x, y in positions_at(i / fps):
                frame += amplitude * np.exp(
                    -((xx - x) ** 2 + (yy - y) ** 2) / (2 * blob_sigma**2)
                )
            frame8 = np.clip(frame, 0, 255).astype(np.uint8)
            writer.write(cv2.cvtColor(frame8, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()
    return path
