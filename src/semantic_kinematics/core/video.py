"""Streaming, seekable video access.

The legacy pipeline read every frame into RAM up front and then wrote all of
them into the detections NetCDF. :class:`VideoSource` replaces both habits:
frames stream one (or two) at a time, and artifacts reference the video by
content fingerprint instead of embedding pixels.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

__all__ = ["VideoSource"]


class VideoSource:
    """Iterate RGB frames of a video file without materializing it.

    ``frame_range`` is ``(start, stop)`` with a Python-style exclusive stop;
    ``None`` means the whole file. Iteration yields ``(index, frame)`` where
    ``index`` is the global frame index in the file and ``frame`` is
    ``(H, W, 3)`` uint8 RGB.
    """

    def __init__(self, path: Path | str,
                 frame_range: tuple[int, int] | None = None) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self._capture = cv2.VideoCapture(str(self.path))
        if not self._capture.isOpened():
            raise OSError(f"could not open video: {self.path}")
        self.fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        n_total = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_range is None:
            self.frame_range = (0, n_total)
        else:
            start, stop = frame_range
            if not (0 <= start < stop <= n_total):
                raise ValueError(
                    f"frame_range {frame_range} out of bounds for a "
                    f"{n_total}-frame video"
                )
            self.frame_range = (int(start), int(stop))
        first = self.read(self.frame_range[0])
        self.shape: tuple[int, int] = (first.shape[0], first.shape[1])
        self._first_frame_sha = hashlib.sha256(first.tobytes()).hexdigest()
        self._fingerprint: str | None = None

    @property
    def n_frames(self) -> int:
        start, stop = self.frame_range
        return stop - start

    @property
    def fingerprint(self) -> str:
        """Identity of this video (and range) for artifact manifests.

        Hashes the file name, byte size, frame count, fps, frame range, and
        the pixels of the first in-range frame — cheap, and enough to catch
        a swapped or re-encoded file.
        """
        if self._fingerprint is None:
            ident = "|".join([
                self.path.name,
                str(self.path.stat().st_size),
                str(int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))),
                f"{self.fps:.6f}",
                f"{self.frame_range[0]}:{self.frame_range[1]}",
                self._first_frame_sha,
            ])
            self._fingerprint = hashlib.sha256(ident.encode()).hexdigest()[:16]
        return self._fingerprint

    def read(self, index: int) -> np.ndarray:
        """Random access to one frame (global index), as uint8 RGB."""
        self._capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame_bgr = self._capture.read()
        if not ok:
            raise IndexError(f"could not read frame {index} of {self.path}")
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        start, stop = self.frame_range
        self._capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        for index in range(start, stop):
            ok, frame_bgr = self._capture.read()
            if not ok:
                return
            yield index, cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def pairs(self) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        """Rolling two-frame window: ``(index, frame[index], frame[index+1])``.

        Exactly two frames are in memory at a time — the tracker's actual
        need.
        """
        previous: np.ndarray | None = None
        previous_index = -1
        for index, frame in self:
            if previous is not None:
                yield previous_index, previous, frame
            previous, previous_index = frame, index

    def close(self) -> None:
        self._capture.release()

    def __enter__(self) -> VideoSource:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
