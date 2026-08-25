"""The paper's tracker: template matching validated by detection association.

Ported from ``legacy/src/Track/simple_correlation.py``. The association logic
is deliberately conservative: a normalized cross-correlation peak proposes
where each detection went, and the proposal only survives if it is either
confirmed by a frame-2 detection (KD-tree snap within ``nearness_threshold``)
or self-evidently reliable (``score > xcorr_coef_threshold``), with velocity
and acceleration gates exactly where the legacy code applied them. Positions
here are sensor ``(x, y)`` throughout — the legacy ``[::-1]`` flips are gone
because :class:`~semantic_kinematics.core.detections.FrameDetections` already
delivers ``(x, y)``; the geometry is otherwise identical.

Two legacy bugs are reproducible via config flags rather than silently kept
or fixed: ``legacy_peak_arithmetic`` (the returned peak was
``center + 2*translation``) and ``legacy_no_seed`` (the frame-0 seeding
result was discarded).
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
import pydantic
from scipy.spatial import KDTree

from semantic_kinematics.core.detections import DetectionSet, FrameDetections
from semantic_kinematics.core.geometry import expand_bbox_xyxy
from semantic_kinematics.core.tracks import Track, TrackSet
from semantic_kinematics.core.video import VideoSource
from semantic_kinematics.track.base import Tracker, register_tracker

__all__ = ["CorrelationConfig", "SimpleCorrelationTracker", "correlation_peak"]

logger = logging.getLogger("semantic_kinematics.track")

#: Template = detection bbox expanded 10 percent (paper setting; frozen).
TEMPLATE_EXPANSION = 1.1


class CorrelationConfig(pydantic.BaseModel):
    """Knobs of the simple correlation tracker (legacy ``method_parameters``)."""

    model_config = pydantic.ConfigDict(extra="forbid")

    #: Search window: detection bbox grown by this many pixels per side.
    search_added_pix: int = 75
    xcorr_iterations: int = pydantic.Field(default=1, ge=1)
    #: Sensor-space speed gate, pixels per second (uses the frame dt).
    velocity_threshold: float = 2000.0
    #: Sensor-space acceleration gate, pixels per second squared.
    acceleration_threshold: float = 15000.0
    #: Accept an unconfirmed correlation peak only above this score.
    xcorr_coef_threshold: float = 0.95
    #: Snap radius (pixels) for associating a peak with a frame-2 detection.
    nearness_threshold: float = 50.0
    #: Reproduce the legacy peak arithmetic, which added the translation into
    #: both the running center and the total (peak = center + 2*translation).
    legacy_peak_arithmetic: bool = False
    #: Reproduce the legacy omission of first-frame seeding (the
    #: ``initializeTrajectories`` result was discarded).
    legacy_no_seed: bool = False
    #: Reproduce the legacy grayscale conversion, which applied BGR weights
    #: to RGB frames (effectively 0.114R + 0.587G + 0.299B) — the channel
    #: swap subtly shifts correlation surfaces on colored debris.
    legacy_grayscale: bool = False


def correlation_peak(
    template: np.ndarray,
    image: np.ndarray,
    center_xy: np.ndarray,
    bbox_xyxy: np.ndarray,
    *,
    pix_add: int = 75,
    iterations: int = 1,
    legacy_arithmetic: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Locate ``template`` in ``image`` near ``bbox_xyxy``.

    Port of the legacy ``getCrossCorrelationPeak``: TM_CCORR_NORMED over a
    search window of the bbox grown by ``pix_add`` per side, peak measured
    relative to the window center. All positions are sensor ``(x, y)``.

    Returns ``(peak_xy, total_translation_xy, score)``. With
    ``legacy_arithmetic`` the peak reproduces the original bug,
    ``center + 2*translation``; the default is the fixed
    ``center + translation``.
    """
    template_h, template_w = template.shape[:2]
    x0 = int(max(0.0, float(bbox_xyxy[0]) - pix_add))
    y0 = int(max(0.0, float(bbox_xyxy[1]) - pix_add))
    x1 = int(float(bbox_xyxy[2]) + pix_add)
    y1 = int(float(bbox_xyxy[3]) + pix_add)
    window = image[y0:y1, x0:x1]
    window_h, window_w = window.shape[:2]
    if min(template_h, template_w) == 0 or window_h < template_h \
            or window_w < template_w:
        raise ValueError(
            f"search window {window_w}x{window_h} cannot hold the "
            f"{template_w}x{template_h} template"
        )
    window_center = np.array([window_w / 2.0, window_h / 2.0])

    def match() -> tuple[np.ndarray, float]:
        result = cv2.matchTemplate(window, template, cv2.TM_CCORR_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)  # max_loc is (x, y)
        peak = np.array(
            [max_loc[0] + template_w / 2.0, max_loc[1] + template_h / 2.0]
        )
        return peak - window_center, float(max_val)

    # The window never moves between iterations (legacy behavior), so extra
    # iterations re-measure the same translation.
    center = np.asarray(center_xy, dtype=np.float64).copy()
    total = np.zeros(2)
    score = 0.0
    for _ in range(iterations):
        translation, score = match()
        total = total + translation
        center = center + translation
    peak_xy = center + total if legacy_arithmetic else center
    return peak_xy, total, score


class _OpenTrack:
    """Mutable per-track accumulator used only while the tracker runs."""

    __slots__ = ("frames", "positions")

    def __init__(self, xy: np.ndarray, frame: int) -> None:
        self.positions: list[np.ndarray] = [np.asarray(xy, dtype=np.float64)]
        self.frames: list[int] = [int(frame)]

    def append(self, xy: np.ndarray, frame: int) -> None:
        self.positions.append(np.asarray(xy, dtype=np.float64))
        self.frames.append(int(frame))

    def __len__(self) -> int:
        return len(self.frames)


@register_tracker
class SimpleCorrelationTracker(Tracker):
    """Cross-correlation tracker over consecutive frame pairs."""

    name = "simple_correlation"
    config_model = CorrelationConfig

    def track(self, video: VideoSource, detections: DetectionSet) -> TrackSet:
        cfg: CorrelationConfig = self.config
        dt = 1.0 / detections.frame_rate
        by_frame = {fd.frame_index: fd for fd in detections}
        open_tracks: list[_OpenTrack] = []
        seeded = cfg.legacy_no_seed
        first_frame: int | None = None
        last_frame = 0

        for index, frame1, frame2 in video.pairs():
            if first_frame is None:
                first_frame = index
            last_frame = index + 1
            dets1 = by_frame.get(index)
            dets2 = by_frame.get(index + 1)

            # Fixed legacy bug: seed tracks from the first processed frame's
            # detections (the legacy seeding result was discarded).
            if dets1 is not None and not seeded:
                for xy in dets1.centroids_xy:
                    open_tracks.append(_OpenTrack(xy, index))
                seeded = True

            if dets1 is None or dets2 is None:
                # Legacy skipped both processing and the per-step cull here.
                continue
            if len(dets1) and len(dets2):
                # legacy_grayscale: the original applied BGR2GRAY to frames
                # stored as RGB, swapping the R/B weights.
                code = (cv2.COLOR_BGR2GRAY if cfg.legacy_grayscale
                        else cv2.COLOR_RGB2GRAY)
                gray1 = cv2.cvtColor(frame1, code)
                gray2 = cv2.cvtColor(frame2, code)
                peaks = self._peak_candidates(gray1, gray2, dets1)
                valid = self._validate(peaks, dets2, dt)
                self._update_tracks(open_tracks, valid, index, dt)
            open_tracks = self._cull(open_tracks, active_frame=index + 1)

        open_tracks = [t for t in open_tracks if len(t) >= self.min_track_length]
        if first_frame is None:
            first_frame = last_frame = video.frame_range[0]
        tracks = tuple(
            Track(
                track_id=k,
                frames=np.array(t.frames, dtype=np.int64),
                positions=np.array(t.positions, dtype=np.float64).reshape(-1, 2),
            )
            for k, t in enumerate(open_tracks)
        )
        logger.info(
            "simple_correlation: %d tracks over frames %d..%d",
            len(tracks), first_frame, last_frame,
        )
        return TrackSet(
            tracks=tracks,
            space="sensor",
            frame_rate=detections.frame_rate,
            frame_range=(first_frame, last_frame),
        )

    def _peak_candidates(
        self,
        gray1: np.ndarray,
        gray2: np.ndarray,
        dets1: FrameDetections,
    ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Port of ``checkMasks``: one correlation proposal per detection."""
        cfg: CorrelationConfig = self.config
        image_shape = gray1.shape
        peaks: list[tuple[np.ndarray, np.ndarray, float]] = []
        for j in range(len(dets1)):
            bbox = dets1.bboxes_xyxy[j]
            pos = dets1.centroids_xy[j]
            tx0, ty0, tx1, ty1 = expand_bbox_xyxy(
                bbox, TEMPLATE_EXPANSION, image_shape
            )
            template = gray1[ty0:ty1, tx0:tx1]
            try:
                peak_xy, _, score = correlation_peak(
                    template, gray2, pos, bbox,
                    pix_add=cfg.search_added_pix,
                    iterations=cfg.xcorr_iterations,
                    legacy_arithmetic=cfg.legacy_peak_arithmetic,
                )
            except (ValueError, cv2.error):
                # Legacy skipped detections whose correlation failed
                # (degenerate template or window).
                logger.debug("correlation failed for detection %d; skipped", j)
                continue
            peaks.append((peak_xy, np.asarray(pos, dtype=np.float64), score))
        return peaks

    def _validate(
        self,
        peaks: list[tuple[np.ndarray, np.ndarray, float]],
        dets2: FrameDetections,
        dt: float,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Port of ``validateCircles``, precedence preserved exactly.

        Velocity gate first; then snap to the nearest frame-2 detection
        within ``nearness_threshold``; else accept the raw peak when the
        correlation score clears ``xcorr_coef_threshold``.
        """
        cfg: CorrelationConfig = self.config
        points = dets2.centroids_xy
        tree = KDTree(points)
        valid: list[tuple[np.ndarray, np.ndarray]] = []
        for peak_xy, old_xy, score in peaks:
            _, nn_index = tree.query(peak_xy)
            nearest = np.asarray(points[int(nn_index)], dtype=np.float64)
            if np.linalg.norm((peak_xy - old_xy) / dt) < cfg.velocity_threshold:
                if np.linalg.norm(peak_xy - nearest) < cfg.nearness_threshold:
                    valid.append((nearest.copy(), old_xy))
                elif score > cfg.xcorr_coef_threshold:
                    valid.append((peak_xy, old_xy))
        return valid

    def _update_tracks(
        self,
        open_tracks: list[_OpenTrack],
        valid: list[tuple[np.ndarray, np.ndarray]],
        frame_number: int,
        dt: float,
    ) -> None:
        """Port of the legacy per-step for/else update loop.

        A validated association extends the first open track that ends at
        this frame near its old position and passes the acceleration gate;
        otherwise it seeds a new two-point track — including when a matching
        track was rejected by the acceleration gate (legacy behavior).
        Length-1 tracks (first-frame seeds) extend without the gate, which
        needs two prior points.
        """
        cfg: CorrelationConfig = self.config
        created: list[tuple[np.ndarray, np.ndarray]] = []
        for new_xy, old_xy in valid:
            extended = False
            for trk in open_tracks:
                if trk.frames[-1] != frame_number:
                    continue
                if np.linalg.norm(trk.positions[-1] - old_xy) \
                        >= cfg.nearness_threshold:
                    continue
                if len(trk) > 1:
                    acc = np.linalg.norm(
                        (new_xy - 2.0 * trk.positions[-1] + trk.positions[-2])
                        / dt**2
                    )
                    if acc >= cfg.acceleration_threshold:
                        continue
                trk.append(new_xy, frame_number + 1)
                extended = True
                break
            if not extended:
                created.append((new_xy, old_xy))
        for new_xy, old_xy in created:
            trk = _OpenTrack(old_xy, frame_number)
            trk.append(new_xy, frame_number + 1)
            open_tracks.append(trk)

    def _cull(
        self, open_tracks: list[_OpenTrack], *, active_frame: int
    ) -> list[_OpenTrack]:
        """Per-step cull: drop short tracks unless active in this frame."""
        return [
            t for t in open_tracks
            if len(t) >= self.min_track_length or t.frames[-1] == active_frame
        ]
