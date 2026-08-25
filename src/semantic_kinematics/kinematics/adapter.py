"""Bridge from ragged tracks to lgr's dense trajectory arrays.

:class:`~semantic_kinematics.core.tracks.TrackSet` is ragged and
identity-preserving; the lgr array API wants one dense
``(n_particles, n_times, dim)`` block with an observation mask. This module
owns exactly that translation — plus the legacy finite-time windowing rule —
so the engine can stay a thin composition of lgr calls and every
frame-to-time convention lives in one place.

Windowing replicates the legacy ``computeMetrics`` accumulation loop
(``while T <= Tmax + 0.001``): a window starting at time index ``i`` ends at
the smallest index ``j`` whose elapsed time *strictly exceeds*
``window_time + 1e-3``. Two consequences are inherited deliberately: an
exactly reachable horizon overshoots by one step (the legacy loop kept
accumulating on equality), and a start whose accumulation runs off the end of
the record produces no window at all. The legacy code instead computed
degenerate values for those tail starts (an ``FTLE`` denominator of
``Tmax + 100``); excluding them is the intended behavior, not an oversight.
"""

from __future__ import annotations

import logging

import numpy as np
from lgr.array_api import TrajectoryData, as_trajectory_data

from semantic_kinematics.core.tracks import TrackSet

__all__ = ["analysis_windows", "to_trajectory_data"]

logger = logging.getLogger("semantic_kinematics.kinematics")

#: The epsilon from the legacy ``while T <= Tmax + 0.001`` window loop.
WINDOW_EPSILON = 1e-3


def to_trajectory_data(
    tracks: TrackSet,
    *,
    t_range: tuple[float, float] | None = None,
) -> TrajectoryData:
    """Densify a :class:`TrackSet` into an lgr :class:`TrajectoryData`.

    The time axis is the union of all observed frame indices divided by
    ``tracks.frame_rate``, clipped to ``t_range`` (inclusive on both ends,
    matching the legacy ``generateDF`` filter). Positions are NaN wherever a
    track is unobserved, with the corresponding ``observed_mask`` entry
    false. Tracks with fewer than two in-range samples cannot support a
    single deformation pair and are dropped (the legacy ``len(p.pos) > 1``
    rule) — and, matching the legacy filter ORDER, dropped tracks
    contribute nothing to the union time axis either: a spurious
    single-detection track must not insert a phantom time column that would
    invalidate every deformation pair crossing it. The surviving
    ``track_id`` order is recorded in ``metadata["track_ids"]`` so metric
    rows stay attributable.
    """
    if tracks.frame_rate <= 0:
        raise ValueError(f"frame_rate must be positive, got {tracks.frame_rate}")
    if tracks.n_tracks == 0:
        raise ValueError("TrackSet is empty; nothing to analyze")

    frame_rate = float(tracks.frame_rate)
    if t_range is not None:
        lo, hi = float(t_range[0]), float(t_range[1])
        if hi <= lo:
            raise ValueError(f"t_range must satisfy lo < hi, got {t_range}")

    # Filter BEFORE building the time axis (legacy generateDF order).
    kept: list[tuple[np.ndarray, np.ndarray, int]] = []  # (frames, pos, id)
    for track in tracks:
        track_times = track.frames.astype(np.float64) / frame_rate
        if t_range is None:
            in_range = np.ones(track_times.size, dtype=bool)
        else:
            in_range = (track_times >= lo) & (track_times <= hi)
        if int(in_range.sum()) < 2:
            continue
        kept.append((track.frames[in_range], track.positions[in_range],
                     int(track.track_id)))
    if not kept:
        raise ValueError(
            "no track has two or more samples inside the analysis time range"
        )

    all_frames = np.unique(np.concatenate([frames for frames, _, _ in kept]))
    # Convention: every time value in this module is `frame / frame_rate`,
    # computed with the one shared float64 divide. Identical integer frames
    # therefore produce bit-identical floats, so exact searchsorted matches
    # are guaranteed; the isclose check below guards the contract.
    times = all_frames.astype(np.float64) / frame_rate

    kept_ids: list[int] = []
    rows: list[tuple[np.ndarray, np.ndarray]] = []  # (column indices, positions)
    for frames, track_positions, track_id in kept:
        sample_times = frames.astype(np.float64) / frame_rate
        cols = np.searchsorted(times, sample_times)
        if np.any(cols >= times.size) or not np.all(
            np.isclose(times[np.minimum(cols, times.size - 1)], sample_times,
                       rtol=1e-9, atol=0.0)
        ):
            raise RuntimeError(
                f"track {track_id}: observed times failed to match the "
                "union time axis; frame/frame_rate conventions have diverged"
            )
        kept_ids.append(track_id)
        rows.append((cols, track_positions))

    n_tracks = len(rows)
    positions = np.full((n_tracks, times.size, 2), np.nan, dtype=np.float64)
    observed = np.zeros((n_tracks, times.size), dtype=bool)
    for row, (cols, pos) in enumerate(rows):
        positions[row, cols, :] = pos
        observed[row, cols] = True

    dropped = tracks.n_tracks - n_tracks
    if dropped:
        logger.info("dropped %d track(s) with fewer than 2 in-range samples",
                    dropped)

    return as_trajectory_data(
        positions,
        times,
        observed,
        metadata={
            "track_ids": tuple(kept_ids),
            "frame_rate": frame_rate,
            "space": tracks.space,
        },
    )


def analysis_windows(
    times: np.ndarray,
    window_time: float,
) -> tuple[tuple[int, int], ...]:
    """Finite-time analysis windows over ``times`` (legacy Tmax semantics).

    Returns ``(i, j)`` time-index pairs: the window starting at ``times[i]``
    spans the consecutive deformation pairs ``i .. j-1`` and ends at
    ``times[j]``, where ``j`` is the smallest index with
    ``times[j] - times[i]`` strictly greater than ``window_time`` plus the
    legacy ``1e-3`` epsilon (see the module docstring). Starts with no such
    ``j`` inside the record are excluded.
    """
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1:
        raise ValueError(f"times must be 1-D, got shape {times.shape}")
    if times.size > 1 and not np.all(np.diff(times) > 0):
        raise ValueError("times must be strictly increasing")
    if window_time <= 0:
        raise ValueError(f"window_time must be positive, got {window_time}")

    horizon = float(window_time) + WINDOW_EPSILON
    # First j with times[j] > times[i] + horizon — the strict inequality is
    # the legacy loop's exit condition (`while T <= Tmax + 0.001` keeps
    # accumulating on equality).
    ends = np.searchsorted(times, times + horizon, side="right")
    return tuple(
        (int(i), int(j)) for i, j in enumerate(ends) if j < times.size
    )
