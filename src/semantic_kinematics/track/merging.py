"""Trajectory merging: rejoin tracks the tracker broke at occlusions.

Port of ``legacy/src/Trajectory/merge_trajectories.py``. The algorithm is a
queue over tracks grouped by start frame: each track extrapolates its recent
motion (``np.polyfit`` over the last ``min(15, len)`` samples), looks up the
``k = min(4, n)`` nearest candidate start points with a KD-tree, rejects
velocity-infeasible joins, linearly interpolates the gap, and adopts the
candidate whose interpolated junction has the smallest maximum acceleration —
provided it clears ``acc_threshold``. Merged tracks re-enter the queue so
chains of fragments collapse in one pass.

Two legacy quirks are handled explicitly rather than silently:

- The y-polynomial was fit over only ``polyorder + 1`` samples (a typo).
  Default fixed; ``legacy_fit_window=True`` reproduces it.
- The gap interpolation places the candidate one step later than the true
  frame gap, so the merged position at the candidate's first frame is the
  last ramp sample rather than the candidate's own first position. This is
  *preserved* (it shapes every merged junction the paper produced).
"""

from __future__ import annotations

import logging

import numpy as np
import pydantic
from scipy.interpolate import interp1d
from scipy.spatial import KDTree

from semantic_kinematics.core.tracks import Track, TrackSet
from semantic_kinematics.track.base import TrackTransform, register_transform

__all__ = ["MergeConfig", "MergeTransform"]

logger = logging.getLogger("semantic_kinematics.track")


class MergeConfig(pydantic.BaseModel):
    """Knobs of the merge pass (legacy ``merge_parameters``)."""

    model_config = pydantic.ConfigDict(extra="forbid")

    #: Maximum look-ahead, in observed-frame steps, for a continuation.
    n_steps: int = 6
    polynomial_order: int = 3
    #: Reject a join whose interpolated junction exceeds this acceleration.
    acc_threshold: float = 10000.0
    #: Reproduce the legacy typo: fit the y polynomial over only
    #: ``polynomial_order + 1`` samples instead of ``min(15, len)``.
    legacy_fit_window: bool = False


def _evaluate_merge(
    traj: Track,
    candidates: list[Track],
    gap: int,
    polyorder: int,
    acc_threshold: float,
    dt: float,
    *,
    legacy_fit_window: bool,
) -> tuple[Track | None, int]:
    """Port of ``evaluate_merges`` for one (track, candidate-list, gap).

    ``gap`` is the frame gap ``candidate.start_frame - traj.end_frame``
    (all candidates share a start frame). Returns ``(merged, index)`` or
    ``(None, -1)``.
    """
    n1 = len(traj)
    if n1 < 2 or not candidates:
        return None, -1
    t_local = np.arange(n1)
    x = traj.positions[:, 0]
    y = traj.positions[:, 1]

    poly_degree = min(polyorder + 1, n1) - 1
    fit_dist = min(15, n1)
    y_fit = poly_degree + 1 if legacy_fit_window else fit_dist
    x_coeffs = np.polyfit(t_local[-fit_dist:], x[-fit_dist:], poly_degree)
    y_coeffs = np.polyfit(t_local[-y_fit:], y[-y_fit:], poly_degree)
    extrapolated_t = float(n1 - 1 + gap)
    target = np.array([
        np.polyval(x_coeffs, extrapolated_t),
        np.polyval(y_coeffs, extrapolated_t),
    ])

    start_positions = np.array([c.positions[0] for c in candidates])
    tree = KDTree(start_positions)
    k = min(4, len(start_positions))
    _, indices = tree.query(target, k=k)

    min_acceleration = np.inf
    best_idx = -1
    best_gap_positions: np.ndarray | None = None
    best_candidate: Track | None = None

    for idx in np.atleast_1d(indices):
        candidate = candidates[int(idx)]
        n2 = len(candidate)
        if n2 < 2:
            # The legacy interpolation window needs two candidate samples;
            # shorter candidates crashed there, so they are skipped here.
            continue

        # Velocity feasibility (legacy formula; needs >= 2 samples in traj,
        # which n1 >= 2 guarantees).
        vel_new = (candidate.positions[0] - traj.positions[-1]) / (gap * dt)
        avg_len = min(6, n1)
        vel_old = np.mean(
            np.diff(traj.positions[-avg_len:], axis=0), axis=0
        ) / dt
        if np.linalg.norm(vel_new - vel_old) > np.linalg.norm(vel_old):
            continue

        # Legacy local-time axis: the candidate sits at local time
        # n1 + gap, one step later than the true gap — preserved.
        cand_t = n1 + gap + np.arange(n2)
        known_t = np.concatenate((t_local, cand_t)).astype(np.float64)
        known_x = np.concatenate((x, candidate.positions[:, 0]))
        known_y = np.concatenate((y, candidate.positions[:, 1]))
        interp_t = np.arange(n1 - 2, n1 + gap + 1).astype(np.float64)
        gap_x = interp1d(known_t, known_x, kind="linear")(interp_t)
        gap_y = interp1d(known_t, known_y, kind="linear")(interp_t)
        gap_positions = np.column_stack((gap_x, gap_y))

        velocities = np.gradient(gap_positions, axis=0) / dt
        accelerations = np.gradient(velocities, axis=0) / dt
        max_acceleration = float(
            np.max(np.linalg.norm(accelerations, axis=1))
        )
        if max_acceleration < min_acceleration:
            min_acceleration = max_acceleration
            best_idx = int(idx)
            best_gap_positions = gap_positions
            best_candidate = candidate

    if min_acceleration < acc_threshold:
        frames = np.concatenate((
            traj.frames[:-1],
            traj.frames[-1] + np.arange(gap + 1, dtype=np.int64),
            best_candidate.frames[1:],
        )).astype(np.int64)
        positions = np.vstack((
            traj.positions[:-1],
            best_gap_positions[1:-1],
            best_candidate.positions[1:],
        )).astype(np.float64)
        # The ramp spans the junction inclusively: it overwrites the
        # trajectory's own last sample and the candidate's first with
        # interpolated values (the legacy off-by-one above), so none of
        # that block is a measurement any more.
        observed = np.concatenate((
            traj.observed_mask[:-1],
            np.zeros(gap + 1, dtype=bool),
            best_candidate.observed_mask[1:],
        ))
        merged = Track(
            track_id=traj.track_id, frames=frames, positions=positions,
            observed=None if observed.all() else observed,
        )
        return merged, best_idx
    return None, -1


def _merge_all(
    tracks: list[Track],
    n_steps: int,
    polyorder: int,
    acc_threshold: float,
    dt: float,
    *,
    legacy_fit_window: bool,
) -> list[Track]:
    """Port of ``merge_trajectories``: the start-frame dict and queue."""
    if not tracks:
        return []
    traj_dict: dict[int, list[Track]] = {}
    for t in tracks:
        traj_dict.setdefault(t.start_frame, []).append(t)
    traj_dict = {k: traj_dict[k] for k in sorted(traj_dict)}
    t_vec = sorted({int(f) for t in tracks for f in t.frames})
    last_start = max(traj_dict)
    merged: list[Track] = []

    for start in list(traj_dict):
        queue = traj_dict[start]
        while queue:
            traj = queue.pop(0)
            if traj.end_frame > last_start:
                merged.append(traj)
                continue
            i = t_vec.index(traj.end_frame)
            emitted = False
            merged_this = False
            for n in range(1, n_steps + 1):
                if i + n >= len(t_vec):
                    merged.append(traj)
                    emitted = True
                    break
                next_time = t_vec[i + n]
                candidates = traj_dict.get(next_time)
                if not candidates:
                    continue
                gap = next_time - traj.end_frame
                merged_track, idx = _evaluate_merge(
                    traj, candidates, gap, polyorder, acc_threshold, dt,
                    legacy_fit_window=legacy_fit_window,
                )
                if merged_track is not None:
                    candidates.pop(idx)
                    queue.append(merged_track)
                    merged_this = True
                    break
            # Fixed legacy bug (flagged, not silent): when the last
            # look-ahead step hit a frame where no track starts, the
            # original loop fell through without emitting the trajectory,
            # silently dropping it from the output.
            if not merged_this and not emitted:
                merged.append(traj)
    return merged


@register_transform
class MergeTransform(TrackTransform):
    """Rejoin fragmented tracks; gaps become interpolated integer frames."""

    name = "merge"
    config_model = MergeConfig
    space = "sensor"

    def __call__(self, tracks: TrackSet) -> TrackSet:
        cfg: MergeConfig = self.config
        dt = 1.0 / tracks.frame_rate
        merged = _merge_all(
            list(tracks), cfg.n_steps, cfg.polynomial_order,
            cfg.acc_threshold, dt, legacy_fit_window=cfg.legacy_fit_window,
        )
        filled = sum(t.n_interpolated for t in merged)
        total = sum(len(t) for t in merged)
        logger.info(
            "merge: %d tracks in, %d tracks out; %d of %d samples are "
            "interpolated junction fill (%.1f%%), flagged observed=False",
            len(tracks), len(merged), filled, total,
            100.0 * filled / max(total, 1),
        )
        return tracks.with_tracks(merged)
