"""Global symmetric track stitching.

The 2024 merge walked tracks one at a time with a 6-frame look-ahead; on
the TurtlePonds production run it resolved 34% of the obvious continuation
pairs. This transform instead ranks ALL candidate (end -> start) joins by a
symmetric cost — the forward extrapolation of the earlier fragment and the
backward extrapolation of the later one must BOTH land within a gap-scaled
tolerance, and endpoint velocities must agree — then accepts them one-to-one
in global cost order, iterating so chains re-join. Measured on the same
run: 97.7% of the continuation deficit resolved, 8-second persisters
87 -> 147, at ~6x the speed of the legacy queue (see scripts/merge_lab.py
for the harness and the over-merge guard metrics).

Gaps are filled by linear interpolation, the 2024 convention. Tolerances
are in sensor pixels and pixels/frame; the transform runs in sensor space,
before calibration, like the legacy merge.
"""

from __future__ import annotations

import logging

import numpy as np
import pydantic

from semantic_kinematics.core.tracks import Track, TrackSet
from semantic_kinematics.track.base import TrackTransform, register_transform

__all__ = ["StitchConfig", "StitchTransform", "stitch_tracks"]

logger = logging.getLogger("semantic_kinematics.track")


class StitchConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")

    #: Largest bridgeable gap, frames.
    gap_max: int = 30
    #: Extrapolation tolerance at gap 1, px.
    tol0: float = 4.0
    #: Tolerance growth per gap frame, px.
    tol_per_frame: float = 1.0
    #: Endpoint velocity disagreement gate, px/frame.
    dv_max: float = 2.5
    #: Samples in the endpoint linear velocity fit.
    fit_samples: int = 8
    #: Upper bound on chain-joining passes.
    max_passes: int = 12


def _endpoint_states(work, *, tail: bool, m: int):
    positions, velocities = [], []
    for frames, pos, _ in work:
        n = min(m, len(frames))
        seg = pos[-n:] if tail else pos[:n]
        fr = (frames[-n:] if tail else frames[:n]).astype(np.float64)
        if n >= 2:
            v = np.array([np.polyfit(fr, seg[:, 0], 1)[0],
                          np.polyfit(fr, seg[:, 1], 1)[0]])
        else:
            v = np.zeros(2)
        positions.append(seg[-1] if tail else seg[0])
        velocities.append(v)
    return np.asarray(positions), np.asarray(velocities)


def _join_chain(parts):
    frames = [parts[0][0]]
    positions = [parts[0][1]]
    for (f_prev, p_prev, _), (f_next, p_next, _) in zip(parts, parts[1:],
                                                        strict=False):
        gap = np.arange(f_prev[-1] + 1, f_next[0])
        if gap.size:
            alpha = ((gap - f_prev[-1]) / (f_next[0] - f_prev[-1]))[:, None]
            positions.append(p_prev[-1] + alpha * (p_next[0] - p_prev[-1]))
            frames.append(gap)
        frames.append(f_next)
        positions.append(p_next)
    return (np.concatenate(frames), np.vstack(positions), parts[0][2])


def stitch_tracks(tracks: TrackSet, config: StitchConfig) -> tuple[TrackSet, int]:
    """Returns the stitched set and the number of joins performed."""
    from scipy.spatial import cKDTree

    work = [(t.frames.copy(), t.positions.copy(), t.track_id) for t in tracks]
    total_joins = 0
    for _ in range(config.max_passes):
        ends_t = np.array([int(f[-1]) for f, _, _ in work])
        starts_t = np.array([int(f[0]) for f, _, _ in work])
        tail_p, tail_v = _endpoint_states(work, tail=True,
                                          m=config.fit_samples)
        head_p, head_v = _endpoint_states(work, tail=False,
                                          m=config.fit_samples)
        tree = cKDTree(head_p)
        radius = config.tol0 + config.tol_per_frame * config.gap_max
        candidates = []
        for i in range(len(work)):
            for j in tree.query_ball_point(tail_p[i], radius):
                gap = starts_t[j] - ends_t[i]
                if gap < 1 or gap > config.gap_max or i == j:
                    continue
                tol = config.tol0 + config.tol_per_frame * gap
                fwd_miss = np.linalg.norm(
                    tail_p[i] + tail_v[i] * gap - head_p[j])
                bwd_miss = np.linalg.norm(
                    head_p[j] - head_v[j] * gap - tail_p[i])
                dv = np.linalg.norm(tail_v[i] - head_v[j])
                if fwd_miss > tol or bwd_miss > tol or dv > config.dv_max:
                    continue
                candidates.append((fwd_miss + bwd_miss + dv * gap, i, j))
        if not candidates:
            break
        candidates.sort()
        used_end = np.zeros(len(work), dtype=bool)
        used_start = np.zeros(len(work), dtype=bool)
        joins = []
        for _, i, j in candidates:
            if used_end[i] or used_start[j]:
                continue
            joins.append((i, j))
            used_end[i] = used_start[j] = True
        if not joins:
            break
        successor = dict(joins)
        has_predecessor = {j for _, j in joins}
        merged, consumed = [], set()
        for i in range(len(work)):
            if i in consumed or i in has_predecessor:
                continue
            chain = [i]
            while chain[-1] in successor:
                chain.append(successor[chain[-1]])
            consumed.update(chain)
            if len(chain) == 1:
                merged.append(work[i])
            else:
                merged.append(_join_chain([work[c] for c in chain]))
                total_joins += len(chain) - 1
        work = merged
    stitched = [Track(track_id=tid, frames=f, positions=p)
                for f, p, tid in work]
    return tracks.with_tracks(stitched), total_joins


@register_transform
class StitchTransform(TrackTransform):
    """Registry entry: ``{scheme: stitch, params: {...}}`` in postprocess."""

    name = "stitch"
    config_model = StitchConfig
    space = "sensor"

    def __call__(self, tracks: TrackSet) -> TrackSet:
        stitched, joins = stitch_tracks(tracks, self.config)
        logger.info("stitch: %d tracks in, %d out (%d joins)",
                    len(tracks), len(stitched), joins)
        return stitched
