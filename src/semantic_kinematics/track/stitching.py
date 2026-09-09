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

Gaps are filled by linear interpolation, the 2024 convention, and the filled
samples are flagged ``observed=False`` on the resulting track: on this run
the fill is 10% of all samples, and an analysis that selects tracers
"present at every frame" would otherwise be selecting invented ones.
Tolerances are in sensor pixels and pixels/frame; the transform runs in
sensor space, before calibration, like the legacy merge.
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
    #: Endpoint velocity disagreement gate, px/frame. Measured on the
    #: TurtlePonds run, a genuinely continuous fragment's velocity changes by
    #: 0.60 px/frame at the 99th percentile across a 30-frame lag, and 99% of
    #: fragments never exceed 2.5 px/frame of speed at all — so the 2.5 this
    #: defaulted to admitted two fragments moving in opposite directions and
    #: gated nothing. 1.0 keeps a 1.7x margin over the natural spread.
    dv_max: float = 1.0
    #: Samples in the endpoint linear velocity fit.
    fit_samples: int = 8
    #: Upper bound on chain-joining passes.
    max_passes: int = 12


def _endpoint_states(work, *, tail: bool, m: int):
    """Endpoint position and the linear velocity of the last ``m`` samples.

    The velocity is fitted on *measured* samples only. A previous pass's gap
    fill is a straight line by construction, so fitting through it reports a
    velocity the data never supplied — and that velocity then decides the
    next pass's joins.
    """
    positions, velocities = [], []
    for frames, pos, obs, _ in work:
        keep = np.flatnonzero(obs)
        if keep.size == 0:                      # wholly invented; cannot happen
            keep = np.arange(frames.size)       # from stitching, but be safe
        sel = keep[-m:] if tail else keep[:m]
        seg = pos[sel]
        fr = frames[sel].astype(np.float64)
        if sel.size >= 2:
            v = np.array([np.polyfit(fr, seg[:, 0], 1)[0],
                          np.polyfit(fr, seg[:, 1], 1)[0]])
        else:
            v = np.zeros(2)
        positions.append(pos[-1] if tail else pos[0])
        velocities.append(v)
    return np.asarray(positions), np.asarray(velocities)


def _join_chain(parts):
    frames = [parts[0][0]]
    positions = [parts[0][1]]
    observed = [parts[0][2]]
    for (f_prev, p_prev, _, _), (f_next, p_next, o_next, _) in zip(
            parts, parts[1:], strict=False):
        gap = np.arange(f_prev[-1] + 1, f_next[0])
        if gap.size:
            alpha = ((gap - f_prev[-1]) / (f_next[0] - f_prev[-1]))[:, None]
            positions.append(p_prev[-1] + alpha * (p_next[0] - p_prev[-1]))
            frames.append(gap)
            observed.append(np.zeros(gap.size, dtype=bool))
        frames.append(f_next)
        positions.append(p_next)
        observed.append(o_next)
    return (np.concatenate(frames), np.vstack(positions),
            np.concatenate(observed), parts[0][3])


def stitch_tracks(tracks: TrackSet, config: StitchConfig) -> tuple[TrackSet, int]:
    """Returns the stitched set and the number of joins performed."""
    from scipy.spatial import cKDTree

    work = [(t.frames.copy(), t.positions.copy(), t.observed_mask.copy(),
             t.track_id) for t in tracks]
    total_joins = 0
    for _ in range(config.max_passes):
        ends_t = np.array([int(f[-1]) for f, _, _, _ in work])
        starts_t = np.array([int(f[0]) for f, _, _, _ in work])
        tail_p, tail_v = _endpoint_states(work, tail=True,
                                          m=config.fit_samples)
        head_p, head_v = _endpoint_states(work, tail=False,
                                          m=config.fit_samples)
        tree = cKDTree(head_p)
        # The gate below compares each head against the tail's forward
        # EXTRAPOLATION, tail_p + tail_v * gap, so the search ball has to
        # reach that far. A ball around tail_p alone hides every
        # continuation of a fragment moving faster than radius/gap px per
        # frame — a bias against exactly the fast tracers in shear layers
        # and vortex edges. The ball below is a superset; the gates filter.
        span = config.tol0 + config.tol_per_frame * config.gap_max
        reach = span + config.gap_max * np.linalg.norm(tail_v, axis=1)
        candidates = []
        for i in range(len(work)):
            for j in tree.query_ball_point(tail_p[i], float(reach[i])):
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
    stitched = [Track(track_id=tid, frames=f, positions=p,
                      observed=None if o.all() else o)
                for f, p, o, tid in work]
    return tracks.with_tracks(stitched), total_joins


@register_transform
class StitchTransform(TrackTransform):
    """Registry entry: ``{scheme: stitch, params: {...}}`` in postprocess."""

    name = "stitch"
    config_model = StitchConfig
    space = "sensor"

    def __call__(self, tracks: TrackSet) -> TrackSet:
        stitched, joins = stitch_tracks(tracks, self.config)
        filled = sum(t.n_interpolated for t in stitched)
        total = sum(len(t) for t in stitched)
        logger.info(
            "stitch: %d tracks in, %d out (%d joins); %d of %d samples are "
            "interpolated gap fill (%.1f%%), flagged observed=False",
            len(tracks), len(stitched), joins, filled, total,
            100.0 * filled / max(total, 1),
        )
        return stitched
