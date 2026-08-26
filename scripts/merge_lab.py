"""Merge laboratory: evaluate trajectory-joining strategies on real tracks.

Ground truth does not exist, so quality is measured by proxies that punish
both under- and over-merging:

- track-length distribution and the persister count for an 8 s window
  (the quantity that actually limits composed analyses);
- the CONTINUATION DEFICIT: how many (end -> start) pairs remain that look
  like obvious continuations (symmetric linear extrapolation agreement
  within a gap-scaled tolerance) — missed merges leave these behind;
- the SEAM KINK distribution: the peak per-track acceleration, which wrong
  merges inflate (a bad join is a velocity discontinuity).

Contenders: the 2024 polynomial-queue merge at several parameter settings,
and a globally cost-ordered symmetric stitcher (candidates ranked by
forward+backward extrapolation disagreement across ALL pairs, accepted
one-to-one in cost order, iterated so chains re-join; linear gap fill).

Usage:
    python scripts/merge_lab.py <config.yaml> --raw-key <track key without merge>
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

WINDOW_S = 8.0


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def track_stats(tracks, fps: float, *, gap_max: int = 30,
                tol0: float = 6.0, tol_per_frame: float = 1.5,
                dv_max: float = 3.0):
    """Quality metrics for one candidate TrackSet (sensor space)."""
    from scipy.spatial import cKDTree

    lengths = np.array([len(t) for t in tracks], dtype=np.int64)
    window_frames = int(round(WINDOW_S * fps))
    last = max(int(t.frames[-1]) for t in tracks) - window_frames
    persisters = 0
    for f0 in range(0, max(last, 1), int(fps)):
        n = sum(1 for t in tracks
                if t.frames[0] <= f0 and t.frames[-1] >= f0 + window_frames
                and _covers(t.frames, f0, f0 + window_frames))
        persisters = max(persisters, n)

    # Continuation deficit: symmetric-extrapolation matches left unmerged.
    ends_t = np.array([int(t.frames[-1]) for t in tracks])
    ends_p, ends_v = _end_states(tracks, tail=True)
    starts_t = np.array([int(t.frames[0]) for t in tracks])
    starts_p, starts_v = _end_states(tracks, tail=False)
    deficit = 0
    tree = cKDTree(starts_p)
    for i in range(len(tracks)):
        gap_ok = (starts_t > ends_t[i]) & (starts_t <= ends_t[i] + gap_max)
        if not gap_ok.any():
            continue
        for j in tree.query_ball_point(ends_p[i], tol0 + tol_per_frame * gap_max):
            if not gap_ok[j]:
                continue
            g = starts_t[j] - ends_t[i]
            tol = tol0 + tol_per_frame * g
            fwd = ends_p[i] + ends_v[i] * g
            bwd = starts_p[j] - starts_v[j] * g
            if (np.linalg.norm(fwd - starts_p[j]) <= tol
                    and np.linalg.norm(bwd - ends_p[i]) <= tol
                    and np.linalg.norm(ends_v[i] - starts_v[j]) <= dv_max):
                deficit += 1
                break

    # Seam kinks: peak second difference (px/frame^2) per track, long tracks.
    kinks = []
    for t in tracks:
        if len(t) < 5:
            continue
        acc = np.diff(t.positions, n=2, axis=0)
        kinks.append(float(np.max(np.linalg.norm(acc, axis=1))))
    kinks = np.array(kinks) if kinks else np.array([np.nan])

    return {
        "n_tracks": len(tracks),
        "median_len": float(np.median(lengths)),
        "p90_len": float(np.percentile(lengths, 90)),
        "max_len": int(lengths.max()),
        "persisters_8s": persisters,
        "continuation_deficit": deficit,
        "kink_p95": float(np.nanpercentile(kinks, 95)),
        "kink_p99": float(np.nanpercentile(kinks, 99)),
    }


def _covers(frames: np.ndarray, f0: int, f1: int) -> bool:
    i0 = np.searchsorted(frames, f0)
    i1 = np.searchsorted(frames, f1)
    seg = frames[i0:i1 + 1]
    return bool(seg.size == f1 - f0 + 1 and seg[0] == f0 and seg[-1] == f1)


def _end_states(tracks, *, tail: bool, m: int = 8):
    """Endpoint position and per-frame velocity from a short linear fit."""
    positions, velocities = [], []
    for t in tracks:
        n = min(m, len(t))
        seg = t.positions[-n:] if tail else t.positions[:n]
        frames = (t.frames[-n:] if tail else t.frames[:n]).astype(np.float64)
        if n >= 2:
            v = np.array([np.polyfit(frames, seg[:, 0], 1)[0],
                          np.polyfit(frames, seg[:, 1], 1)[0]])
        else:
            v = np.zeros(2)
        positions.append(seg[-1] if tail else seg[0])
        velocities.append(v)
    return np.asarray(positions), np.asarray(velocities)


# --------------------------------------------------------------------------
# the symmetric global stitcher
# --------------------------------------------------------------------------

def stitch_tracks(tracks, *, gap_max: int = 30, tol0: float = 4.0,
                  tol_per_frame: float = 1.0, dv_max: float = 2.5,
                  max_passes: int = 12):
    """Globally cost-ordered one-to-one stitching, iterated for chains.

    A candidate (end i -> start j) must satisfy, for gap g frames:
    forward extrapolation of i lands within tol(g) of j's start, backward
    extrapolation of j lands within tol(g) of i's end, and the endpoint
    velocities agree within dv_max px/frame. Cost = the two extrapolation
    misses plus the velocity mismatch scaled by the gap; candidates are
    accepted strictly in global cost order, each end and start used once
    per pass. Joined gaps are filled linearly (the 2024 convention).
    """
    from scipy.spatial import cKDTree

    from semantic_kinematics.core.tracks import Track

    work = [(t.frames.copy(), t.positions.copy(), t.track_id) for t in tracks]
    total_joins = 0
    for _ in range(max_passes):
        ends_t = np.array([int(f[-1]) for f, _, _ in work])
        starts_t = np.array([int(f[0]) for f, _, _ in work])
        tails = _seg_states(work, tail=True)
        heads = _seg_states(work, tail=False)
        tree = cKDTree(heads[0])
        radius = tol0 + tol_per_frame * gap_max
        candidates = []
        for i in range(len(work)):
            for j in tree.query_ball_point(tails[0][i], radius):
                g = starts_t[j] - ends_t[i]
                if g < 1 or g > gap_max or i == j:
                    continue
                tol = tol0 + tol_per_frame * g
                fwd_miss = np.linalg.norm(
                    tails[0][i] + tails[1][i] * g - heads[0][j])
                bwd_miss = np.linalg.norm(
                    heads[0][j] - heads[1][j] * g - tails[0][i])
                dv = np.linalg.norm(tails[1][i] - heads[1][j])
                if fwd_miss > tol or bwd_miss > tol or dv > dv_max:
                    continue
                candidates.append((fwd_miss + bwd_miss + dv * g, i, j))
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
        # Build chains: follow i -> j links transitively within this pass.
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


def _seg_states(work, *, tail: bool, m: int = 8):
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


# --------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--raw-key", required=True,
                        help="track artifact key WITHOUT merge applied")
    args = parser.parse_args()

    from semantic_kinematics.config import load_config
    from semantic_kinematics.config.models import SchemeConfig
    from semantic_kinematics.pipeline import ArtifactStore
    from semantic_kinematics.pipeline.io import load_tracks
    from semantic_kinematics.track import build_transform

    config = load_config(args.config)
    store = ArtifactStore(config.artifacts_dir / config.name)
    sensor, _ = load_tracks(
        store.stage_dir("track", args.raw_key) / "tracks.parquet")
    fps = sensor.frame_rate
    print(f"raw input: {len(sensor)} tracks at {fps:g} fps\n")

    def legacy(n_steps, poly, acc, label):
        merge = build_transform(SchemeConfig(scheme="merge", params={
            "n_steps": n_steps, "polynomial_order": poly,
            "acc_threshold": acc}))
        t0 = time.perf_counter()
        out = merge(sensor)
        return label, out, time.perf_counter() - t0

    contenders = [("raw (no merge)", sensor, 0.0)]
    contenders.append(legacy(6, 3, 4000, "2024 merge (6, 3, 4000)"))
    contenders.append(legacy(15, 3, 4000, "2024 merge, n_steps 15"))
    contenders.append(legacy(30, 3, 8000, "2024 merge, n_steps 30, acc 8000"))
    for gap_max, tol0, tpf, dv in [(15, 4.0, 1.0, 2.5),
                                   (30, 4.0, 1.0, 2.5),
                                   (30, 6.0, 1.5, 4.0)]:
        t0 = time.perf_counter()
        stitched, joins = stitch_tracks(sensor, gap_max=gap_max, tol0=tol0,
                                        tol_per_frame=tpf, dv_max=dv)
        contenders.append((f"stitch (gap {gap_max}, tol {tol0}+{tpf}g, "
                           f"dv {dv}) [{joins} joins]",
                           stitched, time.perf_counter() - t0))

    header = (f"{'contender':<46} {'tracks':>7} {'med':>5} {'p90':>5} "
              f"{'max':>5} {'8s-persist':>10} {'deficit':>8} "
              f"{'kink95':>7} {'kink99':>7} {'s':>6}")
    print(header)
    print("-" * len(header))
    for label, candidate, elapsed in contenders:
        stats = track_stats(candidate, fps)
        print(f"{label:<46} {stats['n_tracks']:>7} {stats['median_len']:>5.0f} "
              f"{stats['p90_len']:>5.0f} {stats['max_len']:>5} "
              f"{stats['persisters_8s']:>10} "
              f"{stats['continuation_deficit']:>8} {stats['kink_p95']:>7.2f} "
              f"{stats['kink_p99']:>7.2f} {elapsed:>6.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
