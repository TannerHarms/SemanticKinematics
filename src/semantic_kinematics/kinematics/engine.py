"""The kinematics engine: world tracks in, windowed LCS metrics out.

``run_kinematics`` is deliberately a thin composition — adapter, lgr
neighbor search, lgr deformation fit, then the window-metric registry — so
that every scientific decision lives in exactly one inspectable place: time
conventions and windowing in :mod:`.adapter`, regression math in
:mod:`.kernels` and lgr itself, metric math in :mod:`.metrics`. The one
convention applied here is the legacy vorticity sign: metrics are computed
in the standard convention and the ``vort``/``dra`` outputs are negated when
``legacy_vorticity_sign`` asks for parity with the paper-era ``-1**c``
accident (LAVD is invariant under the flip; FTQ/TISM never see the scalar
vorticity).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from lgr.array_api import (
    DeformationResult,
    TrajectoryData,
    build_knn_neighbors,
    fit_deformation,
)
from lgr.regression import fit_library_deformation

from semantic_kinematics.config.models import KinematicsConfig
from semantic_kinematics.core.tracks import TrackSet
from semantic_kinematics.kinematics.adapter import (
    analysis_windows,
    to_trajectory_data,
)
from semantic_kinematics.kinematics.kernels import build_regression
from semantic_kinematics.kinematics.metrics import get_window_metric

__all__ = ["KinematicsResult", "run_kinematics"]

logger = logging.getLogger("semantic_kinematics.kinematics")

#: Metrics that are odd under a global vorticity sign flip.
_SIGN_FLIPPED = frozenset({"vort", "dra"})


@dataclass(frozen=True, eq=False)
class KinematicsResult:
    """Everything one kinematics run produced, in array form.

    ``velocity_gradient`` is ``L = (F - I)/dt`` per (particle, pair);
    ``windows`` holds ``(i, j)`` time-index pairs into
    ``trajectory.times`` and ``window_times`` the matching ``(start, end)``
    seconds; ``metrics`` maps metric name to ``(n_particles, n_windows)``
    float64 (NaN where invalid), already in the sign convention the config
    asked for.
    """

    trajectory: TrajectoryData
    deformation: DeformationResult
    velocity_gradient: np.ndarray
    windows: tuple[tuple[int, int], ...]
    window_times: np.ndarray
    metrics: dict[str, np.ndarray]


def run_kinematics(
    tracks_world: TrackSet,
    cfg: KinematicsConfig,
) -> KinematicsResult:
    """Run the full LGR bridge on world-space tracks."""
    if tracks_world.space != "world":
        logger.warning(
            "run_kinematics received %r-space tracks; metric signs assume "
            "world coordinates with +y up",
            tracks_world.space,
        )

    trajectory = to_trajectory_data(
        tracks_world, t_range=cfg.flow_time_domain
    )
    times = trajectory.times
    neighbors = build_knn_neighbors(trajectory, k=cfg.k_neighbors)

    if cfg.regression.kind == "library":
        deformation = fit_library_deformation(
            trajectory,
            neighbors,
            order=cfg.regression.order,
            regularization=cfg.regression.regularization,
        ).to_deformation_result()
    else:
        deformation = fit_deformation(
            trajectory, neighbors, regression=build_regression(cfg.regression)
        )

    dim = trajectory.dim
    velocity_gradient = (
        deformation.F - np.eye(dim)
    ) / deformation.dt[None, :, None, None]
    velocity_gradient[~deformation.valid] = np.nan

    windows = analysis_windows(times, cfg.window_time)
    if not windows:
        logger.warning(
            "window_time=%s spans the whole record; no analysis window fits",
            cfg.window_time,
        )
    window_times = (
        np.array([(times[i], times[j]) for i, j in windows], dtype=np.float64)
        if windows
        else np.empty((0, 2), dtype=np.float64)
    )

    metrics: dict[str, np.ndarray] = {}
    for name in cfg.metrics:
        metric = get_window_metric(name)()
        values = metric.accumulate(
            deformation, velocity_gradient, windows, times, deformation.valid
        )
        if cfg.legacy_vorticity_sign and name in _SIGN_FLIPPED:
            values = -values
        metrics[name] = values
        logger.info(
            "metric %s: %d/%d finite values",
            name,
            int(np.isfinite(values).sum()),
            values.size,
        )

    return KinematicsResult(
        trajectory=trajectory,
        deformation=deformation,
        velocity_gradient=velocity_gradient,
        windows=windows,
        window_times=window_times,
        metrics=metrics,
    )
