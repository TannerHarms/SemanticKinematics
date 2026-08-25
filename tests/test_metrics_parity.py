"""Parity: run_kinematics vs lgr's legacy DataFrame pipeline as oracle.

The same jittered-grid trajectories go through (a) the SemanticKinematics
engine and (b) ``lgr.Particle -> generate_dataframe -> compute_jacobians ->
compute_metrics``. Jitter keeps neighbor distances unique so both KNN
implementations select identical neighborhoods.

Windowing caveat (deliberate): the lgr DataFrame pipeline ends a window at
the first step with ``T >= T_max - 1e-6``, while this port replicates the
*raw* legacy epsilon (``T > T_max + 1e-3``, overshooting an exactly
reachable horizon by one step). The two agree whenever ``T_max`` falls
strictly between achievable elapsed times, which the ``T_MAX`` here is
chosen to do; parity at exact multiples of the sampling step is impossible
by construction and is not asserted.
"""

from __future__ import annotations

import numpy as np
import pytest
from lgr import (
    Particle,
    PseudoinverseRegression,
    compute_jacobians,
    compute_metrics,
    generate_dataframe,
)

from semantic_kinematics.config.models import KinematicsConfig
from semantic_kinematics.core.tracks import Track, TrackSet
from semantic_kinematics.kinematics import (
    LegacyRadialGaussianRegression,
    run_kinematics,
)

FRAME_RATE = 10.0
N_FRAMES = 10          # times 0.0 .. 0.9 s
T_MAX = 0.25           # strictly between 2 and 3 sampling steps -> 3 pairs
K_NEIGHBORS = 6
N_SIDE = 6


def jittered_grid(rng: np.random.Generator) -> np.ndarray:
    axis = np.arange(N_SIDE, dtype=np.float64)
    xx, yy = np.meshgrid(axis, axis)
    base = np.column_stack([xx.ravel(), yy.ravel()])
    return base + rng.uniform(-0.15, 0.15, size=base.shape)


def flow(p0: np.ndarray, t: float) -> np.ndarray:
    x0, y0 = p0
    return np.array([
        x0 + 0.20 * t + 0.08 * np.sin(1.5 * y0 + 2.0 * t),
        y0 - 0.15 * t + 0.08 * np.cos(1.2 * x0 - 1.0 * t),
    ])


@pytest.fixture(scope="module")
def trajectories() -> np.ndarray:
    """(n_particles, n_times, 2) positions shared by both pipelines."""
    rng = np.random.default_rng(42)
    times = np.arange(N_FRAMES, dtype=np.float64) / FRAME_RATE
    return np.stack([
        np.stack([flow(p0, t) for t in times])
        for p0 in jittered_grid(rng)
    ])


def run_engine(trajectories: np.ndarray, **cfg_overrides):
    frames = np.arange(N_FRAMES, dtype=np.int64)
    tracks = TrackSet(
        tracks=tuple(
            Track(track_id=i, frames=frames, positions=pos)
            for i, pos in enumerate(trajectories)
        ),
        space="world",
        frame_rate=FRAME_RATE,
        frame_range=(0, N_FRAMES - 1),
    )
    cfg = KinematicsConfig(
        window_time=T_MAX,
        k_neighbors=K_NEIGHBORS,
        metrics=["vort", "ftle", "lavd", "dra"],
        **cfg_overrides,
    )
    return run_kinematics(tracks, cfg)


def run_oracle(trajectories: np.ndarray, kernel):
    times = np.arange(N_FRAMES, dtype=np.float64) / FRAME_RATE
    particles = [
        Particle(position=pos, time=times, index=i)
        for i, pos in enumerate(trajectories)
    ]
    df = generate_dataframe(particles, k_neighbours=K_NEIGHBORS)
    compute_jacobians(df, kernel=kernel)
    compute_metrics(df, T_max=T_MAX, metric_list=["ftle", "lavd", "dra", "vort"])
    return df


def oracle_column(df, row: int, column: str) -> np.ndarray:
    return np.asarray(df.iloc[row][column], dtype=np.float64).ravel()


class TestDataFramePipelineParity:
    @pytest.fixture(scope="class")
    def engine(self, trajectories):
        return run_engine(trajectories)

    @pytest.fixture(scope="class")
    def oracle(self, trajectories):
        return run_oracle(trajectories, PseudoinverseRegression())

    def test_windows_match_the_oracle_loop(self, engine) -> None:
        # T_MAX = 0.25 with dt = 0.1: both conventions take 3 pairs, and
        # both exclude starts whose window runs off the record.
        assert engine.windows == tuple((i, i + 3) for i in range(7))

    def test_everything_is_finite(self, engine) -> None:
        for name in ("vort", "ftle", "lavd", "dra"):
            assert np.all(np.isfinite(engine.metrics[name])), name

    @pytest.mark.parametrize(
        ("metric", "column"),
        [("vort", "vorticity"), ("ftle", "ftle"), ("lavd", "lavd"),
         ("dra", "dra")],
    )
    def test_metric_parity(self, engine, oracle, metric, column) -> None:
        for w, (start, _) in enumerate(engine.windows):
            expected = oracle_column(oracle, start, column)
            np.testing.assert_allclose(
                engine.metrics[metric][:, w],
                expected,
                rtol=1e-8,
                atol=1e-12,
                err_msg=f"{metric} disagrees at window {w} (row {start})",
            )


class TestLegacyKernelParity:
    """The legacy radialGaussian kernel against a literal transcription."""

    @staticmethod
    def legacy_reference(X0, X1, lam, sig=None):
        """Transcribed from legacy/src/LGR/jacobian.py setRegressionFunction."""
        dims, M = np.shape(X0)
        eye = np.eye(dims)
        if sig is None:
            sigma = np.std(np.linalg.norm(X0, axis=0))
            if sigma == 0:
                sigma = 1
        else:
            sigma = sig
        phi = np.exp(-(np.linalg.norm(X0, axis=0) ** 2) / (2 * sigma**2))
        big_phi = np.diag(phi + 0.00001)
        weight = big_phi.T * big_phi
        return (X1 @ weight @ X0.T) @ np.linalg.inv(
            X0 @ weight @ X0.T + lam * M * eye
        )

    @pytest.mark.parametrize("sigma", [None, 0.7])
    @pytest.mark.parametrize("lam", [0.0, 0.02])
    def test_matches_the_legacy_formula(self, sigma, lam) -> None:
        rng = np.random.default_rng(7)
        X0 = rng.standard_normal((2, 9))
        X1 = rng.standard_normal((2, 9))
        kernel = LegacyRadialGaussianRegression(sigma=sigma, regularization=lam)
        np.testing.assert_allclose(
            kernel(X0, X1),
            self.legacy_reference(X0, X1, lam, sig=sigma),
            rtol=0,
            atol=1e-13,
        )

    def test_recovers_exact_linear_deformation(self) -> None:
        rng = np.random.default_rng(11)
        f_true = np.array([[1.1, 0.3], [-0.2, 0.9]])
        X0 = rng.standard_normal((2, 12))
        X1 = f_true @ X0
        kernel = LegacyRadialGaussianRegression()
        np.testing.assert_allclose(kernel(X0, X1), f_true, atol=1e-10)

    def test_full_pipeline_parity_with_shared_kernel(self, trajectories) -> None:
        # Both pipelines run the same kernel math (the engine builds its own
        # LegacyRadialGaussianRegression from the config), so any
        # disagreement is in windowing/composition, not regression.
        engine = run_engine(
            trajectories,
            regression={
                "kind": "legacy_radial_gaussian",
                "regularization": 1e-4,
            },
        )
        oracle = run_oracle(
            trajectories,
            LegacyRadialGaussianRegression(regularization=1e-4),
        )
        for w, (start, _) in enumerate(engine.windows):
            np.testing.assert_allclose(
                engine.metrics["ftle"][:, w],
                oracle_column(oracle, start, "ftle"),
                rtol=1e-8,
                atol=1e-12,
                err_msg=f"legacy-kernel ftle disagrees at window {w}",
            )
            np.testing.assert_allclose(
                engine.metrics["vort"][:, w],
                oracle_column(oracle, start, "vorticity"),
                rtol=1e-8,
                atol=1e-12,
                err_msg=f"legacy-kernel vort disagrees at window {w}",
            )
