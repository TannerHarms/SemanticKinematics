"""Physics sanity for the kinematics engine on programmed world tracks.

Rigid rotation, uniform translation, and linear shear have exact finite-time
answers for every metric; with a polynomial-exact linear flow and the
pseudoinverse kernel the regression is exact to rounding, so the tolerances
here are honest near-machine bounds, not fudge factors.
"""

from __future__ import annotations

import numpy as np
import pytest

from semantic_kinematics.config.models import KinematicsConfig
from semantic_kinematics.core.tracks import Track, TrackSet
from semantic_kinematics.kinematics import run_kinematics

FRAME_RATE = 10.0
N_FRAMES = 13          # times 0.0 .. 1.2 s
WINDOW_TIME = 0.5      # + 1e-3 epsilon -> every window spans 6 pairs, T = 0.6
N_WINDOWS = 7
GRID_N = 5
DT = 1.0 / FRAME_RATE

ALL_METRICS = ["vort", "ftle", "lavd", "dra", "ftq", "tism"]


def grid_points(n: int = GRID_N, spacing: float = 1.0) -> np.ndarray:
    axis = np.arange(n, dtype=np.float64) * spacing
    xx, yy = np.meshgrid(axis, axis)
    return np.column_stack([xx.ravel(), yy.ravel()])


def tracks_from_flow(flow) -> TrackSet:
    times = np.arange(N_FRAMES, dtype=np.float64) / FRAME_RATE
    frames = np.arange(N_FRAMES, dtype=np.int64)
    tracks = [
        Track(
            track_id=i,
            frames=frames,
            positions=np.stack([flow(p0, t) for t in times]),
        )
        for i, p0 in enumerate(grid_points())
    ]
    return TrackSet(
        tracks=tuple(tracks),
        space="world",
        frame_rate=FRAME_RATE,
        frame_range=(0, N_FRAMES - 1),
    )


def config(**overrides) -> KinematicsConfig:
    base = {
        "window_time": WINDOW_TIME,
        "k_neighbors": 8,
        "metrics": ALL_METRICS,
    }
    base.update(overrides)
    return KinematicsConfig(**base)


def window_elapsed(result) -> np.ndarray:
    return result.window_times[:, 1] - result.window_times[:, 0]


def test_windows_and_shapes() -> None:
    result = run_kinematics(tracks_from_flow(lambda p0, t: p0), config())
    assert result.windows == tuple((i, i + 6) for i in range(N_WINDOWS))
    np.testing.assert_allclose(window_elapsed(result), 0.6, rtol=1e-12)
    n_particles = GRID_N * GRID_N
    assert result.velocity_gradient.shape == (n_particles, N_FRAMES - 1, 2, 2)
    for name in ALL_METRICS:
        assert result.metrics[name].shape == (n_particles, N_WINDOWS)
        assert np.all(np.isfinite(result.metrics[name]))


class TestRigidRotation:
    OMEGA = 0.5  # angular velocity; vorticity of rigid rotation is 2*OMEGA

    @pytest.fixture(scope="class")
    def result(self):
        center = np.array([2.0, 2.0])

        def flow(p0, t):
            c, s = np.cos(self.OMEGA * t), np.sin(self.OMEGA * t)
            rot = np.array([[c, -s], [s, c]])
            return center + rot @ (p0 - center)

        return run_kinematics(tracks_from_flow(flow), config())

    def test_vorticity_is_twice_omega(self, result) -> None:
        # The per-pair estimate is exactly the finite-dt value
        # 2 sin(OMEGA dt)/dt, which is 2*OMEGA to O((OMEGA dt)^2).
        exact_pair = 2.0 * np.sin(self.OMEGA * DT) / DT
        np.testing.assert_allclose(result.metrics["vort"], exact_pair, rtol=1e-9)
        np.testing.assert_allclose(
            result.metrics["vort"], 2.0 * self.OMEGA, rtol=1e-3
        )

    def test_ftle_is_zero(self, result) -> None:
        # Composed rotations are orthogonal: C = I, FTLE = 0.
        assert np.all(np.abs(result.metrics["ftle"]) < 1e-9)

    def test_lavd_is_zero(self, result) -> None:
        # Vorticity is spatially uniform, so the deviation vanishes.
        assert np.all(np.abs(result.metrics["lavd"]) < 1e-9)

    def test_dra_integrates_the_vorticity(self, result) -> None:
        exact_pair = 2.0 * np.sin(self.OMEGA * DT) / DT
        expected = np.broadcast_to(
            exact_pair * window_elapsed(result), result.metrics["dra"].shape
        )
        np.testing.assert_allclose(result.metrics["dra"], expected, rtol=1e-9)


class TestUniformTranslation:
    @pytest.fixture(scope="class")
    def result(self):
        velocity = np.array([0.3, -0.2])
        return run_kinematics(
            tracks_from_flow(lambda p0, t: p0 + velocity * t), config()
        )

    def test_everything_is_zero(self, result) -> None:
        for name in ("vort", "ftle", "lavd", "dra", "ftq", "tism"):
            assert np.all(np.abs(result.metrics[name]) < 1e-9), name


class TestLinearShear:
    GAMMA = 0.4  # u = (GAMMA * y, 0)

    @pytest.fixture(scope="class")
    def result(self):
        def flow(p0, t):
            return np.array([p0[0] + self.GAMMA * p0[1] * t, p0[1]])

        return run_kinematics(tracks_from_flow(flow), config())

    def test_vorticity_is_minus_gamma(self, result) -> None:
        # omega = dv/dx - du/dy = -GAMMA, exact for this polynomial flow.
        np.testing.assert_allclose(
            result.metrics["vort"], -self.GAMMA, rtol=0, atol=1e-9
        )

    def test_ftle_matches_the_analytic_finite_time_value(self, result) -> None:
        # Window flow map F = [[1, a], [0, 1]] with a = GAMMA*T; FTLE is
        # log(lambda_max(F^T F)) / (2T).
        for w, elapsed in enumerate(window_elapsed(result)):
            a = self.GAMMA * elapsed
            c_analytic = np.array([[1.0, a], [a, 1.0 + a * a]])
            lam_max = np.linalg.eigvalsh(c_analytic)[-1]
            expected = np.log(lam_max) / (2.0 * elapsed)
            np.testing.assert_allclose(
                result.metrics["ftle"][:, w], expected, rtol=1e-9
            )

    def test_lavd_is_zero_and_dra_integrates(self, result) -> None:
        assert np.all(np.abs(result.metrics["lavd"]) < 1e-9)
        expected = np.broadcast_to(
            -self.GAMMA * window_elapsed(result), result.metrics["dra"].shape
        )
        np.testing.assert_allclose(result.metrics["dra"], expected, rtol=1e-9)

    def test_tism_and_ftq_deviatoric_strain(self, result) -> None:
        # D = [[0, g/2], [g/2, 0]] is trace-free, so the legacy trace/3
        # subtraction is inert: ||D_dev||_F = GAMMA/sqrt(2). Rotation-rate
        # deviation vanishes (uniform W), so FTQ = -TISM here.
        expected = np.broadcast_to(
            (self.GAMMA / np.sqrt(2.0)) * window_elapsed(result),
            result.metrics["tism"].shape,
        )
        np.testing.assert_allclose(result.metrics["tism"], expected, rtol=1e-9)
        np.testing.assert_allclose(result.metrics["ftq"], -expected, rtol=1e-9)

    def test_legacy_vorticity_sign_flag(self, result) -> None:
        def flow(p0, t):
            return np.array([p0[0] + self.GAMMA * p0[1] * t, p0[1]])

        legacy = run_kinematics(
            tracks_from_flow(flow), config(legacy_vorticity_sign=True)
        )
        # vort and dra flip sign; sign-invariant metrics are untouched.
        np.testing.assert_allclose(
            legacy.metrics["vort"], -result.metrics["vort"], rtol=0, atol=0
        )
        np.testing.assert_allclose(
            legacy.metrics["dra"], -result.metrics["dra"], rtol=0, atol=0
        )
        np.testing.assert_allclose(
            legacy.metrics["ftle"], result.metrics["ftle"], rtol=0, atol=0
        )
        np.testing.assert_allclose(
            legacy.metrics["lavd"], result.metrics["lavd"], rtol=0, atol=0
        )


def test_unknown_metric_names_the_registry() -> None:
    tracks = tracks_from_flow(lambda p0, t: p0)
    with pytest.raises(KeyError, match="ftle"):
        run_kinematics(tracks, config(metrics=["definitely_not_a_metric"]))
