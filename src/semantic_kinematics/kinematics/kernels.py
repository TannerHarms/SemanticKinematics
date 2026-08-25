"""Regression kernels for the LGR bridge.

The modern lgr kernels deliberately fixed two quirks of the paper-era code:
``GaussianKernelRegression`` now applies *unsquared* kernel weights and
dropped the undocumented ``+1e-5`` weight floor. Reproducing published
results therefore needs a kernel that keeps the original math exactly —
:class:`LegacyRadialGaussianRegression` below. :func:`build_regression` maps
the validated :class:`~semantic_kinematics.config.models.RegressionConfig`
onto a concrete lgr :class:`~lgr.regression.base.RegressionKernel` so the
engine never switches on strings itself.
"""

from __future__ import annotations

import numpy as np
from lgr.regression.base import RegressionKernel, solve_weighted_ridge
from lgr.regression.gaussian import GaussianKernelRegression
from lgr.regression.pseudoinverse import PseudoinverseRegression

from semantic_kinematics.config.models import RegressionConfig

__all__ = [
    "LegacyRadialGaussianRegression",
    "SafeGaussianKernelRegression",
    "build_regression",
]


class SafeGaussianKernelRegression(GaussianKernelRegression):
    """lgr's corrected Gaussian kernel, with crash-free degeneracy handling.

    The unfloored weights ``exp(-r^2/2 sigma^2)`` underflow to exactly zero
    beyond ~38.6 sigma; a neighbourhood where that leaves fewer than ``d``
    effectively-weighted neighbours has a singular weighted gram, and lgr's
    solve raises ``LinAlgError`` — aborting an entire pipeline run because
    one particle drifted into isolation. Every other degeneracy in
    ``fit_deformation`` becomes an invalid fit instead, so this subclass
    maps the crash onto that same contract: a NaN matrix, which
    ``fit_deformation`` marks invalid. (The legacy kernel is immune — its
    ``+1e-5`` floor keeps the gram positive definite. TODO: upstream this
    guard into lgr's ``solve_weighted_ridge``.)
    """

    def __call__(self, X0: np.ndarray, X1: np.ndarray) -> np.ndarray:
        try:
            return super().__call__(X0, X1)
        except np.linalg.LinAlgError:
            return np.full((X0.shape[0], X0.shape[0]), np.nan)


class LegacyRadialGaussianRegression(RegressionKernel):
    r"""The paper-era ``radialGaussian`` kernel, bit-for-bit.

    Legacy ``LGR/jacobian.py`` built ``Phi = diag(phi)`` with
    ``phi = exp(-r^2 / (2 sigma^2)) + 1e-5`` and then ``K = Phi.T * Phi``
    (elementwise), i.e. ``K = diag(phi^2)`` — the *squared* weights, with the
    ``1e-5`` floor added before squaring. The solve is the closed-form ridge

    .. math::

        \hat F = (X_1 K X_0^\top)(X_0 K X_0^\top + \lambda M I)^{-1}

    where ``M`` is the neighbour count (the legacy code scaled the ridge by
    the number of columns of ``X0``). ``sigma=None`` estimates the bandwidth
    from the data as ``std(||X0||)`` per neighbourhood, falling back to 1
    when the spread is zero — again matching the legacy branch. Use lgr's
    :class:`~lgr.regression.gaussian.GaussianKernelRegression` for the
    corrected (unsquared, unfloored) weighting; use this class when parity
    with legacy runs matters more than a truthful bandwidth.
    """

    def __init__(
        self,
        sigma: float | None = None,
        regularization: float = 0.0,
    ) -> None:
        self._sigma = sigma
        # Named `_lam` to match the shipped lgr kernels (fit_deformation's
        # jax path introspects it via getattr).
        self._lam = float(regularization)

    @property
    def name(self) -> str:
        return "legacy_radial_gaussian"

    def __call__(self, X0: np.ndarray, X1: np.ndarray) -> np.ndarray:
        sigma = self._sigma
        if sigma is None:
            sigma = float(np.std(np.linalg.norm(X0, axis=0)))
            if sigma == 0:
                sigma = 1.0

        norms = np.linalg.norm(X0, axis=0)
        phi = np.exp(-(norms**2) / (2.0 * sigma**2)) + 1e-5
        # solve_weighted_ridge computes exactly the legacy expression when
        # handed the squared-and-floored weights: K = diag(phi^2), ridge
        # scaled by the neighbour count. phi >= 1e-5 keeps its degenerate-
        # weight fallback unreachable, so nothing else can kick in.
        return solve_weighted_ridge(X0, X1, phi**2, self._lam)

    def __repr__(self) -> str:
        return (
            f"LegacyRadialGaussianRegression(sigma={self._sigma!r}, "
            f"regularization={self._lam!r})"
        )


def build_regression(cfg: RegressionConfig) -> RegressionKernel:
    """Instantiate the lgr regression kernel selected by ``cfg.kind``.

    ``kind="library"`` is not a :class:`RegressionKernel` — it selects
    :func:`lgr.regression.fit_library_deformation` inside the engine — so it
    is rejected here on purpose.
    """
    if cfg.kind == "pseudoinverse":
        return PseudoinverseRegression(regularization=cfg.regularization)
    if cfg.kind == "gaussian":
        return SafeGaussianKernelRegression(
            sigma=cfg.sigma, regularization=cfg.regularization
        )
    if cfg.kind == "legacy_radial_gaussian":
        return LegacyRadialGaussianRegression(
            sigma=cfg.sigma, regularization=cfg.regularization
        )
    if cfg.kind == "library":
        raise ValueError(
            "regression kind 'library' is not a pointwise kernel; "
            "run_kinematics dispatches it to lgr.fit_library_deformation"
        )
    raise ValueError(f"unknown regression kind {cfg.kind!r}")
