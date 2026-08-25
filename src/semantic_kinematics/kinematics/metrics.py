"""Finite-time window metrics over lgr deformation results.

Each metric turns per-pair deformation data into one value per (particle,
analysis window), replicating the legacy ``computeMetrics`` math with its
bugs separated from its intent:

- **Vorticity sign**: everything here uses the standard 2-D convention
  ``omega = L[1,0] - L[0,1]``. The legacy code computed the *negative*
  through a ``-1**c`` operator-precedence accident; the engine applies that
  negation to ``vort``/``dra`` outputs when ``legacy_vorticity_sign`` is set,
  rather than baking the accident into the math here.
- **FTQ** keeps the legacy quirk of subtracting ``trace(D)/3`` for the
  "hydrostatic" strain even in 2-D (where the isotropic part is
  ``trace(D)/2``); parity with published values beats dimensional purity.
- **TISM** is the *intended* integral of the deviatoric strain norm (with
  the same ``trace(D)/3`` convention as FTQ). The legacy loop overwrote its
  dimension variable ``d`` with the strain norm on the first iteration and
  then silently swallowed the resulting crash in a bare ``except``; that bug
  is documented, not replicated.
- **Validity**: a particle gets a window value only when its per-pair
  deformation is valid at *every* pair the window spans. The legacy code
  checked only the first and last pair and let ``np.nansum`` silently treat
  interior gaps as zero contribution; for the contiguous tracks it assumed,
  the two rules agree.

Third-party metrics register with :func:`register_window_metric`, the same
decorator idiom as the detector registry.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from lgr.array_api import DeformationResult

__all__ = [
    "WindowMetric",
    "get_window_metric",
    "register_window_metric",
    "registered_window_metrics",
]

logger = logging.getLogger("semantic_kinematics.kinematics")

Windows = tuple[tuple[int, int], ...]


class WindowMetric(ABC):
    """One finite-time diagnostic accumulated over analysis windows.

    Subclasses declare ``name`` (the registry key) and implement
    :meth:`accumulate`.
    """

    name: ClassVar[str]

    @abstractmethod
    def accumulate(
        self,
        deformation: DeformationResult,
        L: np.ndarray,
        windows: Windows,
        times: np.ndarray,
        valid: np.ndarray,
    ) -> np.ndarray:
        """Return ``(n_particles, n_windows)`` float64, NaN where invalid.

        Parameters
        ----------
        deformation
            lgr per-pair deformation gradients; ``deformation.F`` has shape
            ``(n_particles, n_pairs, d, d)`` over consecutive time pairs.
        L
            Velocity gradients ``(F - I)/dt``, same shape as ``F``.
        windows
            ``(i, j)`` time-index pairs from
            :func:`~semantic_kinematics.kinematics.adapter.analysis_windows`;
            window ``w`` spans deformation pairs ``i .. j-1``.
        times
            The ``(n_times,)`` time axis the pairs index into.
        valid
            ``(n_particles, n_pairs)`` per-pair deformation validity.
        """
        ...


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, type[WindowMetric]] = {}


def register_window_metric(cls: type[WindowMetric]) -> type[WindowMetric]:
    """Class decorator adding a WindowMetric subclass to the registry."""
    if not hasattr(cls, "name"):
        raise TypeError(f"{cls.__name__} must declare `name`")
    if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
        raise ValueError(f"window metric {cls.name!r} is already registered")
    _REGISTRY[cls.name] = cls
    return cls


def get_window_metric(name: str) -> type[WindowMetric]:
    if name not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY)) or "(none)"
        raise KeyError(f"unknown window metric {name!r}; registered: {known}")
    return _REGISTRY[name]


def registered_window_metrics() -> list[str]:
    return sorted(_REGISTRY)


# ---------------------------------------------------------------------------
# Shared math helpers
# ---------------------------------------------------------------------------


def _vorticity(L: np.ndarray) -> np.ndarray:
    """Standard 2-D vorticity ``dv/dx - du/dy`` per (particle, pair)."""
    return L[:, :, 1, 0] - L[:, :, 0, 1]


def _nanmean_axis0(values: np.ndarray) -> np.ndarray:
    """NaN-aware mean over the particle axis, without RuntimeWarnings."""
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    total = np.where(finite, values, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
    return np.where(count > 0, mean, np.nan)


def _frobenius(matrices: np.ndarray) -> np.ndarray:
    """Frobenius norm over the trailing (d, d) axes."""
    return np.sqrt(np.sum(matrices**2, axis=(-2, -1)))


def _window_validity(valid: np.ndarray, windows: Windows) -> np.ndarray:
    """``(n_particles, n_windows)``: valid at every pair the window spans."""
    counts = np.concatenate(
        [
            np.zeros((valid.shape[0], 1), dtype=np.int64),
            np.cumsum(valid.astype(np.int64), axis=1),
        ],
        axis=1,
    )
    out = np.zeros((valid.shape[0], len(windows)), dtype=bool)
    for w, (i, j) in enumerate(windows):
        out[:, w] = (counts[:, j] - counts[:, i]) == (j - i)
    return out


def _window_sums(
    per_pair: np.ndarray,
    windows: Windows,
    window_valid: np.ndarray,
) -> np.ndarray:
    """Sum per-pair contributions over each window; NaN where invalid.

    ``per_pair`` is ``(n_particles, n_pairs)`` and already includes the
    ``dt`` factor. Non-finite entries only ever fall inside invalid windows
    (whose output is NaN anyway), so they are zeroed before the cumulative
    sum rather than allowed to poison it.
    """
    term = np.where(np.isfinite(per_pair), per_pair, 0.0)
    sums = np.concatenate(
        [np.zeros((term.shape[0], 1)), np.cumsum(term, axis=1)], axis=1
    )
    out = np.full((term.shape[0], len(windows)), np.nan, dtype=np.float64)
    for w, (i, j) in enumerate(windows):
        out[:, w] = np.where(window_valid[:, w], sums[:, j] - sums[:, i], np.nan)
    return out


def _strain_tensors(L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation-rate ``W`` and legacy-deviatoric strain ``D_dev`` per pair.

    ``D_dev = D - I * trace(D)/3`` — the legacy code used the 3-D hydrostatic
    convention even for 2-D flows; kept for parity (see module docstring).
    """
    LT = np.swapaxes(L, -1, -2)
    W = 0.5 * (L - LT)
    D = 0.5 * (L + LT)
    trace = np.einsum("...ii", D)
    dim = L.shape[-1]
    D_dev = D - (trace / 3.0)[..., None, None] * np.eye(dim)
    return W, D_dev


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@register_window_metric
class VorticityMetric(WindowMetric):
    """Instantaneous vorticity, sampled at each window's start pair.

    The legacy pipeline stored vorticity per time row and displayed it
    alongside the finite-time metrics of the window starting at that row;
    aligning on the start pair reproduces that pairing. Validity is per-pair
    (only the start pair matters), not whole-window.
    """

    name: ClassVar[str] = "vort"

    def accumulate(self, deformation, L, windows, times, valid):
        omega = _vorticity(L)
        out = np.full((L.shape[0], len(windows)), np.nan, dtype=np.float64)
        for w, (i, _) in enumerate(windows):
            out[:, w] = np.where(valid[:, i], omega[:, i], np.nan)
        return out


@register_window_metric
class FTLEMetric(WindowMetric):
    """Finite-time Lyapunov exponent from composed per-pair gradients.

    The window flow map is the matrix product of the per-pair ``F`` with
    later steps multiplying on the *left* (``A = F_pair @ A``, the legacy
    ``CalcC`` order); FTLE is ``log(lambda_max(A^T A)) / (2 |T|)`` with ``T``
    the window's elapsed time — never an endpoint re-regression.
    """

    name: ClassVar[str] = "ftle"

    def accumulate(self, deformation, L, windows, times, valid):
        F = deformation.F
        n_particles, _, dim, _ = F.shape
        window_valid = _window_validity(valid, windows)
        out = np.full((n_particles, len(windows)), np.nan, dtype=np.float64)
        eye = np.eye(dim)
        for w, (i, j) in enumerate(windows):
            ok = window_valid[:, w]
            if not np.any(ok):
                continue
            A = np.broadcast_to(eye, (int(ok.sum()), dim, dim)).copy()
            for pair in range(i, j):
                A = F[ok, pair] @ A
            C = np.swapaxes(A, -1, -2) @ A
            lam_max = np.linalg.eigvalsh(C)[:, -1]
            elapsed = abs(float(times[j] - times[i]))
            vals = np.full(lam_max.shape, np.nan)
            positive = lam_max > 0
            vals[positive] = np.log(lam_max[positive]) / (2.0 * elapsed)
            out[ok, w] = vals
        return out


@register_window_metric
class LAVDMetric(WindowMetric):
    """Lagrangian-averaged vorticity deviation.

    ``sum |omega - mean(omega)| * dt`` over the window's pairs, where the
    mean is the spatial NaN-mean over all particles with a valid gradient at
    that pair (the legacy ``np.nanmean(df['vorticity'])``). Invariant under
    a global vorticity sign flip, so the legacy sign accident cancels here.
    """

    name: ClassVar[str] = "lavd"

    def accumulate(self, deformation, L, windows, times, valid):
        omega = _vorticity(L)
        omega_mean = _nanmean_axis0(omega)
        per_pair = np.abs(omega - omega_mean[None, :]) * deformation.dt[None, :]
        return _window_sums(per_pair, windows, _window_validity(valid, windows))


@register_window_metric
class DRAMetric(WindowMetric):
    """Dynamic rotation angle: ``sum omega * dt`` over the window.

    Matches the legacy normalization exactly — no 1/2 factor converting the
    vorticity integral into a physical rotation angle. Standard vorticity
    sign; the engine negates when ``legacy_vorticity_sign`` is requested.
    """

    name: ClassVar[str] = "dra"

    def accumulate(self, deformation, L, windows, times, valid):
        per_pair = _vorticity(L) * deformation.dt[None, :]
        return _window_sums(per_pair, windows, _window_validity(valid, windows))


@register_window_metric
class FTQMetric(WindowMetric):
    """Finite-time Q: ``sum (||W - W_mean|| - ||D_dev||) * dt``.

    ``W_mean`` is the spatial NaN-mean rotation-rate tensor per pair (the
    legacy antisymmetrized ``nanmean(L)``) and ``D_dev`` uses the legacy
    ``trace(D)/3`` hydrostatic subtraction even in 2-D (see module
    docstring). Built from ``L`` directly, so the vorticity sign convention
    never enters.
    """

    name: ClassVar[str] = "ftq"

    def accumulate(self, deformation, L, windows, times, valid):
        W, D_dev = _strain_tensors(L)
        L_mean = _nanmean_axis0(L)
        W_mean = 0.5 * (L_mean - np.swapaxes(L_mean, -1, -2))
        q = _frobenius(W - W_mean[None]) - _frobenius(D_dev)
        per_pair = q * deformation.dt[None, :]
        return _window_sums(per_pair, windows, _window_validity(valid, windows))


@register_window_metric
class TISMMetric(WindowMetric):
    """Time-integrated strain magnitude: ``sum ||D_dev|| * dt``.

    This is the integral the legacy ``TISM`` visibly intended; its
    implementation overwrote the dimension variable with the strain norm and
    a bare ``except`` hid the wreckage (see module docstring). ``D_dev``
    keeps the ``trace(D)/3`` convention shared with FTQ.
    """

    name: ClassVar[str] = "tism"

    def accumulate(self, deformation, L, windows, times, valid):
        _, D_dev = _strain_tensors(L)
        per_pair = _frobenius(D_dev) * deformation.dt[None, :]
        return _window_sums(per_pair, windows, _window_validity(valid, windows))
