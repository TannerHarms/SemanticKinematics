"""Colormap registration shared with lgr, plus the SK-only extras.

The legacy code registered its colormap family as an import-time side effect
of ``LGR/plotting.py``. The lgr package already owns most of that family
(``lgr.plotting.colormaps.register_colormaps``); duplicating the definitions
here would let the two drift. So :func:`ensure_colormaps` delegates to lgr
first and then registers only the ramps lgr does not ship — the "lite"
variants used by the visualization stage — with their color stops copied
verbatim from the legacy ``LGR/plotting.py``.

Everything here is idempotent: renderers call :func:`ensure_colormaps`
freely without worrying about matplotlib's duplicate-registration errors.
"""

from __future__ import annotations

import logging

import matplotlib as mpl
import numpy as np
from matplotlib.colors import Colormap, LinearSegmentedColormap, Normalize

__all__ = ["ensure_colormaps", "stitch_colormaps", "value_to_rgb"]

logger = logging.getLogger("semantic_kinematics.viz")

#: Colormaps present in legacy ``LGR/plotting.py`` but absent from lgr's
#: ``register_colormaps``. Stops are verbatim from the legacy source.
_SK_COLORMAP_DEFS: dict[str, list[tuple[float, str]]] = {
    "gray2cool_lite": [
        (0.0, "white"),
        (0.5, "darkblue"),
        (0.75, "blue"),
        (1.0, "cyan"),
    ],
    "gray2hot_lite": [
        (0.0, "white"),
        (0.5, "darkred"),
        (0.75, "red"),
        (1.0, "yellow"),
    ],
}


def ensure_colormaps() -> None:
    """Register the full colormap family with matplotlib (idempotent).

    Invokes lgr's own registration (which is guarded internally, but is
    wrapped defensively here anyway) and then adds the SK-only "lite" ramps
    and their reversed (``_r``) variants, skipping any name matplotlib
    already knows.
    """
    from lgr.plotting.colormaps import register_colormaps

    try:
        register_colormaps()
    except ValueError:
        # lgr's registration is idempotent today; this guard is insurance
        # against a future lgr version registering without its own guard.
        logger.debug("lgr register_colormaps raised ValueError; names exist")

    for name, stops in _SK_COLORMAP_DEFS.items():
        base = LinearSegmentedColormap.from_list(name, stops)
        for cmap in (base, base.reversed()):
            if cmap.name not in mpl.colormaps:
                mpl.colormaps.register(cmap)


def stitch_colormaps(
    data: np.ndarray,
    cm1: str,
    cm2: str,
    stitch_at: float | str = "mid",
    name: str = "stitched_cmap",
) -> LinearSegmentedColormap:
    """Join two colormaps at a data value (legacy ``stitchColormaps``).

    ``stitch_at`` is a data value where ``cm1`` hands off to ``cm2``;
    ``"mid"`` (or any value outside the data range, matching the legacy
    fallback) stitches at the midpoint. The result is returned, not
    registered.
    """
    dmin = float(np.nanmin(data))
    dmax = float(np.nanmax(data))
    if stitch_at == "mid":
        prop = 0.5
    else:
        stitch_val = float(stitch_at)
        if stitch_val > dmax or stitch_val < dmin:
            prop = 0.5
        else:
            prop = abs(stitch_val - dmin) / abs(dmax - dmin)

    vec1 = np.linspace(0.0, 1.0, int(round(512 * prop)))
    vec2 = np.linspace(0.0, 1.0, int(round(512 * (1 - prop))))

    colors1 = mpl.colormaps[cm1](vec1)
    colors2 = mpl.colormaps[cm2](vec2)

    return LinearSegmentedColormap.from_list(name, np.vstack((colors1, colors2)))


def value_to_rgb(
    value: float | np.ndarray,
    cmap: Colormap,
    clim: tuple[float, float],
) -> np.ndarray:
    """Map metric value(s) through ``cmap`` to RGB in 0..255 (legacy ``get_color``).

    Scalars give a ``(3,)`` array; ``(N,)`` input gives ``(N, 3)``.
    """
    norm = Normalize(vmin=clim[0], vmax=clim[1])
    rgba = np.asarray(cmap(norm(value)), dtype=np.float64)
    return rgba[..., :3] * 255.0
