"""The rendering stage core: composable per-frame renderer ops.

The legacy ``GenerateVisualizations`` was one monolith that loaded every
artifact, rebuilt a pandas frame, ran SAM, interpolated fields, drew dots,
and wrote files — with the fast/slow choice smuggled through
``JPEG_quality == "test"``. Here a frame render is an explicit sequence of
small :class:`FrameRenderer` ops (chosen by name in
``VisualizationConfig.renderers``) applied over a float32 RGB working
buffer, with everything a renderer may need carried in one frozen
:class:`RenderContext`. The registry mirrors ``detect/base.py`` so custom
renderers plug in the same way custom detectors do.

File output fixes a legacy bug: ``process_frame`` built JPEG quality
parameters but saved ``.png`` files (and never actually passed the
parameters to ``cv2.imwrite``). :func:`write_frame` makes the configured
format choose both the extension and the matching encoder parameters.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np
from matplotlib.colors import Colormap

from semantic_kinematics.config.models import VisualizationConfig
from semantic_kinematics.core.calibration import CalibrationModel
from semantic_kinematics.viz.colormaps import value_to_rgb
from semantic_kinematics.viz.fields import apply_field_overlay

__all__ = [
    "FrameRenderer",
    "RenderContext",
    "export_movie",
    "get_renderer",
    "register_renderer",
    "registered_renderers",
    "render_frame",
    "write_frame",
]

logger = logging.getLogger("semantic_kinematics.viz")

#: Legacy image darkening factor (``darkness = 0.75`` in ``plot_masks``).
_DARKEN_FACTOR = 0.75
#: Legacy dot marker geometry (``radius = 5``, ``thickness = 3``).
_DOT_RADIUS = 5
_DOT_THICKNESS = 3


@dataclass(frozen=True, eq=False)
class RenderContext:
    """Everything one metric pass over one frame needs, immutably.

    ``positions_xy`` are sensor ``(x, y)`` of the particles valid in this
    frame; each entry of ``values`` is aligned with it. ``metric`` names
    the entry this pass draws with ``cmap``/``clim``. ``flow_mask`` is a
    ``(H, W)`` boolean (True = inside the flow region) or None for the
    whole frame.
    """

    frame_index: int
    frame_rgb: np.ndarray
    positions_xy: np.ndarray
    values: Mapping[str, np.ndarray]
    metric: str
    cmap: Colormap
    clim: tuple[float, float]
    calibration: CalibrationModel
    flow_mask: np.ndarray | None = None
    sam_predictor: Any | None = None
    config: VisualizationConfig = field(default_factory=VisualizationConfig)

    def __post_init__(self) -> None:
        if self.frame_rgb.ndim != 3 or self.frame_rgb.shape[2] != 3:
            raise ValueError(
                f"frame_rgb must be (H, W, 3), got {self.frame_rgb.shape}"
            )
        if self.positions_xy.ndim != 2 or self.positions_xy.shape[1] != 2:
            raise ValueError(
                f"positions_xy must be (N, 2), got {self.positions_xy.shape}"
            )
        n = len(self.positions_xy)
        for name, values in self.values.items():
            if np.asarray(values).shape != (n,):
                raise ValueError(
                    f"values[{name!r}] must be ({n},), got "
                    f"{np.asarray(values).shape}"
                )
        if self.metric not in self.values:
            raise ValueError(
                f"metric {self.metric!r} not in values "
                f"({sorted(self.values)})"
            )
        if (
            self.flow_mask is not None
            and self.flow_mask.shape != self.frame_rgb.shape[:2]
        ):
            raise ValueError(
                f"flow_mask shape {self.flow_mask.shape} does not match "
                f"frame {self.frame_rgb.shape[:2]}"
            )

    def valid(self) -> tuple[np.ndarray, np.ndarray]:
        """``(positions, values)`` for the active metric, NaN entries dropped."""
        values = np.asarray(self.values[self.metric], dtype=np.float64).ravel()
        keep = ~np.isnan(values)
        return self.positions_xy[keep], values[keep]


class FrameRenderer(ABC):
    """One rendering op in the per-frame pipeline.

    Subclasses declare ``name`` (the registry key) and implement ``render``,
    which receives and returns a float32 ``(H, W, 3)`` RGB working buffer in
    0..255 — the final clip-and-cast to uint8 happens once, in
    :func:`render_frame`.
    """

    name: ClassVar[str]

    @abstractmethod
    def render(self, image: np.ndarray, ctx: RenderContext) -> np.ndarray:
        ...


_REGISTRY: dict[str, type[FrameRenderer]] = {}


def register_renderer(cls: type[FrameRenderer]) -> type[FrameRenderer]:
    """Class decorator adding a FrameRenderer subclass to the registry."""
    if not hasattr(cls, "name"):
        raise TypeError(f"{cls.__name__} must declare `name`")
    if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
        raise ValueError(f"renderer {cls.name!r} is already registered")
    _REGISTRY[cls.name] = cls
    return cls


def get_renderer(name: str) -> type[FrameRenderer]:
    if name not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY)) or "(none)"
        raise KeyError(f"unknown renderer {name!r}; registered: {known}")
    return _REGISTRY[name]


def registered_renderers() -> list[str]:
    return sorted(_REGISTRY)


@register_renderer
class DarkenRenderer(FrameRenderer):
    """Dim the frame so overlays stand out (legacy ``darkness = 0.75``)."""

    name = "darken"

    def render(self, image: np.ndarray, ctx: RenderContext) -> np.ndarray:
        return image * np.float32(_DARKEN_FACTOR)


@register_renderer
class DotsRenderer(FrameRenderer):
    """Circle markers at particle positions, colored by metric value.

    The legacy "fast" mode: ``cv2.circle`` with radius 5, thickness 3, and
    positions truncated to int exactly as ``pos.astype(int)`` did.
    """

    name = "dots"

    def render(self, image: np.ndarray, ctx: RenderContext) -> np.ndarray:
        positions, values = ctx.valid()
        colors = np.atleast_2d(value_to_rgb(values, ctx.cmap, ctx.clim))
        out = np.ascontiguousarray(image, dtype=np.float32)
        for (x, y), color in zip(positions, colors, strict=True):
            cv2.circle(
                out,
                (int(x), int(y)),
                _DOT_RADIUS,
                tuple(float(c) for c in color),
                _DOT_THICKNESS,
            )
        return out


@register_renderer
class FieldOverlayRenderer(FrameRenderer):
    """World-space RBF metric field blended into the frame (see viz.fields)."""

    name = "field_overlay"

    def render(self, image: np.ndarray, ctx: RenderContext) -> np.ndarray:
        return apply_field_overlay(image, ctx)


@register_renderer
class SamMasksRenderer(FrameRenderer):
    """Per-particle SAM masks colored by metric value (see viz.sam_overlay)."""

    name = "sam_masks"

    def render(self, image: np.ndarray, ctx: RenderContext) -> np.ndarray:
        if ctx.sam_predictor is None:
            logger.warning(
                "sam_masks renderer skipped for frame %d: "
                "ctx.sam_predictor is None",
                ctx.frame_index,
            )
            return image
        from semantic_kinematics.viz.sam_overlay import apply_sam_overlay

        return apply_sam_overlay(image, ctx)


def render_frame(
    frame_rgb: np.ndarray,
    ctx: RenderContext,
    renderer_names: Sequence[str],
) -> np.ndarray:
    """Apply the named renderers in order; return the finished uint8 RGB frame.

    The working buffer stays float32 between ops (the legacy code re-cast to
    uint8 after darkening, losing a fraction of a gray level; the single
    final cast here keeps that precision).
    """
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(f"frame_rgb must be (H, W, 3), got {frame_rgb.shape}")
    image = frame_rgb.astype(np.float32)
    for name in renderer_names:
        image = get_renderer(name)().render(image, ctx)
    return np.clip(image, 0.0, 255.0).astype(np.uint8)


def write_frame(
    image: np.ndarray,
    path: Path | str,
    image_format: str = "png",
    jpeg_quality: int = 90,
) -> Path:
    """Write a uint8 RGB frame; the format picks extension *and* encoder params.

    The legacy ``process_frame`` named files ``.png``, built JPEG quality
    parameters, and then passed neither to ``cv2.imwrite`` — quality was
    silently ignored. Here ``image_format`` ("png" or "jpeg") forces the
    matching suffix on ``path`` and supplies only the parameters that
    encoder understands. ``cv2.imwrite`` receives BGR; the conversion from
    the package-standard RGB happens here. Returns the path written.
    """
    if image_format == "png":
        suffix, params = ".png", []
    elif image_format == "jpeg":
        suffix, params = ".jpg", [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    else:
        raise ValueError(f"image_format must be 'png' or 'jpeg', got {image_format!r}")

    out_path = Path(path).with_suffix(suffix)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(out_path), bgr, params):
        raise OSError(f"cv2.imwrite failed for {out_path}")
    return out_path


def export_movie(
    image_paths: Iterable[Path | str],
    out_path: Path | str,
    fps: float,
) -> Path:
    """Concatenate rendered frame images into an mp4 (mp4v), serially."""
    paths = [Path(p) for p in image_paths]
    if not paths:
        raise ValueError("export_movie needs at least one image path")
    first = cv2.imread(str(paths[0]))
    if first is None:
        raise OSError(f"could not read {paths[0]}")
    height, width = first.shape[:2]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )
    if not writer.isOpened():
        raise OSError(f"could not open video writer for {out_path}")
    try:
        for path in paths:
            frame = cv2.imread(str(path))
            if frame is None:
                raise OSError(f"could not read {path}")
            if frame.shape[:2] != (height, width):
                raise ValueError(
                    f"{path} is {frame.shape[:2]}, expected ({height}, {width})"
                )
            writer.write(frame)
    finally:
        writer.release()
    logger.info("wrote %d-frame movie to %s at %.3g fps", len(paths), out_path, fps)
    return out_path
