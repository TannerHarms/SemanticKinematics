"""Rendering stage: colormaps, composable frame renderers, and file output.

Built-in renderers: ``darken``, ``dots``, ``field_overlay``, and
``sam_masks`` (which needs the ``sam`` extra and a predictor in the
:class:`RenderContext`). Register your own with :func:`register_renderer` —
the same decorator idiom as the detection and tracking registries.
"""

from semantic_kinematics.viz.colormaps import ensure_colormaps, stitch_colormaps
from semantic_kinematics.viz.fields import auto_clim
from semantic_kinematics.viz.render import (
    FrameRenderer,
    RenderContext,
    export_movie,
    get_renderer,
    register_renderer,
    registered_renderers,
    render_frame,
    write_frame,
)

__all__ = [
    "FrameRenderer",
    "RenderContext",
    "auto_clim",
    "ensure_colormaps",
    "export_movie",
    "get_renderer",
    "register_renderer",
    "registered_renderers",
    "render_frame",
    "stitch_colormaps",
    "write_frame",
]
