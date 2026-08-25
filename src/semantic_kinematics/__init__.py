"""SemanticKinematics: flow physics from tracked objects in video.

Detection (tiled Mask R-CNN), tracking (cross-correlation), camera
calibration, and Lagrangian gradient regression (via the external ``lgr``
package), driven by a single validated config file.

``PRIMARY_API`` lists the supported entry points; everything else is
implementation detail and may move between releases.
"""

from __future__ import annotations

__version__ = "0.1.0"

# Populated as subpackages land during the modernization; see docs/specs/.
PRIMARY_API: tuple[str, ...] = ()

__all__ = ["PRIMARY_API", "__version__"]
