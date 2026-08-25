"""Model registry, weight download/cache, and architecture builders.

Weights are never committed to git. Fine-tuned detectors live as GitHub
Release assets (tag ``models-v1``); the stock SAM checkpoint comes straight
from Meta's CDN. ``registry.json`` (shipped in the wheel) is the record of
what exists: name -> URL + SHA256 + architecture + provenance. Architectures
are always built from code and loaded from state_dicts with
``weights_only=True`` — never from pickled model objects.
"""

from semantic_kinematics.models.builders import build_maskrcnn, build_sam
from semantic_kinematics.models.download import (
    builder_kwargs_for,
    cache_dir,
    fetch,
    import_local,
    is_cached,
    load_registry,
    resolve_model,
    verify,
)

__all__ = [
    "build_maskrcnn",
    "build_sam",
    "builder_kwargs_for",
    "cache_dir",
    "fetch",
    "import_local",
    "is_cached",
    "load_registry",
    "resolve_model",
    "verify",
]
