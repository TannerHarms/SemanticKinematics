"""Device resolution and logging setup."""

from __future__ import annotations

import logging
from pathlib import Path

__all__ = ["resolve_device", "setup_logging"]

logger = logging.getLogger("semantic_kinematics")


def resolve_device(device: str = "auto"):
    """Resolve a config device string to a ``torch.device``.

    ``"auto"`` picks CUDA when available, else CPU. Accepts ``"cpu"``,
    ``"cuda"``, and ``"cuda:N"``. The legacy config value ``"gpu"`` never
    matched the old code's ``== 'cuda'`` check and silently ran on CPU; it
    is rejected here with a pointed message (as is any other unknown value).
    """
    import torch

    if device == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if device == "cpu" or device == "cuda" or device.startswith("cuda:"):
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"device {device!r} requested but CUDA is not available; "
                f"use 'auto' or 'cpu'"
            )
        return torch.device(device)
    hint = " (the legacy value 'gpu' was never valid — use 'cuda' or 'auto')" \
        if device == "gpu" else ""
    raise ValueError(f"unknown device {device!r}{hint}")


def setup_logging(*, verbose: bool = False, logfile: Path | None = None) -> None:
    """Console logging at INFO (DEBUG with ``verbose``), optional file handler.

    Configures only the ``semantic_kinematics`` logger namespace — never the
    root logger — so embedding applications keep control of their own logs.
    """
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S"
    )
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(fmt)
    # Replace, don't accumulate, on repeated calls.
    logger.handlers = [console]
    if logfile is not None:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(logfile, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
        ))
        logger.addHandler(file_handler)
    logger.propagate = False
