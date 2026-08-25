"""Shared pytest fixtures and the fast/slow split for the SemanticKinematics suite.

Mirrors the lgr repo's convention: most tests are unit-scale and run in
milliseconds; the minority that runs real model inference or SAM renders is
opt-in. A plain ``pytest`` gives the quick tests; ``--runslow`` (or
``SEMKIN_SLOW_TESTS=1``) adds the rest. Nothing is silently skipped: the
summary line says how many were held back and how to get them.

A second marker, ``requires_model("<registry name>")``, guards tests that need
a downloaded checkpoint. Those tests never download implicitly: they run only
when the model is already in the local cache, or when
``SEMKIN_FETCH_IN_TESTS=1`` explicitly allows fetching.
"""

from __future__ import annotations

import os

import pytest


def pytest_addoption(parser) -> None:
    parser.addoption(
        "--runslow", action="store_true", default=False,
        help="also run tests marked `slow`: real model inference and renders.",
    )


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers",
        "slow: runs real model inference or a render. Opt in with --runslow "
        "or SEMKIN_SLOW_TESTS=1.",
    )
    config.addinivalue_line(
        "markers",
        "requires_model(name): needs the named checkpoint from the model "
        "registry. Skipped unless it is cached (or SEMKIN_FETCH_IN_TESTS=1).",
    )


def _slow_enabled(config) -> bool:
    return bool(config.getoption("--runslow")
                or os.environ.get("SEMKIN_SLOW_TESTS") == "1")


def _model_available(name: str) -> bool:
    if os.environ.get("SEMKIN_FETCH_IN_TESTS") == "1":
        return True
    try:
        from semantic_kinematics.models.download import is_cached
    except ImportError:
        return False
    return is_cached(name)


def pytest_collection_modifyitems(config, items) -> None:
    slow_skip = pytest.mark.skip(
        reason="slow; run with --runslow or SEMKIN_SLOW_TESTS=1"
    )
    for item in items:
        if "slow" in item.keywords and not _slow_enabled(config):
            item.add_marker(slow_skip)
        marker = item.get_closest_marker("requires_model")
        if marker is not None:
            name = marker.args[0]
            if not _model_available(name):
                item.add_marker(pytest.mark.skip(
                    reason=f"model {name!r} not cached; fetch it with "
                           f"`semkin models fetch {name}` or set "
                           f"SEMKIN_FETCH_IN_TESTS=1"
                ))


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    """Say what was held back, so a fast run cannot be mistaken for a full one."""

    if _slow_enabled(config):
        return
    held = sum(1 for report in terminalreporter.stats.get("skipped", [])
               if "--runslow" in str(getattr(report, "longrepr", "")))
    if held:
        terminalreporter.write_line(
            f"{held} slow tests were not run (model inference, renders). "
            f"Run them with: pytest --runslow",
            yellow=True,
        )
