"""Sanity checks that the package installs and imports."""

from __future__ import annotations

import semantic_kinematics


def test_version() -> None:
    assert semantic_kinematics.__version__


def test_primary_api_names_resolve() -> None:
    for name in semantic_kinematics.PRIMARY_API:
        assert hasattr(semantic_kinematics, name)
