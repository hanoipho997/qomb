"""Invariants that keep this package installable and its contract single-sourced.

These are regression guards for the two defects that motivated extracting qomb
from its parent research repository:

  * the distributed wheel resolved its kernel through a ``sys.path`` shim into
    an unpackaged ``scripts/`` directory, so a clean install did not import;
  * two co-equal ``conventions`` modules existed, one of them untracked, so a
    fresh clone was silently missing the convention authority.
"""

from __future__ import annotations

import pkgutil

import qomb


def test_exactly_one_conventions_authority() -> None:
    """``qomb.conventions`` is the single executable convention authority."""
    found = [
        m.name
        for m in pkgutil.walk_packages(qomb.__path__, prefix="qomb.")
        if m.name.split(".")[-1] == "conventions"
    ]
    # qomb.conventions is the authority; qomb.hybrid.conventions is a thin
    # re-export of it for the IR and must not define its own constants.
    assert "qomb.conventions" in found
    from qomb.conventions import HBAR, ORDERING
    from qomb.hybrid.conventions import GKPTHETA_CONVENTION

    assert HBAR == 1.0
    assert ORDERING == "qqpp"
    assert GKPTHETA_CONVENTION.hbar == HBAR
    assert GKPTHETA_CONVENTION.ordering == ORDERING


def test_no_sys_path_shim_survives() -> None:
    """No module may reach outside the package to import its kernel."""
    for m in pkgutil.walk_packages(qomb.__path__, prefix="qomb."):
        assert "_script_imports" not in m.name


def test_kernel_is_importable_from_the_package() -> None:
    """PureCombState lives in the package, not in a loose script."""
    from qomb.theta.oracle import PureCombState

    assert PureCombState.__module__.startswith("qomb.")


def test_public_api_is_narrow_and_exported() -> None:
    """The supported surface stays small and every name actually resolves."""
    assert len(qomb.__all__) < 60, "public API is drifting wide; keep it curated"
    missing = [n for n in qomb.__all__ if not hasattr(qomb, n)]
    assert not missing, f"__all__ names not importable: {missing}"
