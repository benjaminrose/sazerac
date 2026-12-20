"""Model specification: a versioned, JSON-safe description of theory and cosmology."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sazerac import components
from sazerac.cosmology import Cosmology
from sazerac.sntheory import SNTheory

__all__ = ["SPEC_VERSION", "model_to_spec", "model_from_spec"]

SPEC_VERSION = 1
_KEYS = ("spec_version", "theory", "cosmology")


def model_to_spec(theory: SNTheory, cosmology: Cosmology) -> dict[str, Any]:
    """Return the versioned spec dict for a theory and cosmology."""
    return {
        "spec_version": SPEC_VERSION,
        "theory": theory.to_spec(),
        "cosmology": cosmology.to_spec(),
    }


def model_from_spec(spec: Mapping[str, Any]) -> tuple[SNTheory, Cosmology]:
    """Rebuild a theory and cosmology, rejecting bad versions and unknown keys."""
    version = spec.get("spec_version")
    if isinstance(version, bool) or version != SPEC_VERSION:
        raise ValueError(
            f"Unsupported or missing spec_version {version!r}; "
            f"supported: {SPEC_VERSION}"
        )
    unknown = sorted(set(spec) - set(_KEYS))
    if unknown:
        raise ValueError(f"Unknown key(s) {unknown} in model spec; allowed: {_KEYS}")
    missing = [k for k in _KEYS if k not in spec]
    if missing:
        raise ValueError(f"Missing key(s) {missing} in model spec")
    cosmology = components.from_spec("cosmology", spec["cosmology"])
    if not isinstance(cosmology, Cosmology):
        raise ValueError(f"cosmology spec built {type(cosmology).__name__}")
    return SNTheory.from_spec(spec["theory"]), cosmology
