"""Base class and name registry for the components of a model."""

from __future__ import annotations

import importlib
import inspect
import sys
from abc import ABC
from collections.abc import Mapping
from types import FrameType
from typing import Any, ClassVar

import numpy as np
from pytensor.tensor import TensorVariable

from sazerac import priors
from sazerac.priors import Prior

TensorLike = float | np.ndarray | TensorVariable

_REGISTRY: dict[tuple[str, str], type[Component]] = {}


def _snapshot_registry() -> dict[tuple[str, str], type[Component]]:
    """Copy the registry so tests can restore it."""
    return dict(_REGISTRY)


def _restore_registry(snapshot: dict[tuple[str, str], type[Component]]) -> None:
    """Replace the registry contents with a snapshot."""
    _REGISTRY.clear()
    _REGISTRY.update(snapshot)


def _path(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _is_cloudpickle_rebuild() -> bool:
    """Tell whether the class being created is cloudpickle's empty copy of another."""
    # The copy has no attributes yet and has lost its qualified name and ``name=``, so
    # it looks like an ordinary empty class; only its creator identifies it. Pickles
    # refer to that function by name, and numba's bundled cloudpickle uses the same one.
    frame: FrameType | None = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_name == "_make_skeleton_class":
            return True
        frame = frame.f_back
    return False


class Component(ABC):
    """A named model component with default priors that instances may override."""

    kind: ClassVar[str]
    params: ClassVar[dict[str, Prior]] = {}
    settings_keys: ClassVar[tuple[str, ...]] = ()
    _name: ClassVar[str]
    _abstract: ClassVar[bool] = True

    def __init_subclass__(
        cls, *, name: str | None = None, abstract: bool = False, **kwargs: Any
    ) -> None:
        super().__init_subclass__(**kwargs)
        cls._abstract = abstract
        if abstract or getattr(cls, "kind", None) is None:
            return
        # Only the original registers; cloudpickle copies its ``_name`` afterwards.
        if _is_cloudpickle_rebuild():
            return
        cls._name = name or cls.__name__
        key = (cls.kind, cls._name)
        existing = _REGISTRY.get(key)
        if (
            existing is not None
            and existing is not cls
            and _path(existing) != _path(cls)
        ):
            raise ValueError(
                f"{cls.kind} {cls._name!r} is already registered by "
                f"{_path(existing)}; cannot register {_path(cls)}"
            )
        _REGISTRY[key] = cls

    def __init__(self, priors: Mapping[str, Prior] | None = None) -> None:
        overrides = dict(priors or {})
        unknown = sorted(set(overrides) - set(self.params))
        if unknown:
            raise ValueError(
                f"Unknown prior name(s) {unknown} for {type(self).__name__}; "
                f"valid names: {sorted(self.params)}"
            )
        self._overrides = overrides

    @classmethod
    def spec_settings_keys(cls, spec: Mapping[str, Any]) -> tuple[str, ...]:
        """Return the non-prior spec keys this class accepts for the given spec."""
        return cls.settings_keys

    @classmethod
    def parse_settings(cls, settings: Mapping[str, Any]) -> dict[str, Any]:
        """Convert the settings of a spec to constructor arguments."""
        return dict(settings)

    def resolved_priors(self) -> dict[str, Prior]:
        """Return the class default priors updated with this instance's overrides."""
        return {**self.params, **self._overrides}

    def settings(self) -> dict[str, Any]:
        """Return the JSON-safe non-prior constructor arguments."""
        return {}

    def to_spec(self) -> dict[str, Any]:
        """Return a JSON-safe dict that ``components.from_spec`` rebuilds."""
        cls = type(self)
        if cls.__module__ == "sazerac" or cls.__module__.startswith("sazerac."):
            type_name = cls._name
        else:
            type_name = _path(cls)
        return {
            "type": type_name,
            "priors": {k: v.to_spec() for k, v in self.resolved_priors().items()},
            **self.settings(),
        }


def registered(kind: str) -> list[str]:
    """List the registered component names of one kind."""
    return sorted(name for k, name in _REGISTRY if k == kind)


def _import_component(kind: str, path: str) -> type[Component]:
    module_name, _, attr = path.partition(":")
    try:
        obj: Any = importlib.import_module(module_name)
        for part in attr.split("."):
            obj = getattr(obj, part)
    except Exception as exc:
        raise ValueError(f"Cannot import component {path!r}: {exc!r}") from exc
    if not (
        isinstance(obj, type)
        and issubclass(obj, Component)
        and getattr(obj, "kind", None) == kind
    ):
        raise ValueError(f"{path!r} is not a {kind} Component subclass")
    if obj._abstract or inspect.isabstract(obj):
        raise ValueError(f"{path!r} is abstract and cannot be instantiated")
    return obj


def from_spec(kind: str, spec: Mapping[str, Any]) -> Component:
    """Rebuild a component of the given kind from a ``Component.to_spec`` dict."""
    if "type" not in spec:
        raise ValueError(f"{kind} spec is missing 'type'")
    type_name = spec["type"]
    if not isinstance(type_name, str):
        raise ValueError(f"{kind} spec 'type' must be a string, got {type_name!r}")
    if ":" in type_name:
        cls = _import_component(kind, type_name)
    elif (kind, type_name) in _REGISTRY:
        cls = _REGISTRY[(kind, type_name)]
    else:
        raise ValueError(
            f"Unknown {kind} type {type_name!r}; registered: {registered(kind)}"
        )
    settings_keys = cls.spec_settings_keys(spec)
    allowed = {"type", "priors", *settings_keys}
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise ValueError(
            f"Unknown key(s) {unknown} in {kind} spec {type_name!r}; "
            f"allowed: {sorted(allowed)}"
        )
    overrides = {k: priors.from_spec(v) for k, v in spec.get("priors", {}).items()}
    settings = {k: spec[k] for k in settings_keys if k in spec}
    return cls(priors=overrides, **cls.parse_settings(settings))
