"""Interfaces for optional CLT, circuit, lens, and intervention providers."""

from __future__ import annotations

from typing import Any, Protocol


class RepresentationPlugin(Protocol):
    """A feature or concept provider that can be added without model changes."""

    name: str
    version: str

    def load(self, model: Any, tokenizer: Any) -> None: ...

    def analyze(
        self,
        layer: int,
        position: int,
        activation: Any,
    ) -> dict[str, Any]: ...


class InterventionPlugin(Protocol):
    """A causal intervention provider operating on explicit hook points."""

    name: str
    version: str

    def validate(self, specification: dict[str, Any]) -> None: ...

    def install(self, engine: Any, specification: dict[str, Any]) -> Any: ...

