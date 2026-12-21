"""Parse, Don't Validate boundary protocol (Alexis King, 2019).

Transforms untrusted external payloads into immutable, typed domain objects
before core logic consumes them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class ParseError(ValueError):
    """Raised when an untrusted payload cannot be parsed into the target typed object."""

    def __init__(
        self,
        *args: Any,
        field: str | None = None,
        raw_value: Any = None,
    ) -> None:
        super().__init__(*args)
        self.field = field
        self.raw_value = raw_value


class ParserBoundary(ABC, Generic[T]):
    """Boundary interface parsing untrusted external dictionaries/JSON into domain type T."""

    @abstractmethod
    def parse(self, raw_input: Any) -> T:
        """Parse raw input into typed domain object T or raise ParseError."""


def create_parser(target_type: type[T], parse_func: Callable[[Any], T]) -> ParserBoundary[T]:
    """Create a ParserBoundary wrapper from a parsing callable."""

    class FunctionParser(ParserBoundary[T]):
        def parse(self, raw_input: Any) -> T:
            try:
                return parse_func(raw_input)
            except Exception as e:
                raise ParseError(
                    f"Failed to parse {raw_input} into {target_type.__name__}: {e}"
                ) from e

    return FunctionParser()
