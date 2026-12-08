"""Semantic domain type aliases enforced by validation.ValidateTypes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


# Numeric semantic types
type EvenPositiveInt = int
type FiniteFloat = float
type FiniteScalar = bool | int | float
type NonNegativeFloat = float
type NonNegativeInt = int
type PositiveFloat = float
type PositiveInt = int
type PowerOfTwoInt = int

# String semantic types
type Identifier = str
type NonEmptyStr = str

# Collection semantic types
type NonEmptyMap[K, V] = Mapping[K, V]
type NonEmptySeq[T] = Sequence[T]

# Field modifier types
type NotSelectable[T] = T
