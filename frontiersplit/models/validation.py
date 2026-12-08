"""Runtime type-annotation and semantic domain validation for dataclass instances."""

from __future__ import annotations

import dataclasses
import math
import types
import typing

from collections.abc import Callable, Mapping, Sequence

from frontiersplit.models import types as fs_types


_TYPE_HINTS_CACHE: dict[type, dict[str, object]] = {}


def ValidateTypes(*, obj: object) -> None:
    if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
        raise TypeError(f"Expected a dataclass instance, got {type(obj).__name__}")
    cls = type(obj)
    hints = _GetTypeHints(cls=cls)
    for field in dataclasses.fields(obj):
        try:
            _ValidateValue(expected=hints[field.name], value=getattr(obj, field.name))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"{cls.__name__}.{field.name} {exc}") from None


def _GetTypeHints(*, cls: type) -> Mapping[str, object]:
    hints = _TYPE_HINTS_CACHE.get(cls)
    if hints is None:
        hints = typing.get_type_hints(cls)
        _TYPE_HINTS_CACHE[cls] = hints
    return hints


def _IsFiniteNumber(*, value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _RequireFloat(*, value: object) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"must be float, got {type(value).__name__}")
    return value


def _RequireInt(*, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"must be int, got {type(value).__name__}")
    return value


def _RequireStr(*, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"must be str, got {type(value).__name__}")
    return value


def _ValidateDict(*, args: tuple[object, ...], value: object) -> None:
    if not isinstance(value, dict):
        raise TypeError(f"must be a dict, got {type(value).__name__}")
    if len(args) == 2:
        key_type, val_type = args
        for k, v in value.items():
            _ValidateValue(expected=key_type, value=k)
            _ValidateValue(expected=val_type, value=v)


def _ValidateEvenPositiveInt(*, args: tuple[object, ...], value: object) -> None:
    del args
    n = _RequireInt(value=value)
    if n < 2 or n % 2 != 0:
        raise ValueError(f"must be an even integer >= 2, got {n}")


def _ValidateFiniteFloat(*, args: tuple[object, ...], value: object) -> None:
    del args
    x = _RequireFloat(value=value)
    if not _IsFiniteNumber(value=x):
        raise ValueError(f"must be finite, got {x}")


def _ValidateFiniteScalar(*, args: tuple[object, ...], value: object) -> None:
    del args
    if not isinstance(value, (bool, int, float)):
        raise TypeError(f"expected bool | int | float, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"must be finite, got {value}")


def _ValidateIdentifier(*, args: tuple[object, ...], value: object) -> None:
    del args
    s = _RequireStr(value=value)
    if not (s.isascii() and s.isidentifier()):
        raise ValueError(f"must be a valid ASCII Python identifier, got {s!r}")


def _ValidateList(*, args: tuple[object, ...], value: object) -> None:
    if not isinstance(value, list):
        raise TypeError(f"must be a list, got {type(value).__name__}")
    if args:
        for item in value:
            _ValidateValue(expected=args[0], value=item)


def _ValidateMapping(*, args: tuple[object, ...], value: object) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"must be a Mapping, got {type(value).__name__}")
    if len(args) == 2:
        key_type, val_type = args
        for k, v in value.items():
            _ValidateValue(expected=key_type, value=k)
            _ValidateValue(expected=val_type, value=v)


def _ValidateNonEmptyMapping(*, args: tuple[object, ...], value: object) -> None:
    _ValidateMapping(args=args, value=value)
    if not value:
        raise ValueError("must be non-empty")


def _ValidateNonEmptySequence(*, args: tuple[object, ...], value: object) -> None:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"must be a Sequence, got {type(value).__name__}")
    if args:
        for item in value:
            _ValidateValue(expected=args[0], value=item)
    if not value:
        raise ValueError("must be non-empty")


def _ValidateNonEmptyStr(*, args: tuple[object, ...], value: object) -> None:
    del args
    s = _RequireStr(value=value)
    if not s:
        raise ValueError("must be non-empty")


def _ValidateNonNegativeFloat(*, args: tuple[object, ...], value: object) -> None:
    del args
    x = _RequireFloat(value=value)
    if not _IsFiniteNumber(value=x) or x < 0:
        raise ValueError(f"must be finite and >= 0, got {x}")


def _ValidateNonNegativeInt(*, args: tuple[object, ...], value: object) -> None:
    del args
    n = _RequireInt(value=value)
    if n < 0:
        raise ValueError(f"must be >= 0, got {n}")


def _ValidateNotSelectable(*, args: tuple[object, ...], value: object) -> None:
    if len(args) != 1:
        raise TypeError(f"NotSelectable expects 1 type argument, got {len(args)}")
    _ValidateValue(expected=args[0], value=value)


def _ValidatePositiveFloat(*, args: tuple[object, ...], value: object) -> None:
    del args
    x = _RequireFloat(value=value)
    if not _IsFiniteNumber(value=x) or x <= 0:
        raise ValueError(f"must be finite and > 0, got {x}")


def _ValidatePositiveInt(*, args: tuple[object, ...], value: object) -> None:
    del args
    n = _RequireInt(value=value)
    if n < 1:
        raise ValueError(f"must be >= 1, got {n}")


def _ValidatePowerOfTwoInt(*, args: tuple[object, ...], value: object) -> None:
    del args
    n = _RequireInt(value=value)
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"must be a power of two >= 1, got {n}")


def _ValidateSequence(*, args: tuple[object, ...], value: object) -> None:
    if not isinstance(value, Sequence):
        raise TypeError(f"must be a Sequence, got {type(value).__name__}")
    if args:
        for item in value:
            _ValidateValue(expected=args[0], value=item)


def _ValidateTuple(*, args: tuple[object, ...], value: object) -> None:
    if not isinstance(value, tuple):
        raise TypeError(f"must be a tuple, got {type(value).__name__}")
    if args == ((),):
        if value:
            raise TypeError(f"expected 0-tuple, got {len(value)}-tuple")
    elif len(args) == 2 and args[1] is Ellipsis:
        for item in value:
            _ValidateValue(expected=args[0], value=item)
    elif args:
        if len(value) != len(args):
            raise TypeError(f"expected {len(args)}-tuple, got {len(value)}-tuple")
        for item, arm in zip(value, args, strict=True):
            _ValidateValue(expected=arm, value=item)


def _ValidateUnion(*, args: tuple[object, ...], value: object) -> None:
    for arm in args:
        try:
            _ValidateValue(expected=arm, value=value)
            return
        except TypeError:
            continue
    expected_names = " | ".join(arm.__name__ if isinstance(arm, type) else str(arm) for arm in args)
    raise TypeError(f"expected {expected_names}, got {type(value).__name__}")


def _ValidateValue(*, expected: object, value: object) -> None:
    head = typing.get_origin(expected) or expected
    validator = _VALIDATORS.get(head)
    if validator is not None:
        validator(args=typing.get_args(expected), value=value)
        return

    if isinstance(expected, typing.TypeAliasType):
        _ValidateValue(expected=expected.__value__, value=value)
        return

    if isinstance(expected, type):
        if not isinstance(value, expected):
            raise TypeError(f"must be {expected.__name__}, got {type(value).__name__}")
        return

    raise TypeError(f"has unsupported type annotation {expected!r}")


_VALIDATORS: Mapping[object, Callable[..., None]] = {
    Mapping: _ValidateMapping,
    Sequence: _ValidateSequence,
    dict: _ValidateDict,
    list: _ValidateList,
    tuple: _ValidateTuple,
    types.UnionType: _ValidateUnion,
    typing.Union: _ValidateUnion,
    fs_types.EvenPositiveInt: _ValidateEvenPositiveInt,
    fs_types.FiniteFloat: _ValidateFiniteFloat,
    fs_types.FiniteScalar: _ValidateFiniteScalar,
    fs_types.Identifier: _ValidateIdentifier,
    fs_types.NonEmptyMap: _ValidateNonEmptyMapping,
    fs_types.NonEmptySeq: _ValidateNonEmptySequence,
    fs_types.NonEmptyStr: _ValidateNonEmptyStr,
    fs_types.NonNegativeFloat: _ValidateNonNegativeFloat,
    fs_types.NonNegativeInt: _ValidateNonNegativeInt,
    fs_types.NotSelectable: _ValidateNotSelectable,
    fs_types.PositiveFloat: _ValidatePositiveFloat,
    fs_types.PositiveInt: _ValidatePositiveInt,
    fs_types.PowerOfTwoInt: _ValidatePowerOfTwoInt,
}
