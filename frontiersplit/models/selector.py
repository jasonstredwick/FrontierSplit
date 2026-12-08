"""Selector representation and tree traversal for model definitions."""

from __future__ import annotations

import collections
import dataclasses
import typing

from collections.abc import Mapping, Sequence

from frontiersplit.models import types as fs_types


LOOP_KEYWORDS: frozenset[str] = frozenset({"body"})

_TYPE_HINTS_CACHE: dict[type, dict[str, object]] = {}


@dataclasses.dataclass(frozen=True, kw_only=True)
class Selector:
    path: str

    def __repr__(self) -> str:
        return f"Selector({self.path!r})"

    def __str__(self) -> str:
        return self.path


@dataclasses.dataclass(frozen=True, kw_only=True)
class Selectable:
    _selector: fs_types.NotSelectable[Selector | None] = dataclasses.field(default=None, init=False, repr=False, compare=False)

    @property
    def selector(self) -> Selector:
        if self._selector is None:
            raise RuntimeError(f"{type(self).__name__}.selector accessed before Traverse")
        return self._selector


def Extend(*, name: str, selector: Selector) -> Selector:
    if not isinstance(selector, Selector):
        raise TypeError(f"Expected Selector, got {type(selector).__name__}")
    if not isinstance(name, str):
        raise TypeError(f"Selector segment name must be str, got {type(name).__name__}")
    if not (name.isascii() and name.isidentifier()):
        raise ValueError(f"Selector segment name must be a valid ASCII identifier, got {name!r}")
    return Selector(path=f"{str(selector)}.{name}")


def GenerateInstance(*, indices: Sequence[int], selector: Selector) -> Selector:
    if not isinstance(selector, Selector):
        raise TypeError(f"Expected Selector, got {type(selector).__name__}")
    if not isinstance(indices, Sequence) or isinstance(indices, (str, bytes, bytearray)):
        raise TypeError(f"indices must be a Sequence of int, got {type(indices).__name__}")
    for idx in indices:
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            raise ValueError(f"Loop index must be an int >= 0, got {idx!r}")

    parts = str(selector).split("[*]")
    expected = len(parts) - 1
    if len(indices) != expected:
        raise ValueError(f"Selector {str(selector)!r} expects {expected} loop indices, got {len(indices)}")
    if expected == 0:
        return selector
    segments = [parts[0], *(f"[{idx}]{part}" for idx, part in zip(indices, parts[1:], strict=True))]
    return Selector(path="".join(segments))


# Current expectation is this is only called during dsl.py for Model.__post_init__.
def Traverse(*, model: Selectable) -> Mapping[str, object]:
    if not isinstance(model, Selectable):
        raise TypeError(f"Expected Selectable, got {type(model).__name__}")
    entries: dict[str, object] = {}
    prefix = type(model).__name__
    _RecordEntry(entries=entries, path=prefix, value=model)
    _TraverseObject(entries=entries, obj=model, prefix=prefix)
    return entries


def _GetTypeHints(*, cls: type) -> dict[str, object]:
    hints = _TYPE_HINTS_CACHE.get(cls)
    if hints is None:
        hints = typing.get_type_hints(cls)
        _TYPE_HINTS_CACHE[cls] = hints
    return hints


def _RecordEntry(*, entries: dict[str, object], path: str, value: object) -> None:
    if path in entries:
        raise ValueError(f"Duplicate selector path {path!r}")
    entries[path] = value


def _TraverseMapping(*, entries: dict[str, object], mapping: Mapping[str, Selectable], prefix: str) -> None:
    for k, v in mapping.items():
        v_path = f"{prefix}.{k}"
        _RecordEntry(entries=entries, path=v_path, value=v)
        _TraverseObject(entries=entries, obj=v, prefix=v_path)


def _TraverseObject(*, entries: dict[str, object], obj: Selectable, prefix: str) -> None:
    if obj._selector is not None:
        raise ValueError(f"Selectable {type(obj).__name__} is already bound to {obj._selector.path!r}")
    object.__setattr__(obj, "_selector", Selector(path=prefix))

    hints = _GetTypeHints(cls=type(obj))
    for field in dataclasses.fields(obj):
        if typing.get_origin(hints.get(field.name)) is fs_types.NotSelectable:
            continue
        field_path = f"{prefix}.{field.name}"
        val = getattr(obj, field.name)
        if isinstance(val, Mapping):
            if not val:
                raise ValueError(f"{field_path} must be a non-empty Mapping of Selectable")
            if not all(isinstance(v, Selectable) for v in val.values()):
                raise TypeError(f"{field_path} values must be Selectable")
            _TraverseMapping(entries=entries, mapping=val, prefix=field_path)
        elif isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
            if not val:
                raise ValueError(f"{field_path} must be a non-empty Sequence of Selectable")
            if not all(isinstance(item, Selectable) for item in val):
                raise TypeError(f"{field_path} items must be Selectable")
            seq_prefix = f"{prefix}[*]" if field.name in LOOP_KEYWORDS else prefix
            _TraverseSequence(entries=entries, items=val, prefix=seq_prefix)
        else:
            _RecordEntry(entries=entries, path=field_path, value=val)
            if isinstance(val, Selectable):
                _TraverseObject(entries=entries, obj=val, prefix=field_path)


def _TraverseSequence(*, entries: dict[str, object], items: Sequence[Selectable], prefix: str) -> None:
    type_counts = collections.Counter(type(item) for item in items)
    type_seen: dict[type, int] = collections.defaultdict(int)
    for item in items:
        cls = type(item)
        segment = cls.__name__ if type_counts[cls] == 1 else f"{cls.__name__}[{type_seen[cls]}]"
        type_seen[cls] += 1
        item_path = f"{prefix}.{segment}"
        _RecordEntry(entries=entries, path=item_path, value=item)
        _TraverseObject(entries=entries, obj=item, prefix=item_path)
