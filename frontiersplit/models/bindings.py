"""Typed tensor binding and initialization specifications for declarative models."""

from __future__ import annotations

import dataclasses
import string

from frontiersplit.models import types as fs_types
from frontiersplit.models import validation as fs_validation


@dataclasses.dataclass(frozen=True, kw_only=True)
class Binding:
    def __post_init__(self) -> None:
        if type(self) is Binding:
            raise TypeError("Binding cannot be instantiated directly; use a concrete binding subclass")
        fs_validation.ValidateTypes(obj=self)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Fill(Binding):
    value: fs_types.FiniteScalar


@dataclasses.dataclass(frozen=True, kw_only=True)
class HF(Binding):
    key: fs_types.NonEmptyStr
    arity: int = dataclasses.field(default=0, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if any(ch.isspace() for ch in self.key):
            raise ValueError(f"HF.key must not contain whitespace, got {self.key!r}")
        if "{{" in self.key or "}}" in self.key:
            raise ValueError(f"HF.key ({self.key!r}) must not contain escaped braces")
        try:
            parsed = list(string.Formatter().parse(self.key))
        except ValueError as exc:
            raise ValueError(f"HF.key has invalid format string {self.key!r}: {exc}") from exc

        used_indices: set[int] = set()
        had_prev_field = False
        for literal_text, field_name, format_spec, conversion in parsed:
            if field_name is None:
                continue
            if had_prev_field and not literal_text:
                raise ValueError(f"HF.key ({self.key!r}) must separate consecutive placeholders")
            had_prev_field = True
            if conversion is not None or format_spec:
                raise ValueError(f"HF.key placeholder in {self.key!r} must not use conversion or format spec")
            is_numeric = field_name.isascii() and field_name.isdigit()
            if not is_numeric or (len(field_name) > 1 and field_name[0] == "0"):
                raise ValueError(f"HF.key placeholder {{{field_name}}} in {self.key!r} must be a positional index")
            used_indices.add(int(field_name))

        arity = len(used_indices)
        if used_indices != set(range(arity)):
            raise ValueError(
                f"HF.key ({self.key!r}) must use contiguous placeholders {list(range(arity))}, "
                f"got {sorted(used_indices)}"
            )

        resolved = self.key.format(*([0] * arity))
        for raw_seg, seg in zip(self.key.split("."), resolved.split("."), strict=True):
            is_ident = seg.isascii() and seg.isidentifier()
            is_bare_placeholder = raw_seg.startswith("{") and raw_seg.endswith("}")
            is_index = (
                ("{" not in raw_seg or is_bare_placeholder)
                and seg.isascii()
                and seg.isdigit()
                and (len(seg) == 1 or seg[0] != "0")
            )
            if not (is_ident or is_index):
                raise ValueError(f"HF.key ({self.key!r}) contains invalid path segment {raw_seg!r}")

        object.__setattr__(self, "arity", arity)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Normal(Binding):
    mean: fs_types.FiniteFloat
    std: fs_types.PositiveFloat


@dataclasses.dataclass(frozen=True, kw_only=True)
class Uniform(Binding):
    low: fs_types.FiniteFloat
    high: fs_types.FiniteFloat

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.low >= self.high:
            raise ValueError(f"Uniform.low ({self.low}) must be < Uniform.high ({self.high})")
