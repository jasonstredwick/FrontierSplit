"""Top-level Model container and Input/Output boundary DSL terms."""

from __future__ import annotations

import dataclasses
import torch
import torch.fx

from collections.abc import Mapping

from frontiersplit.models import bindings as fs_bindings
from frontiersplit.models import selector as fs_selector
from frontiersplit.models import spec as fs_spec
from frontiersplit.models import types as fs_types
from frontiersplit.models.dsl import term as fs_term


@dataclasses.dataclass(frozen=True, kw_only=True)
class Input(fs_term.Term):
    def __post_init__(self) -> None:
        if type(self) is Input:
            raise TypeError("Input cannot be instantiated directly; use a concrete subclass such as InputCausal")
        super().__post_init__()


@dataclasses.dataclass(frozen=True, kw_only=True)
class InputCausal(Input):
    spec: fs_types.NotSelectable[fs_spec.TensorSpec]

    def _Lower(self, *, graph: torch.fx.Graph) -> torch.fx.Node:
        sel = fs_selector.GenerateInstance(indices=(), selector=self.selector)
        return graph.placeholder(name=self._Flatten(selector=self.selector), type_expr=(sel,))


@dataclasses.dataclass(frozen=True, kw_only=True)
class InputParam(Input):
    spec: fs_types.NotSelectable[fs_spec.TensorSpec]
    default: fs_types.FiniteScalar | None

    def _Lower(self, *, graph: torch.fx.Graph) -> torch.fx.Node:
        sel = fs_selector.GenerateInstance(indices=(), selector=self.selector)
        return graph.placeholder(name=self._Flatten(selector=self.selector), type_expr=(sel,), default_value=self.default)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Model(fs_term.Term):
    bindings: fs_types.NotSelectable[Mapping[str, fs_bindings.Binding]]
    inputs: fs_types.NonEmptyMap[fs_types.Identifier, Input]
    outputs: fs_types.NonEmptyMap[fs_types.Identifier, Output]
    pipeline: fs_types.NonEmptySeq[fs_term.PipelineTerm]

    def __post_init__(self) -> None:
        super().__post_init__()
        entries = fs_selector.Traverse(model=self)
        self._ValidateBindings(entries=entries)

    def _Lower(self, *, graph: torch.fx.Graph) -> None:
        for inp in self.inputs.values():
            inp.Lower(graph=graph)
        cur: torch.fx.Node | None = None
        for step in self.pipeline:
            cur = step.Lower(graph=graph, indices=(), x=cur)
        for out in self.outputs.values():
            out.Lower(graph=graph)
        graph.output(None)

    def _ValidateBindings(self, *, entries: Mapping[str, object]) -> None:
        expected: set[str] = {path for path, val in entries.items() if isinstance(val, fs_spec.TensorSpec)}
        unknown = self.bindings.keys() - expected
        if unknown:
            raise ValueError(f"Model.bindings contains unknown or invalid paths: {sorted(unknown)}")
        missing = expected - self.bindings.keys()
        if missing:
            raise ValueError(f"Model.bindings is missing paths: {sorted(missing)}")
        for lhs, binding in self.bindings.items():
            if isinstance(binding, fs_bindings.HF) and binding.arity != lhs.count("[*]"):
                raise ValueError(
                    f"Model.bindings[{lhs!r}] ({binding.key!r}) has arity {binding.arity}, "
                    f"expected {lhs.count('[*]')}"
                )


@dataclasses.dataclass(frozen=True, kw_only=True)
class Output(fs_term.Term):
    spec: fs_types.NotSelectable[fs_spec.TensorSpec]
    src: fs_term.Ref

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.spec.is_dynamic:
            raise ValueError(f"Output.spec must be a static TensorSpec, got {self.spec}")

    def _Lower(self, *, graph: torch.fx.Graph) -> torch.fx.Node:
        sel = fs_selector.GenerateInstance(indices=(), selector=self.selector)
        src_node = self._ResolveRef(graph=graph, ref=self.src)
        out_buf = graph.get_attr(self._Flatten(selector=sel))
        return graph.call_function(torch.Tensor.copy_, args=(out_buf, src_node), type_expr=(sel,))
