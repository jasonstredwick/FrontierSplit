"""Core primitive layers and structural pipeline combinators for the model DSL."""

from __future__ import annotations

import dataclasses
import operator
import torch
import torch.fx

from frontiersplit.models import selector as fs_selector
from frontiersplit.models import spec as fs_spec
from frontiersplit.models import types as fs_types
from frontiersplit.models.dsl import term as fs_term


@dataclasses.dataclass(frozen=True, kw_only=True)
class Embedding(fs_term.PipelineTerm):
    weight: fs_spec.TensorSpec

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.weight.is_dynamic or len(self.weight.shape) != 2:
            raise ValueError(f"Embedding.weight must be a static 2D TensorSpec, got {self.weight}")

    def _Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node) -> torch.fx.Node:
        sel = fs_selector.GenerateInstance(indices=indices, selector=self.selector)
        weight_sel = fs_selector.Extend(name="weight", selector=sel)
        weight = graph.get_attr(self._Flatten(selector=weight_sel), type_expr=(weight_sel,))
        return graph.call_function(torch.nn.functional.embedding, args=(x, weight), type_expr=(sel,))


@dataclasses.dataclass(frozen=True, kw_only=True)
class Linear(fs_term.PipelineTerm):
    weight: fs_spec.TensorSpec

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.weight.is_dynamic or len(self.weight.shape) != 2:
            raise ValueError(f"Linear.weight must be a static 2D TensorSpec, got {self.weight}")

    def _Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node) -> torch.fx.Node:
        sel = fs_selector.GenerateInstance(indices=indices, selector=self.selector)
        weight_sel = fs_selector.Extend(name="weight", selector=sel)
        weight = graph.get_attr(self._Flatten(selector=weight_sel), type_expr=(weight_sel,))
        return graph.call_function(torch.nn.functional.linear, args=(x, weight), type_expr=(sel,))


@dataclasses.dataclass(frozen=True, kw_only=True)
class Parallel(fs_term.PipelineTerm):
    count: fs_types.PositiveInt
    body: fs_types.NonEmptySeq[fs_term.PipelineTerm]

    def Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node | None = None) -> None:
        if x is not None and type(x) is not torch.fx.Node:
            raise TypeError("x must be of type torch.fx.Node.")
        if self.src is not None:
            x = self._ResolveRef(graph=graph, ref=self.src)
        if type(x) is not torch.fx.Node:
            raise TypeError("x must be of type torch.fx.Node.")

        body_sel = str(fs_selector.GenerateInstance(indices=indices, selector=self.selector))
        for i in range(self.count):
            cur = x
            unit_indices = (*indices, i)
            for step in self.body:
                cur = step.Lower(graph=graph, indices=unit_indices, x=cur)
            cur.type = (*cur.type, fs_selector.Selector(path=f"{body_sel}[{i}]"))


@dataclasses.dataclass(frozen=True, kw_only=True)
class RMSNorm(fs_term.PipelineTerm):
    eps: fs_types.PositiveFloat
    weight: fs_spec.TensorSpec

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.weight.is_dynamic or len(self.weight.shape) != 1:
            raise ValueError(f"RMSNorm.weight must be a static 1D TensorSpec, got {self.weight}")

    def _Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node) -> torch.fx.Node:
        sel = fs_selector.GenerateInstance(indices=indices, selector=self.selector)
        weight_sel = fs_selector.Extend(name="weight", selector=sel)
        in_dtype = self.weight.dtype
        weight = graph.get_attr(self._Flatten(selector=weight_sel), type_expr=(weight_sel,))
        xf = graph.call_function(torch.Tensor.to, args=(x,), kwargs={"dtype": torch.float32})
        sq = graph.call_function(torch.pow, args=(xf, 2))
        var = graph.call_function(torch.mean, args=(sq,), kwargs={"dim": -1, "keepdim": True})
        eps_var = graph.call_function(operator.add, args=(var, self.eps))
        inv_std = graph.call_function(torch.rsqrt, args=(eps_var,))
        normed_fp32 = graph.call_function(operator.mul, args=(xf, inv_std))
        normed = graph.call_function(torch.Tensor.to, args=(normed_fp32,), kwargs={"dtype": in_dtype})
        return graph.call_function(operator.mul, args=(weight, normed), type_expr=(sel,))


@dataclasses.dataclass(frozen=True, kw_only=True)
class Repeat(fs_term.PipelineTerm):
    count: fs_types.PositiveInt
    body: fs_types.NonEmptySeq[fs_term.PipelineTerm]

    def _Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node) -> torch.fx.Node:
        body_sel = str(fs_selector.GenerateInstance(indices=indices, selector=self.selector))
        cur = x
        for i in range(self.count):
            iter_indices = (*indices, i)
            for step in self.body:
                cur = step.Lower(graph=graph, indices=iter_indices, x=cur)
            cur.type = (*cur.type, fs_selector.Selector(path=f"{body_sel}[{i}]"))
        return cur


@dataclasses.dataclass(frozen=True, kw_only=True)
class Residual(fs_term.PipelineTerm):
    steps: fs_types.NonEmptySeq[fs_term.PipelineTerm]

    def _Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node) -> torch.fx.Node:
        sel = fs_selector.GenerateInstance(indices=indices, selector=self.selector)
        cur = x
        for step in self.steps:
            cur = step.Lower(graph=graph, indices=indices, x=cur)
        return graph.call_function(operator.add, args=(x, cur), type_expr=(sel,))


@dataclasses.dataclass(frozen=True, kw_only=True)
class SwiGLU(fs_term.PipelineTerm):
    gate_proj: Linear
    up_proj: Linear
    down_proj: Linear

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.gate_proj.weight != self.up_proj.weight:
            raise ValueError(
                f"SwiGLU gate_proj ({self.gate_proj.weight}) and up_proj ({self.up_proj.weight}) must match"
            )
        inter_dim, _ = self.gate_proj.weight.shape
        if self.down_proj.weight.dtype != self.gate_proj.weight.dtype or self.down_proj.weight.shape[1] != inter_dim:
            raise ValueError(
                f"SwiGLU.down_proj ({self.down_proj.weight}) incompatible with gate/up ({self.gate_proj.weight})"
            )

    def _Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node) -> torch.fx.Node:
        gate = self.gate_proj.Lower(graph=graph, indices=indices, x=x)
        up = self.up_proj.Lower(graph=graph, indices=indices, x=x)
        act = graph.call_function(torch.nn.functional.silu, args=(gate,))
        hidden = graph.call_function(operator.mul, args=(act, up))
        return self.down_proj.Lower(graph=graph, indices=indices, x=hidden)
