"""Sparse mixture-of-experts (MoE) DSL term."""

from __future__ import annotations

import dataclasses
import operator
import torch
import torch.fx

from frontiersplit.models import selector as fs_selector
from frontiersplit.models import types as fs_types
from frontiersplit.models.dsl import primitives as fs_primitives
from frontiersplit.models.dsl import term as fs_term


@dataclasses.dataclass(frozen=True, kw_only=True)
class MoE(fs_term.PipelineTerm):
    top_k: fs_types.PositiveInt
    router: fs_primitives.Linear
    experts: fs_primitives.Parallel

    def __post_init__(self) -> None:
        super().__post_init__()
        num_experts = self.experts.count
        if self.top_k > num_experts:
            raise ValueError(f"MoE.top_k ({self.top_k}) must be <= experts.count ({num_experts})")
        router_out, _ = self.router.weight.shape
        if router_out != num_experts:
            raise ValueError(f"MoE.router output ({router_out}) != experts.count ({num_experts})")

    def _Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node) -> torch.fx.Node:
        sel = fs_selector.GenerateInstance(indices=indices, selector=self.selector)
        in_dtype = self.router.weight.dtype
        router_logits = self.router.Lower(graph=graph, indices=indices, x=x)
        self.experts.Lower(graph=graph, indices=indices, x=x)
        num_experts = self.experts.count
        experts_sel = str(fs_selector.GenerateInstance(indices=indices, selector=self.experts.selector))
        expert_outs: list[torch.fx.Node] = []
        for i in range(num_experts):
            unit_sel = fs_selector.Selector(path=f"{experts_sel}[{i}]")
            matches = [n for n in graph.nodes if n.type is not None and unit_sel in n.type]
            if len(matches) != 1:
                raise ValueError(f"{self.selector} could not resolve expert {str(unit_sel)!r} in graph.")
            expert_outs.append(matches[0])

        logits_fp32 = graph.call_function(torch.Tensor.to, args=(router_logits,), kwargs={"dtype": torch.float32})
        probs = graph.call_function(torch.nn.functional.softmax, args=(logits_fp32,), kwargs={"dim": -1})
        topk_res = graph.call_function(torch.topk, args=(probs, self.top_k), kwargs={"dim": -1})
        top_vals = graph.call_function(operator.getitem, args=(topk_res, 0))
        top_idx = graph.call_function(operator.getitem, args=(topk_res, 1))

        denom = graph.call_function(torch.sum, args=(top_vals,), kwargs={"dim": -1, "keepdim": True})
        weights = graph.call_function(operator.truediv, args=(top_vals, denom))

        stacked = graph.call_function(torch.stack, args=(expert_outs,), kwargs={"dim": -2})
        stacked_fp32 = graph.call_function(torch.Tensor.to, args=(stacked,), kwargs={"dtype": torch.float32})
        one_hot = graph.call_function(torch.nn.functional.one_hot, args=(top_idx,), kwargs={"num_classes": num_experts})
        one_hot_fp32 = graph.call_function(torch.Tensor.to, args=(one_hot,), kwargs={"dtype": torch.float32})
        w_exp = graph.call_function(torch.unsqueeze, args=(weights, -1))
        masked_weights = graph.call_function(operator.mul, args=(w_exp, one_hot_fp32))
        routing = graph.call_function(torch.sum, args=(masked_weights,), kwargs={"dim": -2})
        r_exp = graph.call_function(torch.unsqueeze, args=(routing, -1))
        weighted = graph.call_function(operator.mul, args=(stacked_fp32, r_exp))
        summed = graph.call_function(torch.sum, args=(weighted,), kwargs={"dim": -2})
        return graph.call_function(torch.Tensor.to, args=(summed,), kwargs={"dtype": in_dtype}, type_expr=(sel,))
