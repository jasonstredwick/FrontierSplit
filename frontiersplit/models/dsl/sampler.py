"""Logit filtering and inverse-CDF token sampling DSL term."""

from __future__ import annotations

import dataclasses
import operator
import torch
import torch.fx

from frontiersplit.models import selector as fs_selector
from frontiersplit.models.dsl import rng as fs_rng
from frontiersplit.models.dsl import term as fs_term


@dataclasses.dataclass(frozen=True, kw_only=True)
class Sampler(fs_term.PipelineTerm):
    min_p: fs_term.Ref
    temperature: fs_term.Ref
    top_k: fs_term.Ref
    top_p: fs_term.Ref
    rng: fs_term.Term = dataclasses.field(default_factory=fs_rng.SplitMix64)
    seed: fs_term.Ref | None = None

    def _Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node) -> torch.fx.Node:
        sel = fs_selector.GenerateInstance(indices=indices, selector=self.selector)
        min_p = self._ResolveRef(graph=graph, ref=self.min_p)
        if self.seed is not None:
            self._ResolveRef(graph=graph, ref=self.seed)
        temperature = self._ResolveRef(graph=graph, ref=self.temperature)
        top_k = self._ResolveRef(graph=graph, ref=self.top_k)
        top_p = self._ResolveRef(graph=graph, ref=self.top_p)

        logits_fp32 = graph.call_function(torch.Tensor.to, args=(x,), kwargs={"dtype": torch.float32})
        greedy_tok = graph.call_function(torch.argmax, args=(logits_fp32,), kwargs={"dim": -1})

        ones_v = graph.call_function(torch.ones_like, args=(logits_fp32,), kwargs={"dtype": torch.int64})
        cum_v = graph.call_function(torch.cumsum, args=(ones_v, -1))
        ranks = graph.call_function(operator.sub, args=(cum_v, 1))
        vocab_len = graph.call_function(torch.sum, args=(ones_v,), kwargs={"dim": -1, "keepdim": True})
        max_rank = graph.call_function(operator.sub, args=(vocab_len, 1))

        safe_temp = graph.call_function(torch.clamp, args=(temperature,), kwargs={"min": 1e-12})
        temp_2d = graph.call_function(torch.unsqueeze, args=(safe_temp, -1))
        scaled_scores = graph.call_function(operator.truediv, args=(logits_fp32, temp_2d))

        desc_res = graph.call_function(torch.sort, args=(scaled_scores,), kwargs={"dim": -1, "descending": True})
        desc_vals = graph.call_function(operator.getitem, args=(desc_res, 0))
        top_k_i64 = graph.call_function(torch.Tensor.to, args=(top_k,), kwargs={"dtype": torch.int64})
        top_k_2d = graph.call_function(torch.unsqueeze, args=(top_k_i64, -1))
        k_minus_1 = graph.call_function(operator.sub, args=(top_k_2d, 1))
        k_nonneg = graph.call_function(torch.clamp, args=(k_minus_1,), kwargs={"min": 0})
        k_idx = graph.call_function(torch.minimum, args=(k_nonneg, max_rank))
        kth_val = graph.call_function(torch.gather, args=(desc_vals, -1, k_idx))
        below_kth = graph.call_function(torch.lt, args=(scaled_scores, kth_val))
        topk_on = graph.call_function(torch.gt, args=(top_k_2d, 0))
        topk_remove = graph.call_function(torch.logical_and, args=(below_kth, topk_on))
        topk_scores = graph.call_function(torch.masked_fill, args=(scaled_scores, topk_remove, float("-inf")))

        asc_res = graph.call_function(torch.sort, args=(topk_scores,), kwargs={"dim": -1, "descending": False})
        asc_logits = graph.call_function(operator.getitem, args=(asc_res, 0))
        asc_idx = graph.call_function(operator.getitem, args=(asc_res, 1))
        asc_probs = graph.call_function(torch.nn.functional.softmax, args=(asc_logits,), kwargs={"dim": -1})
        asc_cum = graph.call_function(torch.cumsum, args=(asc_probs, -1))
        top_p_2d = graph.call_function(torch.unsqueeze, args=(top_p, -1))
        top_p_thresh = graph.call_function(operator.sub, args=(1.0, top_p_2d))
        le_thresh = graph.call_function(torch.le, args=(asc_cum, top_p_thresh))
        not_last = graph.call_function(torch.lt, args=(ranks, max_rank))
        topp_on = graph.call_function(torch.lt, args=(top_p_2d, 1.0))
        asc_rem_keep = graph.call_function(torch.logical_and, args=(le_thresh, not_last))
        asc_rem = graph.call_function(torch.logical_and, args=(asc_rem_keep, topp_on))
        topp_remove = graph.call_function(torch.scatter, args=(asc_rem, -1, asc_idx, asc_rem))
        topp_scores = graph.call_function(torch.masked_fill, args=(topk_scores, topp_remove, float("-inf")))

        minp_probs = graph.call_function(torch.nn.functional.softmax, args=(topp_scores,), kwargs={"dim": -1})
        top_probs = graph.call_function(torch.amax, args=(minp_probs,), kwargs={"dim": -1, "keepdim": True})
        min_p_2d = graph.call_function(torch.unsqueeze, args=(min_p, -1))
        scaled_min_p = graph.call_function(operator.mul, args=(min_p_2d, top_probs))
        below_min_p = graph.call_function(torch.lt, args=(minp_probs, scaled_min_p))
        best_idx = graph.call_function(torch.argmax, args=(minp_probs,), kwargs={"dim": -1, "keepdim": True})
        not_best = graph.call_function(torch.ne, args=(ranks, best_idx))
        minp_on = graph.call_function(torch.gt, args=(min_p_2d, 0.0))
        minp_rem_keep = graph.call_function(torch.logical_and, args=(below_min_p, not_best))
        minp_remove = graph.call_function(torch.logical_and, args=(minp_rem_keep, minp_on))
        filtered_scores = graph.call_function(torch.masked_fill, args=(topp_scores, minp_remove, float("-inf")))

        final_probs = graph.call_function(torch.nn.functional.softmax, args=(filtered_scores,), kwargs={"dim": -1})
        cdf = graph.call_function(torch.cumsum, args=(final_probs, -1))
        cdf_last = graph.call_function(torch.amax, args=(cdf,), kwargs={"dim": -1, "keepdim": True})

        u_unit = self.rng.Lower(graph=graph)
        if u_unit is None:
            raise RuntimeError(f"{type(self.rng).__name__}.Lower returned None; expected a uniform tensor node.")
        u_2d = graph.call_function(torch.unsqueeze, args=(u_unit, -1))
        u_scaled = graph.call_function(operator.mul, args=(u_2d, cdf_last))

        not_reached = graph.call_function(torch.le, args=(cdf, u_scaled))
        not_reached_i64 = graph.call_function(torch.Tensor.to, args=(not_reached,), kwargs={"dtype": torch.int64})
        sampled_tok = graph.call_function(torch.sum, args=(not_reached_i64,), kwargs={"dim": -1})

        is_greedy = graph.call_function(torch.le, args=(temperature, 0.0))
        return graph.call_function(torch.where, args=(is_greedy, greedy_tok, sampled_tok), type_expr=(sel,))
