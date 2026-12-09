"""Multi-head / grouped-query self-attention DSL term."""

from __future__ import annotations

import dataclasses
import math
import operator
import torch
import torch.fx

from collections.abc import Callable

from frontiersplit.models import kv_attention as fs_kv_attention
from frontiersplit.models import kv_cache as fs_kv_cache
from frontiersplit.models import spec as fs_spec
from frontiersplit.models import types as fs_types
from frontiersplit.models.dsl import primitives as fs_primitives
from frontiersplit.models.dsl import term as fs_term


@dataclasses.dataclass(frozen=True, kw_only=True)
class Attention(fs_term.PipelineTerm):
    head_dim: fs_types.EvenPositiveInt
    num_q_heads: fs_types.PositiveInt
    num_kv_heads: fs_types.PositiveInt
    rope_theta: fs_types.PositiveFloat
    q_proj: fs_primitives.Linear
    k_proj: fs_primitives.Linear
    v_proj: fs_primitives.Linear
    o_proj: fs_primitives.Linear
    kernel: fs_types.NotSelectable[Callable] = fs_kv_attention.AttendDecodeLoop

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"Attention.num_q_heads ({self.num_q_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )

        dtype = self.q_proj.weight.dtype
        _, in_dim = self.q_proj.weight.shape
        expected_q = fs_spec.TensorSpec(dtype=dtype, shape=(self.num_q_heads * self.head_dim, in_dim))
        expected_kv = fs_spec.TensorSpec(dtype=dtype, shape=(self.num_kv_heads * self.head_dim, in_dim))
        if self.q_proj.weight != expected_q:
            raise ValueError(f"Attention.q_proj ({self.q_proj.weight}) != {expected_q}")
        if self.k_proj.weight != expected_kv or self.v_proj.weight != expected_kv:
            raise ValueError(
                f"Attention K/V projections ({self.k_proj.weight}, {self.v_proj.weight}) != {expected_kv}"
            )
        if self.o_proj.weight.dtype != dtype or self.o_proj.weight.shape[1] != expected_q.shape[0]:
            raise ValueError(
                f"Attention.o_proj ({self.o_proj.weight}) incompatible with Q width ({expected_q.shape[0]})"
            )

    def _Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node) -> torch.fx.Node:
        in_dtype = self.q_proj.weight.dtype
        half = self.head_dim // 2
        local_layer = indices[0] if indices else 0

        q_proj = self.q_proj.Lower(graph=graph, indices=indices, x=x)
        k_proj = self.k_proj.Lower(graph=graph, indices=indices, x=x)
        v_proj = self.v_proj.Lower(graph=graph, indices=indices, x=x)

        q_heads = graph.call_function(torch.reshape, args=(q_proj, (1, self.num_q_heads, self.head_dim)))
        k_heads = graph.call_function(torch.reshape, args=(k_proj, (1, self.num_kv_heads, self.head_dim)))
        v_heads = graph.call_function(torch.reshape, args=(v_proj, (1, self.num_kv_heads, self.head_dim)))

        kv_pool = graph.get_attr(fs_kv_cache.POOL_ATTR)
        num_tokens = graph.get_attr(fs_kv_cache.NUM_TOKENS_ATTR)
        page_ids = graph.get_attr(fs_kv_cache.PAGE_IDS_ATTR)
        positions = graph.call_function(torch.Tensor.to, args=(num_tokens,), kwargs={"dtype": torch.float32})

        first_row = graph.call_function(torch.select, args=(q_proj, 0, 0))
        half_slice = graph.call_function(torch.narrow, args=(first_row, 0, 0, half))
        ones_h = graph.call_function(torch.ones_like, args=(half_slice,), kwargs={"dtype": torch.float32})
        cum_h = graph.call_function(torch.cumsum, args=(ones_h, 0))
        step_idx = graph.call_function(operator.sub, args=(cum_h, 1.0))
        exponents = graph.call_function(operator.mul, args=(step_idx, 2.0 / self.head_dim))
        rope_base = graph.call_function(torch.pow, args=(self.rope_theta, exponents))
        inv_freq = graph.call_function(operator.truediv, args=(1.0, rope_base))

        freqs = graph.call_function(torch.outer, args=(positions, inv_freq))
        emb = graph.call_function(torch.cat, args=((freqs, freqs),), kwargs={"dim": -1})
        cos_fp32 = graph.call_function(torch.cos, args=(emb,))
        cos = graph.call_function(torch.Tensor.to, args=(cos_fp32,), kwargs={"dtype": in_dtype})
        sin_fp32 = graph.call_function(torch.sin, args=(emb,))
        sin = graph.call_function(torch.Tensor.to, args=(sin_fp32,), kwargs={"dtype": in_dtype})

        q1 = graph.call_function(torch.narrow, args=(q_heads, -1, 0, half))
        q2 = graph.call_function(torch.narrow, args=(q_heads, -1, half, half))
        q_neg = graph.call_function(torch.neg, args=(q2,))
        q_rot_half = graph.call_function(torch.cat, args=((q_neg, q1),), kwargs={"dim": -1})
        q_cos = graph.call_function(operator.mul, args=(q_heads, cos))
        q_sin = graph.call_function(operator.mul, args=(q_rot_half, sin))
        q_rot = graph.call_function(operator.add, args=(q_cos, q_sin))

        k1 = graph.call_function(torch.narrow, args=(k_heads, -1, 0, half))
        k2 = graph.call_function(torch.narrow, args=(k_heads, -1, half, half))
        k_neg = graph.call_function(torch.neg, args=(k2,))
        k_rot_half = graph.call_function(torch.cat, args=((k_neg, k1),), kwargs={"dim": -1})
        k_cos = graph.call_function(operator.mul, args=(k_heads, cos))
        k_sin = graph.call_function(operator.mul, args=(k_rot_half, sin))
        k_rot = graph.call_function(operator.add, args=(k_cos, k_sin))

        attn_out = graph.call_function(
            self.kernel,
            kwargs={
                "k_new": k_rot,
                "kv_pool": kv_pool,
                "local_layer": local_layer,
                "num_tokens": num_tokens,
                "page_ids": page_ids,
                "q": q_rot,
                "scaling": 1.0 / math.sqrt(self.head_dim),
                "v_new": v_heads,
            },
        )
        attn_flat = graph.call_function(torch.reshape, args=(attn_out, (1, self.num_q_heads * self.head_dim)))
        return self.o_proj.Lower(graph=graph, indices=indices, x=attn_flat)
