"""Declarative DSL vocabulary for defining model architectures and tensor bindings."""

from __future__ import annotations

import dataclasses
import math
import operator
import torch
import torch.fx

from collections.abc import Mapping

from frontiersplit.models import bindings as fs_bindings
from frontiersplit.models import selector as fs_selector
from frontiersplit.models import spec as fs_spec
from frontiersplit.models import types as fs_types
from frontiersplit.models import validation as fs_validation


# Signed two's-complement int64 SplitMix64 constants (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9,
# 0x94D049BB133111EB) and logical-right-shift masks (torch.bitwise_right_shift on int64 is arithmetic).
_SPLITMIX_GAMMA = -7046029254386353131
_SPLITMIX_MASK_23 = 0x7FFFFF
_SPLITMIX_MASK_31 = 0x1FFFFFFFF
_SPLITMIX_MASK_33 = 0x1FFFFFFFFF
_SPLITMIX_MASK_34 = 0x3FFFFFFFF
_SPLITMIX_MUL1 = -4658895280553007687
_SPLITMIX_MUL2 = -7723592293110705685
_SPLITMIX_UNIT_DIV = float(1 << 23)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Ref:
    target: fs_types.NonEmptyStr

    def __post_init__(self) -> None:
        fs_validation.ValidateTypes(obj=self)
        if "*" in self.target or any(ch.isspace() for ch in self.target):
            raise ValueError(f"Ref.target must be a concrete selector without globs or whitespace, got {self.target!r}")


@dataclasses.dataclass(frozen=True, kw_only=True)
class Term(fs_selector.Selectable):
    def __post_init__(self) -> None:
        if type(self) is Term:
            raise TypeError("Term cannot be instantiated directly; use a concrete DSL term subclass")
        fs_validation.ValidateTypes(obj=self)

    def Lower(self, *, graph: torch.fx.Graph) -> torch.fx.Node | None:
        sel = fs_selector.GenerateInstance(indices=(), selector=self.selector)
        out = self._Lower(graph=graph)
        if out is not None:
            if not isinstance(out.type, tuple) or not out.type:
                raise RuntimeError(f"{type(self).__name__}._Lower returned a node without a selector tuple.")
            if sel not in out.type:
                out.type = (*out.type, sel)
        return out

    def _Lower(self, *, graph: torch.fx.Graph) -> torch.fx.Node | None:
        raise NotImplementedError

    def _Flatten(self, *, selector: fs_selector.Selector) -> str:
        return str(selector).replace(".", "_").replace("[", "_").replace("]", "")

    def _ResolveRef(self, *, graph: torch.fx.Graph, ref: Ref) -> torch.fx.Node:
        target_sel = fs_selector.Selector(path=ref.target)
        matches = [n for n in graph.nodes if n.type is not None and target_sel in n.type]
        if len(matches) != 1:
            raise ValueError(f"{self.selector} could not resolve reference {ref.target!r} in graph.")
        return matches[0]


@dataclasses.dataclass(frozen=True, kw_only=True)
class PipelineTerm(Term):
    src: Ref | None = None

    def __post_init__(self) -> None:
        if type(self) is PipelineTerm:
            raise TypeError("PipelineTerm cannot be instantiated directly; use a concrete pipeline term subclass")
        super().__post_init__()

    def Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node | None = None) -> torch.fx.Node:
        if x is not None and type(x) is not torch.fx.Node:
            raise TypeError("x must be of type torch.fx.Node.")
        if self.src is not None:
            x = self._ResolveRef(graph=graph, ref=self.src)
        if x is None:
            raise TypeError("x must be of type torch.fx.Node.")
        sel = fs_selector.GenerateInstance(indices=indices, selector=self.selector)
        out = self._Lower(graph=graph, indices=indices, x=x)
        if not isinstance(out.type, tuple) or not out.type:
            raise RuntimeError(f"{type(self).__name__}._Lower returned a node without a selector tuple.")
        if sel not in out.type:
            out.type = (*out.type, sel)
        return out

    def _Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node) -> torch.fx.Node:
        raise NotImplementedError


@dataclasses.dataclass(frozen=True, kw_only=True)
class Attention(PipelineTerm):
    head_dim: fs_types.EvenPositiveInt
    num_q_heads: fs_types.PositiveInt
    num_kv_heads: fs_types.PositiveInt
    rope_theta: fs_types.PositiveFloat
    q_proj: Linear
    k_proj: Linear
    v_proj: Linear
    o_proj: Linear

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
        sel = fs_selector.GenerateInstance(indices=indices, selector=self.selector)
        in_dtype = self.q_proj.weight.dtype
        half = self.head_dim // 2

        q_proj = self.q_proj.Lower(graph=graph, indices=indices, x=x)
        k_proj = self.k_proj.Lower(graph=graph, indices=indices, x=x)
        v_proj = self.v_proj.Lower(graph=graph, indices=indices, x=x)

        q_heads = graph.call_function(torch.reshape, args=(q_proj, (1, self.num_q_heads, self.head_dim)))
        k_heads = graph.call_function(torch.reshape, args=(k_proj, (1, self.num_kv_heads, self.head_dim)))
        v_heads = graph.call_function(torch.reshape, args=(v_proj, (1, self.num_kv_heads, self.head_dim)))

        attr_prefix = self._Flatten(selector=sel)
        k_cache = graph.get_attr(f"{attr_prefix}_k_cache")
        v_cache = graph.get_attr(f"{attr_prefix}_v_cache")
        cache_pos = graph.get_attr(f"{attr_prefix}_cache_pos")

        new_pos = graph.call_function(torch.Tensor.add_, args=(cache_pos, 1))
        pos_idx = graph.call_function(operator.sub, args=(new_pos, 1))
        positions = graph.call_function(torch.Tensor.to, args=(pos_idx,), kwargs={"dtype": torch.float32})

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

        k_updated = graph.call_function(torch.Tensor.index_copy_, args=(k_cache, 0, pos_idx, k_rot))
        v_updated = graph.call_function(torch.Tensor.index_copy_, args=(v_cache, 0, pos_idx, v_heads))

        cache_slice = graph.call_function(torch.select, args=(k_updated, 2, 0))
        cache_col = graph.call_function(torch.select, args=(cache_slice, 1, 0))
        ones_c = graph.call_function(torch.ones_like, args=(cache_col,), kwargs={"dtype": torch.int64})
        cum_c = graph.call_function(torch.cumsum, args=(ones_c, 0))
        cache_idx = graph.call_function(operator.sub, args=(cum_c, 1))
        unwritten = graph.call_function(torch.gt, args=(cache_idx, pos_idx))

        groups = self.num_q_heads // self.num_kv_heads
        q_grouped = graph.call_function(torch.reshape, args=(q_rot, (self.num_kv_heads, groups, self.head_dim)))
        k_t = graph.call_function(torch.permute, args=(k_updated, (1, 2, 0)))
        v_t = graph.call_function(torch.transpose, args=(v_updated, 0, 1))
        raw_scores = graph.call_function(torch.matmul, args=(q_grouped, k_t))
        scores = graph.call_function(operator.mul, args=(raw_scores, 1.0 / math.sqrt(self.head_dim)))
        scores_fp32 = graph.call_function(torch.Tensor.to, args=(scores,), kwargs={"dtype": torch.float32})
        masked_scores = graph.call_function(torch.masked_fill, args=(scores_fp32, unwritten, float("-inf")))
        probs_fp32 = graph.call_function(torch.nn.functional.softmax, args=(masked_scores,), kwargs={"dim": -1})
        probs = graph.call_function(torch.Tensor.to, args=(probs_fp32,), kwargs={"dtype": in_dtype})
        attn_out = graph.call_function(torch.matmul, args=(probs, v_t))
        attn_flat = graph.call_function(torch.reshape, args=(attn_out, (1, self.num_q_heads * self.head_dim)))
        return self.o_proj.Lower(graph=graph, indices=indices, x=attn_flat)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Embedding(PipelineTerm):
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
class Input(Term):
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
class Linear(PipelineTerm):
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
class MoE(PipelineTerm):
    top_k: fs_types.PositiveInt
    router: Linear
    experts: Parallel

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


@dataclasses.dataclass(frozen=True, kw_only=True)
class Model(Term):
    bindings: fs_types.NotSelectable[Mapping[str, fs_bindings.Binding]]
    inputs: fs_types.NonEmptyMap[fs_types.Identifier, Input]
    outputs: fs_types.NonEmptyMap[fs_types.Identifier, Output]
    pipeline: fs_types.NonEmptySeq[PipelineTerm]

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
class Output(Term):
    spec: fs_types.NotSelectable[fs_spec.TensorSpec]
    src: Ref

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.spec.is_dynamic:
            raise ValueError(f"Output.spec must be a static TensorSpec, got {self.spec}")

    def _Lower(self, *, graph: torch.fx.Graph) -> torch.fx.Node:
        sel = fs_selector.GenerateInstance(indices=(), selector=self.selector)
        src_node = self._ResolveRef(graph=graph, ref=self.src)
        out_buf = graph.get_attr(self._Flatten(selector=sel))
        return graph.call_function(torch.Tensor.copy_, args=(out_buf, src_node), type_expr=(sel,))


@dataclasses.dataclass(frozen=True, kw_only=True)
class Parallel(PipelineTerm):
    count: fs_types.PositiveInt
    body: fs_types.NonEmptySeq[PipelineTerm]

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
class RMSNorm(PipelineTerm):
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
class Repeat(PipelineTerm):
    count: fs_types.PositiveInt
    body: fs_types.NonEmptySeq[PipelineTerm]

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
class Residual(PipelineTerm):
    steps: fs_types.NonEmptySeq[PipelineTerm]

    def _Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node) -> torch.fx.Node:
        sel = fs_selector.GenerateInstance(indices=indices, selector=self.selector)
        cur = x
        for step in self.steps:
            cur = step.Lower(graph=graph, indices=indices, x=cur)
        return graph.call_function(operator.add, args=(x, cur), type_expr=(sel,))


@dataclasses.dataclass(frozen=True, kw_only=True)
class Sampler(PipelineTerm):
    min_p: Ref
    seed: Ref
    temperature: Ref
    top_k: Ref
    top_p: Ref

    def _Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node) -> torch.fx.Node:
        sel = fs_selector.GenerateInstance(indices=indices, selector=self.selector)
        min_p = self._ResolveRef(graph=graph, ref=self.min_p)
        seed = self._ResolveRef(graph=graph, ref=self.seed)
        temperature = self._ResolveRef(graph=graph, ref=self.temperature)
        top_k = self._ResolveRef(graph=graph, ref=self.top_k)
        top_p = self._ResolveRef(graph=graph, ref=self.top_p)

        attr_prefix = self._Flatten(selector=sel)
        rng_step = graph.get_attr(f"{attr_prefix}_rng_step")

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

        new_step = graph.call_function(torch.Tensor.add_, args=(rng_step, 1))
        step_offset = graph.call_function(operator.mul, args=(new_step, _SPLITMIX_GAMMA))
        z0 = graph.call_function(operator.add, args=(seed, step_offset))
        z0_shr = graph.call_function(torch.bitwise_right_shift, args=(z0, 30))
        z0_mask = graph.call_function(torch.bitwise_and, args=(z0_shr, _SPLITMIX_MASK_34))
        z0_xor = graph.call_function(torch.bitwise_xor, args=(z0, z0_mask))
        z1 = graph.call_function(operator.mul, args=(z0_xor, _SPLITMIX_MUL1))
        z1_shr = graph.call_function(torch.bitwise_right_shift, args=(z1, 27))
        z1_mask = graph.call_function(torch.bitwise_and, args=(z1_shr, _SPLITMIX_MASK_33))
        z1_xor = graph.call_function(torch.bitwise_xor, args=(z1, z1_mask))
        z2 = graph.call_function(operator.mul, args=(z1_xor, _SPLITMIX_MUL2))
        z2_shr = graph.call_function(torch.bitwise_right_shift, args=(z2, 31))
        z2_mask = graph.call_function(torch.bitwise_and, args=(z2_shr, _SPLITMIX_MASK_31))
        z3 = graph.call_function(torch.bitwise_xor, args=(z2, z2_mask))
        u_bits = graph.call_function(torch.bitwise_right_shift, args=(z3, 41))
        u_bits_23 = graph.call_function(torch.bitwise_and, args=(u_bits, _SPLITMIX_MASK_23))
        u_fp32 = graph.call_function(torch.Tensor.to, args=(u_bits_23,), kwargs={"dtype": torch.float32})
        u_unit = graph.call_function(operator.truediv, args=(u_fp32, _SPLITMIX_UNIT_DIV))
        u_2d = graph.call_function(torch.unsqueeze, args=(u_unit, -1))
        u_scaled = graph.call_function(operator.mul, args=(u_2d, cdf_last))

        not_reached = graph.call_function(torch.le, args=(cdf, u_scaled))
        not_reached_i64 = graph.call_function(torch.Tensor.to, args=(not_reached,), kwargs={"dtype": torch.int64})
        sampled_tok = graph.call_function(torch.sum, args=(not_reached_i64,), kwargs={"dim": -1})

        is_greedy = graph.call_function(torch.le, args=(temperature, 0.0))
        return graph.call_function(torch.where, args=(is_greedy, greedy_tok, sampled_tok), type_expr=(sel,))


@dataclasses.dataclass(frozen=True, kw_only=True)
class SwiGLU(PipelineTerm):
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
