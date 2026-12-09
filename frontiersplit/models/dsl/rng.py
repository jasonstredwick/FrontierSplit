"""Random number generation terms for lowered torch.fx model graphs."""

from __future__ import annotations

import dataclasses
import operator
import torch
import torch.fx

from frontiersplit.models import selector as fs_selector
from frontiersplit.models.dsl import term as fs_term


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
class SplitMix64(fs_term.PipelineTerm):
    def _Lower(self, *, graph: torch.fx.Graph, indices: tuple[int, ...], x: torch.fx.Node) -> torch.fx.Node:
        sel = fs_selector.GenerateInstance(indices=indices, selector=self.selector)
        attr_prefix = self._Flatten(selector=sel)
        rng_step = graph.get_attr(f"{attr_prefix}_step")

        new_step = graph.call_function(torch.Tensor.add_, args=(rng_step, 1))
        step_offset = graph.call_function(operator.mul, args=(new_step, _SPLITMIX_GAMMA))
        z0 = graph.call_function(operator.add, args=(x, step_offset))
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
        return graph.call_function(operator.truediv, args=(u_fp32, _SPLITMIX_UNIT_DIV), type_expr=(sel,))
