"""Random number generation terms and state-seeding helpers for lowered torch.fx model graphs."""

from __future__ import annotations

import dataclasses
import operator
import torch
import torch.fx

from frontiersplit.models import selector as fs_selector
from frontiersplit.models.dsl import term as fs_term


_MANTISSA_MASK_23 = 0x7FFFFF
_MANTISSA_UNIT_DIV = float(1 << 23)

# Signed two's-complement int64 SplitMix64 constants (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9,
# 0x94D049BB133111EB) and logical-right-shift masks (torch.bitwise_right_shift on int64/int32 is arithmetic).
_SPLITMIX_GAMMA = -7046029254386353131
_SPLITMIX_GAMMA_U64 = 0x9E3779B97F4A7C15
_SPLITMIX_MASK_31 = 0x1FFFFFFFF
_SPLITMIX_MASK_33 = 0x1FFFFFFFFF
_SPLITMIX_MASK_34 = 0x3FFFFFFFF
_SPLITMIX_MUL1 = -4658895280553007687
_SPLITMIX_MUL1_U64 = 0xBF58476D1CE4E5B9
_SPLITMIX_MUL2 = -7723592293110705685
_SPLITMIX_MUL2_U64 = 0x94D049BB133111EB

_UINT32_MASK = 0xFFFFFFFF
_UINT32_MOD = 1 << 32
_UINT32_SIGN_BIT = 1 << 31
_UINT64_MASK = 0xFFFFFFFFFFFFFFFF
_UINT64_MOD = 1 << 64
_UINT64_SIGN_BIT = 1 << 63

_XOSHIRO_ROT_MASK_11 = 0x7FF


@dataclasses.dataclass(frozen=True, kw_only=True)
class SplitMix64(fs_term.Term):
    def _Lower(self, *, graph: torch.fx.Graph) -> torch.fx.Node:
        sel = fs_selector.GenerateInstance(indices=(), selector=self.selector)
        attr_prefix = self._Flatten(selector=sel)
        state = graph.get_attr(f"{attr_prefix}_state")

        z0 = graph.call_function(torch.Tensor.add_, args=(state, _SPLITMIX_GAMMA))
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
        u_bits_23 = graph.call_function(torch.bitwise_and, args=(u_bits, _MANTISSA_MASK_23))
        u_fp32 = graph.call_function(torch.Tensor.to, args=(u_bits_23,), kwargs={"dtype": torch.float32})
        return graph.call_function(operator.truediv, args=(u_fp32, _MANTISSA_UNIT_DIV), type_expr=(sel,))


@dataclasses.dataclass(frozen=True, kw_only=True)
class Xoshiro128Plus(fs_term.Term):
    def _Lower(self, *, graph: torch.fx.Graph) -> torch.fx.Node:
        sel = fs_selector.GenerateInstance(indices=(), selector=self.selector)
        attr_prefix = self._Flatten(selector=sel)
        state = graph.get_attr(f"{attr_prefix}_state")

        s0 = graph.call_function(torch.select, args=(state, -1, 0))
        s1 = graph.call_function(torch.select, args=(state, -1, 1))
        s2 = graph.call_function(torch.select, args=(state, -1, 2))
        s3 = graph.call_function(torch.select, args=(state, -1, 3))

        res = graph.call_function(operator.add, args=(s0, s3))
        u_shr = graph.call_function(torch.bitwise_right_shift, args=(res, 9))
        u_bits_23 = graph.call_function(torch.bitwise_and, args=(u_shr, _MANTISSA_MASK_23))
        u_fp32 = graph.call_function(torch.Tensor.to, args=(u_bits_23,), kwargs={"dtype": torch.float32})

        t = graph.call_function(torch.bitwise_left_shift, args=(s1, 9))
        s2_a = graph.call_function(torch.bitwise_xor, args=(s2, s0))
        s3_a = graph.call_function(torch.bitwise_xor, args=(s3, s1))
        s1_new = graph.call_function(torch.bitwise_xor, args=(s1, s2_a))
        s0_new = graph.call_function(torch.bitwise_xor, args=(s0, s3_a))
        s2_new = graph.call_function(torch.bitwise_xor, args=(s2_a, t))
        s3_shl = graph.call_function(torch.bitwise_left_shift, args=(s3_a, 11))
        s3_shr = graph.call_function(torch.bitwise_right_shift, args=(s3_a, 21))
        s3_rot_hi = graph.call_function(torch.bitwise_and, args=(s3_shr, _XOSHIRO_ROT_MASK_11))
        s3_new = graph.call_function(torch.bitwise_or, args=(s3_shl, s3_rot_hi))

        next_state = graph.call_function(torch.stack, args=((s0_new, s1_new, s2_new, s3_new),), kwargs={"dim": -1})
        graph.call_function(torch.Tensor.copy_, args=(state, next_state))
        return graph.call_function(operator.truediv, args=(u_fp32, _MANTISSA_UNIT_DIV), type_expr=(sel,))


def SeedSplitMix64(*, seed: int) -> torch.Tensor:
    s = _RequireIntSeed(seed=seed)
    return torch.tensor([_ToSignedInt64(u64=s)], dtype=torch.int64)


def SeedXoshiro128Plus(*, seed: int) -> torch.Tensor:
    s = _RequireIntSeed(seed=seed) & _UINT64_MASK
    z_a, s = _SplitMix64NextU64(state_u64=s)
    z_b, _ = _SplitMix64NextU64(state_u64=s)
    words = (
        _ToSignedInt32(u32=z_a),
        _ToSignedInt32(u32=z_a >> 32),
        _ToSignedInt32(u32=z_b),
        _ToSignedInt32(u32=z_b >> 32),
    )
    return torch.tensor([words], dtype=torch.int32)


def _RequireIntSeed(*, seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be int, got {type(seed).__name__}")
    return seed


def _SplitMix64NextU64(*, state_u64: int) -> tuple[int, int]:
    next_u64 = (state_u64 + _SPLITMIX_GAMMA_U64) & _UINT64_MASK
    z = next_u64
    z = ((z ^ (z >> 30)) * _SPLITMIX_MUL1_U64) & _UINT64_MASK
    z = ((z ^ (z >> 27)) * _SPLITMIX_MUL2_U64) & _UINT64_MASK
    z = (z ^ (z >> 31)) & _UINT64_MASK
    return z, next_u64


def _ToSignedInt32(*, u32: int) -> int:
    masked = u32 & _UINT32_MASK
    return masked - _UINT32_MOD if (masked & _UINT32_SIGN_BIT) else masked


def _ToSignedInt64(*, u64: int) -> int:
    masked = u64 & _UINT64_MASK
    return masked - _UINT64_MOD if (masked & _UINT64_SIGN_BIT) else masked
