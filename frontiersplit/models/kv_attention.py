"""Paged KV-cache Online Softmax loop kernels."""

from __future__ import annotations

import dataclasses
import torch

from frontiersplit.models import kv_cache_spec as fs_kv_cache_spec


@dataclasses.dataclass(kw_only=True)
class AttentionState:
    acc: torch.Tensor
    l: torch.Tensor
    m: torch.Tensor


def AttendChunk(
    *,
    acc: torch.Tensor,
    base_k_pos: torch.Tensor,
    chunk_start: torch.Tensor,
    k_chunk: torch.Tensor,
    l: torch.Tensor,
    m: torch.Tensor,
    num_tokens: int,
    q_grouped: torch.Tensor,
    q_pos: torch.Tensor,
    scaling: float,
    v_chunk: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_kv_heads, _, head_dim = q_grouped.shape
    group_size = q_grouped.shape[1] // num_tokens
    chunk_width = k_chunk.shape[1]

    scores = (
        torch.matmul(q_grouped, k_chunk.transpose(-1, -2))
        .to(dtype=torch.float32)
        .view(num_kv_heads, group_size, num_tokens, chunk_width)
        * scaling
    )

    k_pos = chunk_start.view(1, 1, 1, 1) + base_k_pos
    scores = scores.masked_fill((k_pos > q_pos) | (q_pos < 0), -torch.inf)

    chunk_m = scores.amax(dim=-1, keepdim=True)
    new_m = torch.maximum(m, chunk_m)
    safe_new_m = torch.where(new_m == -torch.inf, 0.0, new_m)
    alpha = torch.exp(m - safe_new_m)
    probs = torch.exp(scores - safe_new_m)
    new_l = l * alpha + probs.sum(dim=-1, keepdim=True)
    probs_flat = probs.to(dtype=v_chunk.dtype).view(num_kv_heads, group_size * num_tokens, chunk_width)
    chunk_acc = (
        torch.matmul(probs_flat, v_chunk)
        .to(dtype=torch.float32)
        .view(num_kv_heads, group_size, num_tokens, head_dim)
    )
    new_acc = acc * alpha + chunk_acc
    return new_acc, new_l, new_m


def AttendDecodeLoop(
    *,
    k_new: torch.Tensor,
    kv_pool: torch.Tensor,
    local_layer: int,
    num_tokens: torch.Tensor,
    page_ids: torch.Tensor,
    page_size: int = fs_kv_cache_spec.DEFAULT_PAGE_SIZE,
    q: torch.Tensor,
    scaling: float,
    v_new: torch.Tensor,
) -> torch.Tensor:
    device = q.device
    dtype = q.dtype
    _, num_q_heads, head_dim = q.shape
    _, num_kv_heads, _ = k_new.shape
    group_size = num_q_heads // num_kv_heads
    bytes_per_layer_chunk = num_kv_heads * fs_kv_cache_spec.KV_PAIR * page_size * head_dim * dtype.itemsize
    num_layers = kv_pool.shape[1] // bytes_per_layer_chunk

    pos = num_tokens.reshape((1,))
    pos_i64 = pos.to(dtype=torch.int64)
    write_chunk_idx = torch.div(pos_i64, page_size, rounding_mode="floor")
    write_offset = pos_i64 % page_size
    write_page_id = page_ids.index_select(0, write_chunk_idx).to(dtype=torch.int64)

    rows_2d = kv_pool.view(dtype).view(-1, head_dim)
    head_idx = torch.arange(num_kv_heads, device=device, dtype=torch.int64)
    flat_page_layer = write_page_id * num_layers + local_layer
    key_rows = (flat_page_layer * num_kv_heads + head_idx) * (fs_kv_cache_spec.KV_PAIR * page_size) + write_offset
    kv_rows = torch.cat((key_rows, key_rows + page_size), dim=0)
    kv_values = torch.cat((k_new.reshape(num_kv_heads, head_dim), v_new.reshape(num_kv_heads, head_dim)), dim=0)
    rows_2d.index_copy_(0, kv_rows, kv_values)

    state = ScanPages(
        kv_pool=kv_pool,
        local_layer=local_layer,
        max_pos=pos,
        num_kv_heads=num_kv_heads,
        num_layers=num_layers,
        num_tokens=1,
        page_ids=page_ids,
        page_size=page_size,
        q_grouped=q.reshape(num_kv_heads, group_size, head_dim),
        q_pos=pos.view(1, 1, 1, 1),
        scaling=scaling,
    )
    return FinalizeAttention(num_q_heads=num_q_heads, output_dtype=dtype, state=state).reshape(
        1, num_q_heads, head_dim
    )


def FinalizeAttention(*, num_q_heads: int, output_dtype: torch.dtype, state: AttentionState) -> torch.Tensor:
    _, _, num_tokens, head_dim = state.acc.shape
    denom = torch.where(state.l == 0.0, 1.0, state.l)
    out = state.acc / denom
    return out.reshape(num_q_heads, num_tokens, head_dim).to(dtype=output_dtype)


def ScanPages(
    *,
    kv_pool: torch.Tensor,
    local_layer: int,
    max_pos: torch.Tensor,
    num_kv_heads: int,
    num_layers: int,
    num_tokens: int,
    page_ids: torch.Tensor,
    page_size: int,
    q_grouped: torch.Tensor,
    q_pos: torch.Tensor,
    scaling: float,
) -> AttentionState:
    device = q_grouped.device
    dtype = q_grouped.dtype
    _, _, head_dim = q_grouped.shape
    group_size = q_grouped.shape[1] // num_tokens

    flat_pages = kv_pool.view(dtype).view(-1, num_kv_heads, fs_kv_cache_spec.KV_PAIR, page_size, head_dim)
    max_pos_i64 = max_pos.reshape((1,)).to(dtype=torch.int64)
    num_valid_pages = torch.div(max_pos_i64, page_size, rounding_mode="floor") + 1
    base_page_pos = torch.arange(page_size, device=device, dtype=torch.int32).view(1, 1, 1, page_size)

    p0 = torch.zeros((1,), dtype=torch.int64, device=device)
    acc0 = torch.zeros((num_kv_heads, group_size, num_tokens, head_dim), dtype=torch.float32, device=device)
    l0 = torch.zeros((num_kv_heads, group_size, num_tokens, 1), dtype=torch.float32, device=device)
    m0 = torch.full((num_kv_heads, group_size, num_tokens, 1), -torch.inf, dtype=torch.float32, device=device)

    def PageCond(p: torch.Tensor, acc: torch.Tensor, l: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        del acc, l, m
        return (p < num_valid_pages).any()

    def PageBody(
        p: torch.Tensor,
        acc: torch.Tensor,
        l: torch.Tensor,
        m: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        flat_idx = page_ids.index_select(0, p).to(dtype=torch.int64) * num_layers + local_layer
        chunk_kv = flat_pages.index_select(0, flat_idx).squeeze(0)
        new_acc, new_l, new_m = AttendChunk(
            acc=acc,
            base_k_pos=base_page_pos,
            chunk_start=p.to(dtype=torch.int32) * page_size,
            k_chunk=chunk_kv[:, fs_kv_cache_spec.KEY_INDEX],
            l=l,
            m=m,
            num_tokens=num_tokens,
            q_grouped=q_grouped,
            q_pos=q_pos,
            scaling=scaling,
            v_chunk=chunk_kv[:, fs_kv_cache_spec.VALUE_INDEX],
        )
        return p + 1, new_acc, new_l, new_m

    _, acc_final, l_final, m_final = torch.while_loop(PageCond, PageBody, (p0, acc0, l0, m0))
    return AttentionState(acc=acc_final, l=l_final, m=m_final)
