import dataclasses
import torch

from experiments.wave_v1 import kv_cache_spec as fs_kv_cache_spec
from frontiersplit.models import torch_pool as fs_torch_pool


TAIL_UNIT_SIZE = fs_kv_cache_spec.MIN_PAGE_SIZE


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


def AttendDecode(
    *,
    k_new: torch.Tensor,
    local_layer: int,
    num_tokens: torch.Tensor,
    page_ids: torch.Tensor,
    pool: fs_torch_pool.TorchPool,
    q: torch.Tensor,
    scaling: float,
    spec: fs_kv_cache_spec.KVCacheSpec,
    v_new: torch.Tensor,
) -> torch.Tensor:
    device = q.device
    page_size = spec.page_size
    num_q_heads = q.shape[0]
    group_size = num_q_heads // spec.num_kv_heads
    kv_shape = (spec.num_kv_heads, spec.head_dim)

    pos = num_tokens.reshape((1,))
    pos_i64 = pos.to(dtype=torch.int64)
    write_chunk_idx = torch.div(pos_i64, page_size, rounding_mode="floor")
    write_offset = pos_i64 % page_size
    write_page_id = page_ids.index_select(0, write_chunk_idx).to(dtype=torch.int64)

    rows_2d = pool.pool.view(spec.dtype).view(-1, spec.head_dim)
    head_idx = torch.arange(spec.num_kv_heads, device=device, dtype=torch.int64)
    flat_page_layer = write_page_id * spec.num_layers + local_layer
    key_rows = (flat_page_layer * spec.num_kv_heads + head_idx) * (fs_kv_cache_spec.KV_PAIR * page_size) + write_offset
    rows_2d.index_copy_(0, key_rows, k_new.reshape(kv_shape))
    rows_2d.index_copy_(0, key_rows + page_size, v_new.reshape(kv_shape))

    flat_pages = pool.pool.view(spec.dtype).view(
        -1,
        spec.num_kv_heads,
        fs_kv_cache_spec.KV_PAIR,
        page_size,
        spec.head_dim,
    )
    state = _ScanMessagePages(
        flat_pages=flat_pages,
        local_layer=local_layer,
        max_pos=pos,
        num_tokens=1,
        page_ids=page_ids,
        q_grouped=q.reshape(spec.num_kv_heads, group_size, spec.head_dim),
        q_pos=pos.view(1, 1, 1, 1),
        scaling=scaling,
        spec=spec,
    )
    return FinalizeAttention(num_q_heads=num_q_heads, output_dtype=q.dtype, state=state)


def AttendDecodeBatch(
    *,
    active_count: torch.Tensor,
    k_new: torch.Tensor,
    local_layer: int,
    num_tokens: torch.Tensor,
    page_ids: torch.Tensor,
    pool: fs_torch_pool.TorchPool,
    q: torch.Tensor,
    scaling: float,
    spec: fs_kv_cache_spec.KVCacheSpec,
    v_new: torch.Tensor,
) -> torch.Tensor:
    device = q.device
    batch_slots, num_q_heads, head_dim = q.shape
    page_size = spec.page_size
    group_size = num_q_heads // spec.num_kv_heads

    limit = active_count.reshape((1,)).to(dtype=torch.int64)
    slot_idx = torch.arange(batch_slots, device=device, dtype=torch.int64)
    slot_active = slot_idx < limit

    # Redirect unused container rows (slot_idx >= active_count) onto active slot 0's target and value so
    # fixed-shape index_copy_ writes idempotently without touching unallocated pages.
    pos_i64 = torch.where(slot_active, num_tokens, num_tokens[:1]).to(dtype=torch.int64)
    write_chunk_idx = torch.div(pos_i64, page_size, rounding_mode="floor")
    write_offset = pos_i64 % page_size
    gathered_page_id = torch.gather(page_ids, 0, write_chunk_idx.unsqueeze(0)).squeeze(0)
    write_page_id = torch.where(slot_active, gathered_page_id, gathered_page_id[:1]).to(dtype=torch.int64)

    rows_2d = pool.pool.view(spec.dtype).view(-1, head_dim)
    head_idx = torch.arange(spec.num_kv_heads, device=device, dtype=torch.int64).unsqueeze(0)
    flat_page_layer = (write_page_id * spec.num_layers + local_layer).unsqueeze(1)
    key_rows = (
        (flat_page_layer * spec.num_kv_heads + head_idx) * (fs_kv_cache_spec.KV_PAIR * page_size)
        + write_offset.unsqueeze(1)
    ).reshape(-1)

    active_kv = slot_active.view(batch_slots, 1, 1)
    k_write = torch.where(active_kv, k_new, k_new[:1]).reshape(-1, head_dim)
    v_write = torch.where(active_kv, v_new, v_new[:1]).reshape(-1, head_dim)
    rows_2d.index_copy_(0, key_rows, k_write)
    rows_2d.index_copy_(0, key_rows + page_size, v_write)

    flat_pages = pool.pool.view(spec.dtype).view(
        -1,
        spec.num_kv_heads,
        fs_kv_cache_spec.KV_PAIR,
        page_size,
        head_dim,
    )
    b0 = torch.zeros((1,), dtype=torch.int64, device=device)
    attn0 = torch.zeros_like(q)

    def MsgCond(b: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        del attn
        return (b < limit).any()

    def MsgBody(b: torch.Tensor, attn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q_b = q.index_select(0, b).reshape(spec.num_kv_heads, group_size, head_dim)
        pos_b = num_tokens.index_select(0, b)
        pages_b = page_ids.index_select(1, b).squeeze(1)
        state = _ScanMessagePages(
            flat_pages=flat_pages,
            local_layer=local_layer,
            max_pos=pos_b,
            num_tokens=1,
            page_ids=pages_b,
            q_grouped=q_b,
            q_pos=pos_b.view(1, 1, 1, 1),
            scaling=scaling,
            spec=spec,
        )
        out_b = FinalizeAttention(num_q_heads=num_q_heads, output_dtype=q.dtype, state=state).reshape(
            1, num_q_heads, head_dim
        )
        return b + 1, attn.index_copy(0, b, out_b)

    _, attn_out = torch.while_loop(MsgCond, MsgBody, (b0, attn0))
    return attn_out


def AttendPrefill(
    *,
    k_new: torch.Tensor,
    local_layer: int,
    num_tokens: torch.Tensor,
    page_ids: torch.Tensor,
    pool: fs_torch_pool.TorchPool,
    q: torch.Tensor,
    scaling: float,
    spec: fs_kv_cache_spec.KVCacheSpec,
    v_new: torch.Tensor,
    valid_tokens: torch.Tensor,
) -> torch.Tensor:
    device = q.device
    page_size = spec.page_size
    num_q_heads = q.shape[0]
    bucket_tokens = q.shape[1]
    group_size = num_q_heads // spec.num_kv_heads
    kv_shape = (spec.num_kv_heads, bucket_tokens, spec.head_dim)

    start_pos = num_tokens.reshape((1,))
    valid_n = valid_tokens.reshape((1,))
    start_pos_i64 = start_pos.to(dtype=torch.int64)
    write_chunk_idx = torch.div(start_pos_i64, page_size, rounding_mode="floor")
    write_offset = start_pos_i64 % page_size
    write_page_id = page_ids.index_select(0, write_chunk_idx).to(dtype=torch.int64)

    tok_idx = torch.arange(bucket_tokens, device=device, dtype=torch.int32)
    valid_mask = (tok_idx < valid_n).view(1, bucket_tokens, 1)
    k_masked = torch.where(valid_mask, k_new.reshape(kv_shape), 0).reshape(-1, spec.head_dim)
    v_masked = torch.where(valid_mask, v_new.reshape(kv_shape), 0).reshape(-1, spec.head_dim)

    rows_2d = pool.pool.view(spec.dtype).view(-1, spec.head_dim)
    head_idx = torch.arange(spec.num_kv_heads, device=device, dtype=torch.int64).unsqueeze(1)
    flat_page_layer = write_page_id * spec.num_layers + local_layer
    head_base = (flat_page_layer * spec.num_kv_heads + head_idx) * (fs_kv_cache_spec.KV_PAIR * page_size)
    row_offsets = (write_offset + tok_idx.to(dtype=torch.int64)).unsqueeze(0)
    key_rows = (head_base + row_offsets).reshape(-1)
    rows_2d.index_copy_(0, key_rows, k_masked)
    rows_2d.index_copy_(0, key_rows + page_size, v_masked)

    flat_pages = pool.pool.view(spec.dtype).view(
        -1,
        spec.num_kv_heads,
        fs_kv_cache_spec.KV_PAIR,
        page_size,
        spec.head_dim,
    )
    q_pos = torch.where(tok_idx < valid_n, start_pos + tok_idx, -1).view(1, 1, bucket_tokens, 1)
    state = _ScanMessagePages(
        flat_pages=flat_pages,
        local_layer=local_layer,
        max_pos=start_pos + valid_n - 1,
        num_tokens=bucket_tokens,
        page_ids=page_ids,
        q_grouped=q.reshape(spec.num_kv_heads, group_size * bucket_tokens, spec.head_dim),
        q_pos=q_pos,
        scaling=scaling,
        spec=spec,
    )
    return FinalizeAttention(num_q_heads=num_q_heads, output_dtype=q.dtype, state=state)


def FinalizeAttention(
    *,
    num_q_heads: int,
    output_dtype: torch.dtype,
    state: AttentionState,
) -> torch.Tensor:
    _, _, num_tokens, head_dim = state.acc.shape
    denom = torch.where(state.l == 0.0, 1.0, state.l)
    out = state.acc / denom
    return out.reshape(num_q_heads, num_tokens, head_dim).to(dtype=output_dtype)


def _ScanMessagePages(
    *,
    flat_pages: torch.Tensor,
    local_layer: int,
    max_pos: torch.Tensor,
    num_tokens: int,
    page_ids: torch.Tensor,
    q_grouped: torch.Tensor,
    q_pos: torch.Tensor,
    scaling: float,
    spec: fs_kv_cache_spec.KVCacheSpec,
) -> AttentionState:
    device = q_grouped.device
    page_size = spec.page_size
    units_per_page = page_size // TAIL_UNIT_SIZE
    num_kv_heads, _, head_dim = q_grouped.shape
    group_size = q_grouped.shape[1] // num_tokens

    max_pos_i64 = max_pos.reshape((1,)).to(dtype=torch.int64)
    full_pages = torch.div(max_pos_i64, page_size, rounding_mode="floor")
    tail_tokens = (max_pos_i64 % page_size) + 1
    tail_units = torch.div(tail_tokens - 1, TAIL_UNIT_SIZE, rounding_mode="floor") + 1

    base_page_pos = torch.arange(page_size, device=device, dtype=torch.int32).view(1, 1, 1, page_size)
    base_unit_pos = torch.arange(TAIL_UNIT_SIZE, device=device, dtype=torch.int32).view(1, 1, 1, TAIL_UNIT_SIZE)

    p0 = torch.zeros((1,), dtype=torch.int64, device=device)
    acc0 = torch.zeros((num_kv_heads, group_size, num_tokens, head_dim), dtype=torch.float32, device=device)
    l0 = torch.zeros((num_kv_heads, group_size, num_tokens, 1), dtype=torch.float32, device=device)
    m0 = torch.full((num_kv_heads, group_size, num_tokens, 1), -torch.inf, dtype=torch.float32, device=device)

    def FullPageCond(p: torch.Tensor, acc: torch.Tensor, l: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        del acc, l, m
        return (p < full_pages).any()

    def FullPageBody(
        p: torch.Tensor,
        acc: torch.Tensor,
        l: torch.Tensor,
        m: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        flat_idx = page_ids.index_select(0, p).to(dtype=torch.int64) * spec.num_layers + local_layer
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

    _, acc_full, l_full, m_full = torch.while_loop(FullPageCond, FullPageBody, (p0, acc0, l0, m0))

    tail_flat_idx = page_ids.index_select(0, full_pages).to(dtype=torch.int64) * spec.num_layers + local_layer
    tail_page_kv = flat_pages.index_select(0, tail_flat_idx).reshape(
        num_kv_heads,
        fs_kv_cache_spec.KV_PAIR,
        units_per_page,
        TAIL_UNIT_SIZE,
        head_dim,
    )
    tail_base_start = full_pages.to(dtype=torch.int32) * page_size
    u0 = torch.zeros((1,), dtype=torch.int64, device=device)

    def TailUnitCond(u: torch.Tensor, acc: torch.Tensor, l: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        del acc, l, m
        return (u < tail_units).any()

    def TailUnitBody(
        u: torch.Tensor,
        acc: torch.Tensor,
        l: torch.Tensor,
        m: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        unit_kv = tail_page_kv.index_select(2, u).squeeze(2)
        new_acc, new_l, new_m = AttendChunk(
            acc=acc,
            base_k_pos=base_unit_pos,
            chunk_start=tail_base_start + u.to(dtype=torch.int32) * TAIL_UNIT_SIZE,
            k_chunk=unit_kv[:, fs_kv_cache_spec.KEY_INDEX],
            l=l,
            m=m,
            num_tokens=num_tokens,
            q_grouped=q_grouped,
            q_pos=q_pos,
            scaling=scaling,
            v_chunk=unit_kv[:, fs_kv_cache_spec.VALUE_INDEX],
        )
        return u + 1, new_acc, new_l, new_m

    _, acc_final, l_final, m_final = torch.while_loop(TailUnitCond, TailUnitBody, (u0, acc_full, l_full, m_full))
    return AttentionState(acc=acc_final, l=l_final, m=m_final)
