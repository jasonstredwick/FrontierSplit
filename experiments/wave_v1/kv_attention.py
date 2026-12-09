import torch

from frontiersplit.models import kv_attention as fs_kv_attention
from frontiersplit.models import kv_cache_spec as fs_kv_cache_spec
from frontiersplit.models import torch_pool as fs_torch_pool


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

    b0 = torch.zeros((1,), dtype=torch.int64, device=device)
    attn0 = torch.zeros_like(q)

    def MsgCond(b: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        del attn
        return (b < limit).any()

    def MsgBody(b: torch.Tensor, attn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q_b = q.index_select(0, b).reshape(spec.num_kv_heads, group_size, head_dim)
        pos_b = num_tokens.index_select(0, b)
        pages_b = page_ids.index_select(1, b).squeeze(1)
        state = fs_kv_attention.ScanPages(
            kv_pool=pool.pool,
            local_layer=local_layer,
            max_pos=pos_b,
            num_kv_heads=spec.num_kv_heads,
            num_layers=spec.num_layers,
            num_tokens=1,
            page_ids=pages_b,
            page_size=page_size,
            q_grouped=q_b,
            q_pos=pos_b.view(1, 1, 1, 1),
            scaling=scaling,
        )
        out_b = fs_kv_attention.FinalizeAttention(num_q_heads=num_q_heads, output_dtype=q.dtype, state=state).reshape(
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

    q_pos = torch.where(tok_idx < valid_n, start_pos + tok_idx, -1).view(1, 1, bucket_tokens, 1)
    state = fs_kv_attention.ScanPages(
        kv_pool=pool.pool,
        local_layer=local_layer,
        max_pos=start_pos + valid_n - 1,
        num_kv_heads=spec.num_kv_heads,
        num_layers=spec.num_layers,
        num_tokens=bucket_tokens,
        page_ids=page_ids,
        page_size=page_size,
        q_grouped=q.reshape(spec.num_kv_heads, group_size * bucket_tokens, spec.head_dim),
        q_pos=q_pos,
        scaling=scaling,
    )
    return fs_kv_attention.FinalizeAttention(num_q_heads=num_q_heads, output_dtype=q.dtype, state=state)
