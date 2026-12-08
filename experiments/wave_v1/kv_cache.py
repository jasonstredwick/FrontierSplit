import torch

from experiments.wave_v1 import kv_cache_spec as fs_kv_cache_spec
from frontiersplit.models import torch_pool as fs_torch_pool
from frontiersplit.models import torch_shaper as fs_torch_shaper


DEFAULT_INITIAL_PAGES = 64
UNUSED_PAGE_ID = -1


class KVCacheMetadata:
    def __init__(
        self,
        *,
        num_tokens: torch.Tensor,
        page_ids: fs_torch_shaper.ShapedTensor,
    ) -> None:
        self._num_tokens = num_tokens
        self._page_ids = page_ids

    @property
    def num_tokens(self) -> torch.Tensor:
        return self._num_tokens

    @property
    def page_ids(self) -> torch.Tensor:
        return self._page_ids.tensor


class KVCache:
    def __init__(
        self,
        *,
        pool: fs_torch_pool.TorchPool,
        shaper: fs_torch_shaper.TorchShaper,
        spec: fs_kv_cache_spec.KVCacheSpec,
        total_tokens: int,
    ) -> None:
        if total_tokens < 0:
            raise ValueError(f"total_tokens must be >= 0, got {total_tokens}")

        # Add one extra slot to guarantee at least one spot is open for the first decoded entry.
        num_chunks = (total_tokens // spec.page_size) + 1

        page_ids = pool.Allocate(num_pages=num_chunks)
        try:
            # Preceding chunks are overwritten across their full width; zeroing the final chunk keeps
            # unwritten slots clean across attention and external chunk save/load round-trips.
            pool.pool[page_ids[-1]].zero_()

            shaped_page_ids = shaper.Create(min_size=num_chunks)
            shaped_page_ids.tensor[:num_chunks] = torch.tensor(page_ids, dtype=torch.int32, device=shaper.device)

            metadata = KVCacheMetadata(
                num_tokens=torch.tensor([total_tokens], dtype=torch.int32, device=shaper.device),
                page_ids=shaped_page_ids,
            )
        except Exception:
            pool.Free(page_ids=page_ids)
            raise

        self._metadata = metadata
        self._page_ids = page_ids
        self._pool = pool
        self._shaped_page_ids = shaped_page_ids
        self._spec = spec
        self._total_tokens = total_tokens

    def __del__(self) -> None:
        if not hasattr(self, "_page_ids"):
            return
        page_ids = self._page_ids
        del self._page_ids
        self._pool.Free(page_ids=page_ids)

    @property
    def metadata(self) -> KVCacheMetadata:
        return self._metadata

    @property
    def num_pages(self) -> int:
        return len(self._page_ids)

    @property
    def page_ids(self) -> tuple[int, ...]:
        return tuple(self._page_ids)

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    def Advance(self) -> None:
        next_total_tokens = self._total_tokens + 1
        if next_total_tokens % self._spec.page_size == 0:
            new_page_id = self._pool.Allocate(num_pages=1)[0]
            try:
                self._pool.pool[new_page_id].zero_()
                self._shaped_page_ids.EnsureSize(min_size=self.num_pages + 1)
                self._shaped_page_ids.tensor[self.num_pages] = new_page_id
            except Exception:
                self._pool.Free(page_ids=[new_page_id])
                raise
            self._page_ids.append(new_page_id)
        self._total_tokens = next_total_tokens
        self._metadata.num_tokens.fill_(next_total_tokens)

    def ReadLayerChunk(
        self,
        *,
        buffer_in: bytearray | memoryview,
        chunk_idx: int,
        layer_idx: int,
    ) -> None:
        layer_bytes = self._spec.bytes_per_layer_chunk
        layer_raw = self._pool.pool[self._page_ids[chunk_idx]].view(self._spec.num_layers, layer_bytes)[
            layer_idx - self._spec.start_layer
        ]
        torch.frombuffer(buffer_in, dtype=torch.uint8).view(layer_bytes).copy_(layer_raw)

    def WriteLayerChunk(
        self,
        *,
        buffer_out: bytearray | memoryview,
        chunk_idx: int,
        layer_idx: int,
    ) -> None:
        layer_bytes = self._spec.bytes_per_layer_chunk
        layer_raw = self._pool.pool[self._page_ids[chunk_idx]].view(self._spec.num_layers, layer_bytes)[
            layer_idx - self._spec.start_layer
        ]
        layer_raw.copy_(torch.frombuffer(buffer_out, dtype=torch.uint8).view(layer_bytes))
