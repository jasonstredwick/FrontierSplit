import dataclasses
import torch


DEFAULT_PAGE_SIZE = 4096
KEY_INDEX = 0
KV_PAIR = 2
MIN_PAGE_SIZE = 128
VALUE_INDEX = 1


@dataclasses.dataclass(frozen=True, kw_only=True)
class KVCacheSpec:
    dtype: torch.dtype
    head_dim: int
    num_kv_heads: int
    num_layers: int
    page_size: int = DEFAULT_PAGE_SIZE
    start_layer: int = 0

    def __post_init__(self) -> None:
        if self.head_dim < 1:
            raise ValueError(f"head_dim must be >= 1, got {self.head_dim}")
        if self.num_kv_heads < 1:
            raise ValueError(f"num_kv_heads must be >= 1, got {self.num_kv_heads}")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.start_layer < 0:
            raise ValueError(f"start_layer must be >= 0, got {self.start_layer}")
        if self.page_size < MIN_PAGE_SIZE or (self.page_size & (self.page_size - 1)) != 0:
            raise ValueError(f"page_size must be a power of two >= {MIN_PAGE_SIZE}, got {self.page_size}")

    @property
    def bytes_per_chunk(self) -> int:
        return self.num_layers * self.bytes_per_layer_chunk

    @property
    def bytes_per_layer_chunk(self) -> int:
        return self.num_kv_heads * KV_PAIR * self.page_size * self.head_dim * self.dtype.itemsize
