from __future__ import annotations

import dataclasses
import torch

from collections.abc import Mapping

from frontiersplit.models import validation as fs_validation


class _DtypeBuilder:
    def __init__(self, *, dtype: torch.dtype) -> None:
        self._dtype = dtype

    def __getitem__(self, shape: int | tuple[int, ...]) -> TensorSpec:
        dims = (shape,) if isinstance(shape, int) else shape
        return TensorSpec(dtype=self._dtype, shape=dims)

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype


BF16 = _DtypeBuilder(dtype=torch.bfloat16)
BOOL = _DtypeBuilder(dtype=torch.bool)
FP16 = _DtypeBuilder(dtype=torch.float16)
FP32 = _DtypeBuilder(dtype=torch.float32)
INT32 = _DtypeBuilder(dtype=torch.int32)
INT64 = _DtypeBuilder(dtype=torch.int64)
UINT16 = _DtypeBuilder(dtype=torch.uint16)
UINT8 = _DtypeBuilder(dtype=torch.uint8)


_DTYPE_NAMES: Mapping[torch.dtype, str] = {
    torch.bfloat16: "BF16",
    torch.bool: "BOOL",
    torch.float16: "FP16",
    torch.float32: "FP32",
    torch.float64: "FP64",
    torch.int16: "INT16",
    torch.int32: "INT32",
    torch.int64: "INT64",
    torch.int8: "INT8",
    torch.uint16: "UINT16",
    torch.uint8: "UINT8",
}


@dataclasses.dataclass(frozen=True, kw_only=True)
class TensorSpec:
    dtype: torch.dtype
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        fs_validation.ValidateTypes(obj=self)
        if not self.shape:
            raise ValueError("TensorSpec.shape must be non-empty")
        if self.shape[0] != -1 and self.shape[0] < 1:
            raise ValueError(f"TensorSpec.shape[0] must be -1 or >= 1, got {self.shape[0]}")
        if any(dim < 1 for dim in self.shape[1:]):
            raise ValueError(f"TensorSpec.shape[1:] dimensions must be >= 1, got {self.shape}")

    def __repr__(self) -> str:
        dtype_name = _DTYPE_NAMES.get(self.dtype, str(self.dtype))
        dims = ", ".join(str(dim) for dim in self.shape)
        return f"{dtype_name}[{dims}]"

    @property
    def is_dynamic(self) -> bool:
        return self.shape[0] == -1
