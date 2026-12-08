from __future__ import annotations

import torch
import weakref


class ShapedTensor:
    def __init__(self, *, shaper: TorchShaper, tensor: torch.Tensor) -> None:
        self._shaper = shaper
        # Replaced by TorchShaper when any live handle grows; read `.tensor` at use time rather than caching it.
        self._tensor = tensor

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._tensor.shape)

    @property
    def size(self) -> int:
        return self._tensor.shape[0]

    @property
    def tensor(self) -> torch.Tensor:
        return self._tensor

    def EnsureSize(self, *, min_size: int) -> None:
        self._shaper.EnsureSize(min_size=min_size)


class TorchShaper:
    """Maintains a uniform outer dimension across all live ShapedTensor handles.

    Note:
        `size` (`shape[0]`) currently grows monotonically as a high-water mark and never shrinks back
        toward `initial_shape[0]`. This avoids shape churn and has negligible memory cost for small 1D
        metadata (such as `int32` page-ID tables), where attention only scans active pages.

        If `TorchShaper` is later used with large `inner_shape` slices, a single outlier allocation can
        ratchet `size` upward for all subsequent handles. To bound memory in that regime, track each
        handle's `used_size` (`min_size` passed to `Create` / `EnsureSize`) and shrink `size` back toward
        `initial_shape[0]` with 4x hysteresis (`max_used <= size // 4`, or reset when `num_active == 0`).
    """

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        fill_value: float | int = 0,
        initial_shape: tuple[int, ...],
    ) -> None:
        if not initial_shape or any(dim < 1 for dim in initial_shape):
            raise ValueError(f"initial_shape must be non-empty with all dimensions >= 1, got {initial_shape}")

        self._device = torch.empty((0,), device=device).device
        self._dtype = dtype
        self._fill_value = fill_value
        self._handles: weakref.WeakSet[ShapedTensor] = weakref.WeakSet()
        self._inner_shape = initial_shape[1:]
        self._size = initial_shape[0]

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def fill_value(self) -> float | int:
        return self._fill_value

    @property
    def num_active(self) -> int:
        return len(self._handles)

    @property
    def shape(self) -> tuple[int, ...]:
        return (self._size, *self._inner_shape)

    @property
    def size(self) -> int:
        return self._size

    def Create(self, *, min_size: int = 0) -> ShapedTensor:
        self.EnsureSize(min_size=min_size)
        tensor = torch.full(self.shape, self._fill_value, dtype=self._dtype, device=self._device)
        handle = ShapedTensor(shaper=self, tensor=tensor)
        self._handles.add(handle)
        return handle

    def EnsureSize(self, *, min_size: int) -> None:
        if min_size <= self._size:
            return

        new_size = self._size
        while new_size < min_size:
            new_size *= 2

        new_shape = (new_size, *self._inner_shape)
        live_handles = list(self._handles)
        resized: list[tuple[ShapedTensor, torch.Tensor]] = []
        for handle in live_handles:
            new_tensor = torch.full(new_shape, self._fill_value, dtype=self._dtype, device=self._device)
            new_tensor[: self._size] = handle.tensor
            resized.append((handle, new_tensor))

        for handle, new_tensor in resized:
            handle._tensor = new_tensor
        self._size = new_size
