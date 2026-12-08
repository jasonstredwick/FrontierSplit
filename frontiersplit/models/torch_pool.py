import torch

from frontiersplit.models import slot_pool as fs_slot_pool


class TorchPool:
    def __init__(
        self,
        *,
        device: torch.device,
        page_bytes: int,
        total_bytes: int,
    ) -> None:
        if page_bytes < 1:
            raise ValueError(f"page_bytes must be >= 1, got {page_bytes}")

        num_pages = total_bytes // page_bytes
        if num_pages < 1:
            raise ValueError(f"total_bytes ({total_bytes}) cannot fit one page ({page_bytes} bytes)")

        self._buffer = torch.zeros((total_bytes,), dtype=torch.uint8, device=device)
        self._device = device
        self._slot_pool = fs_slot_pool.SinglyLinked(num_slots=num_pages)
        self._total_bytes = total_bytes
        self.page_bytes = page_bytes
        self.pool = self._buffer[: num_pages * page_bytes].view(num_pages, page_bytes)

    def __del__(self) -> None:
        if not hasattr(self, "_buffer"):
            return
        del self.pool
        del self._buffer
        # Module globals can be cleared to None before __del__ runs during interpreter shutdown.
        if torch is not None:
            torch.accelerator.empty_cache()

    @property
    def num_free_pages(self) -> int:
        return self._slot_pool.num_remaining_slots

    def Allocate(self, *, num_pages: int = 1) -> list[int]:
        page_ids: list[int] = []
        try:
            for _ in range(num_pages):
                page_ids.append(self._slot_pool.Claim())
        except Exception:
            for page_id in reversed(page_ids):
                self._slot_pool.Release(slot=page_id)
            raise
        return page_ids

    def Free(self, *, page_ids: list[int]) -> None:
        for page_id in page_ids:
            self._slot_pool.Release(slot=page_id)
