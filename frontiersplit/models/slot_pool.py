class SinglyLinked:
    _IN_USE = -1

    def __init__(self, *, num_slots: int) -> None:
        if num_slots < 1:
            raise ValueError(f"num_slots must be >= 1, got {num_slots}")
        self._buffer: list[int] = list(range(1, num_slots + 1))
        self._head: int = 0
        self._num_slots: int = num_slots
        self._remaining_slots: int = num_slots

    @property
    def num_remaining_slots(self) -> int:
        return self._remaining_slots

    def Claim(self) -> int:
        if self._head >= self._num_slots:
            raise MemoryError("Out of memory")
        slot: int = self._head
        self._head = self._buffer[slot]
        self._buffer[slot] = self._IN_USE
        self._remaining_slots -= 1
        return slot

    def Release(self, *, slot: int) -> None:
        if slot < 0 or slot >= self._num_slots:
            raise ValueError(f"slot out of range: {slot}")
        if self._buffer[slot] != self._IN_USE:
            raise RuntimeError(f"Attempting release an already released slot: {slot}")
        self._buffer[slot] = self._head
        self._head = slot
        self._remaining_slots += 1

    def Reset(self) -> None:
        for i in range(len(self._buffer)):
            self._buffer[i] = i + 1
        self._head = 0
        self._remaining_slots = self._num_slots
