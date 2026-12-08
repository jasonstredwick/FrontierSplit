import dataclasses
import enum


KIB = 1024
MIB = 1024 * KIB
GIB = 1024 * MIB


@dataclasses.dataclass(frozen=True, kw_only=True)
class MachineStats:
    name: str
    devices_per_machine: int
    cores_per_device: int
    memory_bytes_per_device: int
    sram_bytes_per_core: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"name must be a non-empty string, got {self.name!r}")
        for attr in (
            "devices_per_machine",
            "cores_per_device",
            "memory_bytes_per_device",
            "sram_bytes_per_core",
        ):
            value = getattr(self, attr)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{attr} must be an integer >= 1, got {value!r}")

    @property
    def memory_bytes_per_machine(self) -> int:
        return self.devices_per_machine * self.memory_bytes_per_device


class TPU(enum.Enum):
    V4_8 = MachineStats(
        name="tpu-v4-8",
        devices_per_machine=4,
        cores_per_device=2,
        memory_bytes_per_device=32 * GIB,
        sram_bytes_per_core=16 * MIB,
    )
    V5E_4 = MachineStats(
        name="tpu-v5e-4",
        devices_per_machine=4,
        cores_per_device=1,
        memory_bytes_per_device=16 * GIB,
        sram_bytes_per_core=128 * MIB,
    )
    V5E_8 = MachineStats(
        name="tpu-v5e-8",
        devices_per_machine=8,
        cores_per_device=1,
        memory_bytes_per_device=16 * GIB,
        sram_bytes_per_core=128 * MIB,
    )
    V5P_8 = MachineStats(
        name="tpu-v5p-8",
        devices_per_machine=4,
        cores_per_device=2,
        memory_bytes_per_device=95 * GIB,
        sram_bytes_per_core=64 * MIB,
    )
    V6E_1 = MachineStats(
        name="tpu-v6e-1",
        devices_per_machine=1,
        cores_per_device=1,
        memory_bytes_per_device=32 * GIB,
        sram_bytes_per_core=64 * MIB,
    )
    V6E_4 = MachineStats(
        name="tpu-v6e-4",
        devices_per_machine=4,
        cores_per_device=1,
        memory_bytes_per_device=32 * GIB,
        sram_bytes_per_core=64 * MIB,
    )
    V6E_8 = MachineStats(
        name="tpu-v6e-8",
        devices_per_machine=8,
        cores_per_device=1,
        memory_bytes_per_device=32 * GIB,
        sram_bytes_per_core=64 * MIB,
    )


type MachineType = MachineStats | TPU


def ResolveMachineStats(*, machine_type: MachineType) -> MachineStats:
    return machine_type.value if isinstance(machine_type, TPU) else machine_type
