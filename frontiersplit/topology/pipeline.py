"""Stage topology declarations and dataflow slicing over lowered torch.fx model graphs."""

from __future__ import annotations

import dataclasses
import torch.fx

from collections.abc import Sequence

from frontiersplit.models import dsl as fs_dsl
from frontiersplit.models import spec as fs_spec
from frontiersplit.topology import machines as fs_machines


@dataclasses.dataclass(frozen=True, kw_only=True)
class LoweredStage:
    graph: torch.fx.Graph
    input_specs: tuple[fs_spec.TensorSpec, ...]
    machine: fs_machines.MachineStats
    output_specs: tuple[fs_spec.TensorSpec, ...]
    stage: int


@dataclasses.dataclass(frozen=True, kw_only=True)
class Stage:
    type: fs_machines.MachineType
    before: str | None = None

    def __post_init__(self) -> None:
        if self.before is not None:
            _ValidateSelector(selector=self.before)


@dataclasses.dataclass(frozen=True, kw_only=True)
class Topology:
    model: fs_dsl.Model
    pipeline: Sequence[Stage]

    def __post_init__(self) -> None:
        if not self.pipeline:
            raise ValueError("Topology.pipeline must be non-empty")
        for idx, entry in enumerate(self.pipeline[:-1]):
            if entry.before is None:
                raise ValueError(f"Non-final Stage {idx} must specify 'before'")
        if self.pipeline[-1].before is not None:
            raise ValueError(
                f"Final Stage must omit 'before' so execution finishes to the end of the model, "
                f"got before={self.pipeline[-1].before!r}"
            )


def ExtractStage(*, stage: int, topology: Topology) -> LoweredStage:
    num_stages = len(topology.pipeline)
    if isinstance(stage, bool) or not isinstance(stage, int) or stage < 0 or stage >= num_stages:
        raise ValueError(f"stage must be an integer in [0, {num_stages - 1}], got {stage!r}")
    return ExtractStages(topology=topology)[stage]


def ExtractStages(*, topology: Topology) -> tuple[LoweredStage, ...]:
    raise NotImplementedError("Stage graph extraction is pending topology rework")


def _ValidateSelector(*, selector: str) -> None:
    if not isinstance(selector, str) or not selector or any(ch.isspace() for ch in selector):
        raise ValueError(f"Stage selector must be a non-empty string without whitespace, got {selector!r}")
    if not selector.startswith("Model."):
        raise ValueError(f"Stage selector must start with 'Model.', got {selector!r}")
    if "[*]" in selector:
        raise ValueError(f"Stage selector must address a concrete index rather than '[*]', got {selector!r}")
