from __future__ import annotations

import dataclasses
import pytest
import typing

from collections.abc import Mapping, Sequence

from frontiersplit.models import dsl as fs_dsl
from frontiersplit.models import selector as fs_selector
from frontiersplit.models import spec as fs_spec
from frontiersplit.models import types as fs_types
from frontiersplit.models import validation as fs_validation


@dataclasses.dataclass(frozen=True, kw_only=True)
class InputTerm(fs_selector.Selectable):
    spec: fs_types.NotSelectable[fs_spec.TensorSpec]


@dataclasses.dataclass(frozen=True, kw_only=True)
class LinearTerm(fs_selector.Selectable):
    weight: fs_spec.TensorSpec


@dataclasses.dataclass(frozen=True, kw_only=True)
class MultiSpecStep(fs_selector.Selectable):
    specs: fs_types.NotSelectable[Sequence[fs_spec.TensorSpec]]


@dataclasses.dataclass(frozen=True, kw_only=True)
class NormTerm(fs_selector.Selectable):
    eps: float


@dataclasses.dataclass(frozen=True, kw_only=True)
class OutputTerm(fs_selector.Selectable):
    src: fs_dsl.Ref


@dataclasses.dataclass(frozen=True, kw_only=True)
class PairTerm(fs_selector.Selectable):
    first: LinearTerm
    second: LinearTerm


@dataclasses.dataclass(frozen=True, kw_only=True)
class RepeatTerm(fs_selector.Selectable):
    body: Sequence[fs_selector.Selectable]
    count: int


@dataclasses.dataclass(frozen=True, kw_only=True)
class ResidualTerm(fs_selector.Selectable):
    steps: Sequence[fs_selector.Selectable]


@dataclasses.dataclass(frozen=True, kw_only=True)
class RootModel(fs_selector.Selectable):
    bindings: fs_types.NotSelectable[Mapping[str, str]] = dataclasses.field(default_factory=dict)
    inputs: Mapping[str, InputTerm] = dataclasses.field(default_factory=dict)
    outputs: Mapping[str, OutputTerm] = dataclasses.field(default_factory=dict)
    pipeline: Sequence[fs_selector.Selectable]


def test_selector_extend_and_generate_instance() -> None:
    sel = fs_selector.Selector(path="Model.Repeat[*].Linear[0]")
    assert sel.path == "Model.Repeat[*].Linear[0]"
    assert str(sel) == "Model.Repeat[*].Linear[0]"
    assert repr(sel) == "Selector('Model.Repeat[*].Linear[0]')"
    assert sel == fs_selector.Selector(path="Model.Repeat[*].Linear[0]")
    assert hash(sel) == hash(fs_selector.Selector(path="Model.Repeat[*].Linear[0]"))

    bad_any: typing.Any = sel
    with pytest.raises(dataclasses.FrozenInstanceError):
        bad_any.path = "Model.Other"

    extended = fs_selector.Extend(name="weight", selector=sel)
    assert extended == fs_selector.Selector(path="Model.Repeat[*].Linear[0].weight")

    bad_non_sel: typing.Any = "Model.Linear"
    with pytest.raises(TypeError, match="Expected Selector"):
        fs_selector.Extend(name="weight", selector=bad_non_sel)
    with pytest.raises(ValueError, match="valid ASCII identifier"):
        fs_selector.Extend(name="0bad", selector=sel)
    with pytest.raises(ValueError, match="valid ASCII identifier"):
        fs_selector.Extend(name="a.b", selector=sel)

    nested = fs_selector.Selector(path="Model.Repeat[*].Residual[1].MoE.experts[*].SwiGLU")
    assert fs_selector.GenerateInstance(indices=(3, 5), selector=nested) == fs_selector.Selector(
        path="Model.Repeat[3].Residual[1].MoE.experts[5].SwiGLU"
    )
    static_sel = fs_selector.Selector(path="Model.Embedding")
    assert fs_selector.GenerateInstance(indices=(), selector=static_sel) is static_sel

    with pytest.raises(ValueError, match="expects 2 loop indices, got 1"):
        fs_selector.GenerateInstance(indices=(3,), selector=nested)
    with pytest.raises(ValueError, match="Loop index must be an int >= 0"):
        fs_selector.GenerateInstance(indices=(-1, 0), selector=nested)
    with pytest.raises(ValueError, match="Loop index must be an int >= 0"):
        fs_selector.GenerateInstance(indices=(True, 0), selector=nested)
    bad_indices: typing.Any = "05"
    with pytest.raises(TypeError, match="indices must be a Sequence of int"):
        fs_selector.GenerateInstance(indices=bad_indices, selector=nested)


def test_selectable_unbound_error_and_not_selectable_fields() -> None:
    lin = LinearTerm(weight=fs_spec.BF16[16, 8])
    before_repr = repr(lin)
    before_hash = hash(lin)

    fs_validation.ValidateTypes(obj=lin)

    with pytest.raises(RuntimeError, match="LinearTerm.selector accessed before Traverse"):
        _ = lin.selector

    tok = InputTerm(spec=fs_spec.INT64[1])
    out = OutputTerm(src=fs_dsl.Ref(target="RootModel.LinearTerm"))
    model = RootModel(
        bindings={"k": "v"},
        inputs={"tokens": tok},
        outputs={"tokens": out},
        pipeline=[lin],
    )
    entries = fs_selector.Traverse(model=model)

    assert lin.selector == fs_selector.Selector(path="RootModel.LinearTerm")
    assert entries["RootModel.LinearTerm"] is lin
    assert entries["RootModel.LinearTerm.weight"] == fs_spec.BF16[16, 8]
    assert entries["RootModel.inputs.tokens"] is tok
    assert "RootModel.inputs.tokens.spec" not in entries
    assert "RootModel.bindings" not in entries
    assert "RootModel._selector" not in entries
    assert repr(lin) == before_repr
    assert hash(lin) == before_hash
    assert lin == LinearTerm(weight=fs_spec.BF16[16, 8])

    fs_validation.ValidateTypes(obj=model)

    bad_spec: typing.Any = "not_a_spec"
    with pytest.raises(TypeError, match="InputTerm.spec must be TensorSpec"):
        fs_validation.ValidateTypes(obj=InputTerm(spec=bad_spec))

    bad_lin: typing.Any = lin
    with pytest.raises((AttributeError, dataclasses.FrozenInstanceError)):
        bad_lin.selector = fs_selector.Selector(path="Other")


def test_traverse_assigns_mapping_loop_and_sequence_selectors() -> None:
    tok_in = InputTerm(spec=fs_spec.INT64[1])
    pos_in = InputTerm(spec=fs_spec.INT32[1])
    q_proj = LinearTerm(weight=fs_spec.BF16[16, 8])
    k_proj = LinearTerm(weight=fs_spec.BF16[16, 8])
    down_a = LinearTerm(weight=fs_spec.BF16[8, 16])
    down_b = LinearTerm(weight=fs_spec.BF16[16, 8])
    norm_a = NormTerm(eps=1e-5)
    norm_b = NormTerm(eps=1e-5)
    multi = MultiSpecStep(specs=(fs_spec.BF16[1, 16], fs_spec.INT64[1]))
    final_out = OutputTerm(src=fs_dsl.Ref(target="RootModel.MultiSpecStep"))
    sub_lin = LinearTerm(weight=fs_spec.BF16[8, 8])
    sub_out = OutputTerm(src=fs_dsl.Ref(target="RootModel.RootModel.LinearTerm"))
    sub_model = RootModel(
        inputs={"sub_in": InputTerm(spec=fs_spec.BF16[1, 8])},
        outputs={"sub_out": sub_out},
        pipeline=[sub_lin],
    )
    model = RootModel(
        bindings={"unused": "skipped_by_not_selectable"},
        inputs={"positions": pos_in, "tokens": tok_in},
        outputs={"final": final_out},
        pipeline=[
            RepeatTerm(
                count=2,
                body=[
                    ResidualTerm(steps=[norm_a, PairTerm(first=q_proj, second=k_proj)]),
                    ResidualTerm(steps=[norm_b, down_a, down_b]),
                ],
            ),
            sub_model,
            multi,
        ],
    )

    entries = fs_selector.Traverse(model=model)

    assert model.selector.path == "RootModel"
    assert tok_in.selector.path == "RootModel.inputs.tokens"
    assert pos_in.selector.path == "RootModel.inputs.positions"
    assert final_out.selector.path == "RootModel.outputs.final"
    assert entries["RootModel.inputs.tokens"] is tok_in
    assert "RootModel.inputs.tokens.spec" not in entries
    assert entries["RootModel.outputs.final"] is final_out
    assert entries["RootModel.outputs.final.src"] == fs_dsl.Ref(target="RootModel.MultiSpecStep")
    assert "RootModel.bindings" not in entries
    assert "RootModel.MultiSpecStep.specs" not in entries

    assert q_proj.selector.path == "RootModel.RepeatTerm[*].ResidualTerm[0].PairTerm.first"
    assert k_proj.selector.path == "RootModel.RepeatTerm[*].ResidualTerm[0].PairTerm.second"
    assert norm_a.selector.path == "RootModel.RepeatTerm[*].ResidualTerm[0].NormTerm"
    assert norm_b.selector.path == "RootModel.RepeatTerm[*].ResidualTerm[1].NormTerm"
    assert down_a.selector.path == "RootModel.RepeatTerm[*].ResidualTerm[1].LinearTerm[0]"
    assert down_b.selector.path == "RootModel.RepeatTerm[*].ResidualTerm[1].LinearTerm[1]"

    assert sub_model.selector.path == "RootModel.RootModel"
    assert sub_lin.selector.path == "RootModel.RootModel.LinearTerm"
    assert sub_out.selector.path == "RootModel.RootModel.outputs.sub_out"
    assert multi.selector.path == "RootModel.MultiSpecStep"


def test_duplicate_selectable_within_or_across_trees_is_rejected() -> None:
    shared = LinearTerm(weight=fs_spec.BF16[16, 8])
    in_tree_dup = RootModel(
        inputs={"tokens": InputTerm(spec=fs_spec.INT64[1])},
        outputs={"out": OutputTerm(src=fs_dsl.Ref(target="RootModel.PairTerm"))},
        pipeline=[PairTerm(first=shared, second=shared)],
    )

    with pytest.raises(
        ValueError,
        match=r"Selectable LinearTerm is already bound to 'RootModel\.PairTerm\.first'",
    ):
        fs_selector.Traverse(model=in_tree_dup)

    bound = LinearTerm(weight=fs_spec.BF16[16, 8])
    fs_selector.Traverse(
        model=RootModel(
            inputs={"tokens": InputTerm(spec=fs_spec.INT64[1])},
            outputs={"out": OutputTerm(src=fs_dsl.Ref(target="RootModel.LinearTerm"))},
            pipeline=[bound],
        )
    )
    with pytest.raises(
        ValueError,
        match=r"Selectable LinearTerm is already bound to 'RootModel\.LinearTerm'",
    ):
        fs_selector.Traverse(
            model=RootModel(
                inputs={"tokens": InputTerm(spec=fs_spec.INT64[1])},
                outputs={"out": OutputTerm(src=fs_dsl.Ref(target="RootModel.ResidualTerm"))},
                pipeline=[ResidualTerm(steps=[bound])],
            )
        )


def test_duplicate_selector_paths_are_rejected() -> None:
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class CollidingSeqFields(fs_selector.Selectable):
        pipeline: Sequence[fs_selector.Selectable]
        steps: Sequence[fs_selector.Selectable]

    with pytest.raises(ValueError, match="Duplicate selector path 'CollidingSeqFields.LinearTerm'"):
        fs_selector.Traverse(
            model=CollidingSeqFields(
                pipeline=[LinearTerm(weight=fs_spec.BF16[16, 8])],
                steps=[LinearTerm(weight=fs_spec.BF16[16, 8])],
            )
        )
