from __future__ import annotations

import pytest
import torch
import torch.fx
import transformers
import transformers.generation.logits_process
import typing

from experiments.baseline import mistral as fs_base_mistral
from experiments.baseline import mixtral as fs_base_mixtral
from experiments.wave_v1 import mistral as fs_mistral
from experiments.wave_v1 import mixtral as fs_mixtral
from frontiersplit.models import bindings as fs_bindings
from frontiersplit.models import dsl as fs_dsl
from frontiersplit.models import kv_attention as fs_kv_attention
from frontiersplit.models import kv_cache as fs_kv_cache
from frontiersplit.models import kv_cache_spec as fs_kv_cache_spec
from frontiersplit.models import selector as fs_selector
from frontiersplit.models import spec as fs_spec
from frontiersplit.models import torch_pool as fs_torch_pool
from frontiersplit.models import torch_shaper as fs_torch_shaper
from frontiersplit.models.dsl import rng as fs_rng


def test_mistral_and_mixtral_models_construct_and_lower_with_selectors() -> None:
    mistral = fs_mistral.DefineModel()
    mixtral = fs_mixtral.DefineModel()

    assert mistral.selector.path == "Model"
    assert mistral.inputs["tokens"].selector.path == "Model.inputs.tokens"
    assert mistral.inputs["temperature"].selector.path == "Model.inputs.temperature"
    assert mistral.pipeline[0].src == fs_dsl.Ref(target="Model.inputs.tokens")
    sampler_mistral = mistral.pipeline[-1]
    assert isinstance(sampler_mistral, fs_dsl.Sampler)
    assert sampler_mistral.temperature == fs_dsl.Ref(target="Model.inputs.temperature")
    assert mistral.outputs["tokens"].selector.path == "Model.outputs.tokens"
    assert mistral.outputs["tokens"].spec == fs_spec.INT64[1]
    assert mistral.outputs["tokens"].src == fs_dsl.Ref(target="Model.Sampler")
    assert len(mistral.bindings) == 12

    assert mixtral.selector.path == "Model"
    assert mixtral.inputs["tokens"].selector.path == "Model.inputs.tokens"
    assert mixtral.inputs["top_k"].selector.path == "Model.inputs.top_k"
    assert mixtral.pipeline[0].src == fs_dsl.Ref(target="Model.inputs.tokens")
    sampler_mixtral = mixtral.pipeline[-1]
    assert isinstance(sampler_mixtral, fs_dsl.Sampler)
    assert sampler_mixtral.top_k == fs_dsl.Ref(target="Model.inputs.top_k")
    assert mixtral.outputs["tokens"].selector.path == "Model.outputs.tokens"
    assert mixtral.outputs["tokens"].spec == fs_spec.INT64[1]
    assert mixtral.outputs["tokens"].src == fs_dsl.Ref(target="Model.Sampler")
    assert len(mixtral.bindings) == 13

    g_mistral = torch.fx.Graph()
    assert mistral.Lower(graph=g_mistral) is None
    g_mistral.lint()

    g_mixtral = torch.fx.Graph()
    assert mixtral.Lower(graph=g_mixtral) is None
    g_mixtral.lint()

    for graph in (g_mistral, g_mixtral):
        for node in graph.nodes:
            assert node.meta == {}
            if node.type is not None:
                assert isinstance(node.type, tuple) and len(node.type) >= 1
                assert all(isinstance(s, fs_selector.Selector) for s in node.type)

        out_nodes = [n for n in graph.nodes if n.op == "output"]
        assert len(out_nodes) == 1
        assert out_nodes[0].args == (None,)
        assert out_nodes[0].type is None

        repeat_sel = fs_selector.Selector(path="Model.Repeat")
        repeat_matches = [n for n in graph.nodes if n.type is not None and repeat_sel in n.type]
        assert len(repeat_matches) == 1
        assert repeat_matches[0].type == (
            fs_selector.Selector(path="Model.Repeat[31].Residual[1]"),
            fs_selector.Selector(path="Model.Repeat[31]"),
            fs_selector.Selector(path="Model.Repeat"),
        )

        attn_sel = fs_selector.Selector(path="Model.Repeat[8].Residual[0].Attention")
        attn_matches = [n for n in graph.nodes if n.type is not None and attn_sel in n.type]
        assert len(attn_matches) == 1
        assert attn_matches[0].type == (
            fs_selector.Selector(path="Model.Repeat[8].Residual[0].Attention.o_proj"),
            fs_selector.Selector(path="Model.Repeat[8].Residual[0].Attention"),
        )

        out_tok_sel = fs_selector.Selector(path="Model.outputs.tokens")
        out_tok_matches = [n for n in graph.nodes if n.type is not None and out_tok_sel in n.type]
        assert len(out_tok_matches) == 1

    exp3_sel = fs_selector.Selector(path="Model.Repeat[0].Residual[1].MoE.experts[3]")
    exp3_matches = [n for n in g_mixtral.nodes if n.type is not None and exp3_sel in n.type]
    assert len(exp3_matches) == 1
    assert exp3_matches[0].type == (
        fs_selector.Selector(path="Model.Repeat[0].Residual[1].MoE.experts[3].SwiGLU.down_proj"),
        fs_selector.Selector(path="Model.Repeat[0].Residual[1].MoE.experts[3].SwiGLU"),
        fs_selector.Selector(path="Model.Repeat[0].Residual[1].MoE.experts[3]"),
    )
    naked_experts_sel = fs_selector.Selector(path="Model.Repeat[0].Residual[1].MoE.experts")
    assert [n for n in g_mixtral.nodes if n.type is not None and naked_experts_sel in n.type] == []


def test_binding_and_ref_constructors_and_validation() -> None:
    assert fs_bindings.HF(key="lm_head.weight").key == "lm_head.weight"
    assert fs_bindings.HF(key="lm_head.weight").arity == 0
    assert fs_bindings.HF(key="model.layers.{0}.experts.{1}.w1.weight").arity == 2
    assert fs_bindings.HF(key="encoder.block.{0}.layer.1.experts.expert_{1}.wi.weight").arity == 2
    assert fs_bindings.Fill(value=0.0).value == 0.0
    assert fs_bindings.Normal(mean=0, std=0.02) == fs_bindings.Normal(mean=0.0, std=0.02)
    assert fs_bindings.Uniform(low=-0.02, high=0.02).low == -0.02

    assert fs_dsl.Ref(target="Model.Embedding.weight").target == "Model.Embedding.weight"
    assert not hasattr(fs_bindings, "Ref")

    with pytest.raises(TypeError, match="Binding cannot be instantiated directly"):
        fs_bindings.Binding()

    bad_target: typing.Any = 123
    with pytest.raises(TypeError, match="Ref.target must be str"):
        fs_dsl.Ref(target=bad_target)
    for bad_ref_str in ("", "Model.Repeat[*].RMSNorm", "Model. Sampler"):
        with pytest.raises(ValueError):
            fs_dsl.Ref(target=bad_ref_str)

    with pytest.raises(ValueError, match="Fill.value must be finite"):
        fs_bindings.Fill(value=float("nan"))
    with pytest.raises(ValueError, match="Normal.std must be finite and > 0"):
        fs_bindings.Normal(mean=0.0, std=0.0)
    with pytest.raises(ValueError, match="Uniform.low must be finite"):
        fs_bindings.Uniform(low=float("-inf"), high=1.0)
    with pytest.raises(ValueError, match="Uniform.low .* must be < Uniform.high"):
        fs_bindings.Uniform(low=1.0, high=1.0)

    for invalid_template in (
        "",
        "model. weight",
        ".",
        ".weight",
        "model..weight",
        "model.weight.",
        "model.layers[0].weight",
        "model.layers.[*].weight",
        "model.layers.01.weight",
        "model.layers.0{0}.weight",
        "model.layers.1{0}.weight",
        "model.{0}{1}.weight",
        "{{0}}.weight",
        "layers.{",
        "layers.{}.w",
        "layers.{foo}.w",
        "layers.{0!r}.w",
        "layers.{0:02d}.w",
        "layers.{00}.w",
        "layers.{1}.w",
    ):
        with pytest.raises(ValueError):
            fs_bindings.HF(key=invalid_template)


def test_term_validation_bindings_and_single_pass_ref_resolution() -> None:
    with pytest.raises(TypeError, match="Term cannot be instantiated directly"):
        fs_dsl.Term()
    with pytest.raises(TypeError, match="PipelineTerm cannot be instantiated directly"):
        fs_dsl.PipelineTerm()
    with pytest.raises(TypeError, match="Input cannot be instantiated directly"):
        fs_dsl.Input()

    with pytest.raises(ValueError, match="InputParam.default must be finite"):
        fs_dsl.InputParam(spec=fs_spec.FP32[1], default=float("nan"))
    with pytest.raises(ValueError, match="Output.spec must be a static TensorSpec"):
        fs_dsl.Output(spec=fs_spec.INT64[-1], src=fs_dsl.Ref(target="Model.Sampler"))

    bad_pipeline_item: typing.Any = fs_dsl.Output(spec=fs_spec.INT64[1], src=fs_dsl.Ref(target="Model.inputs.tokens"))
    with pytest.raises(TypeError, match="Model.pipeline must be PipelineTerm, got Output"):
        fs_dsl.Model(
            inputs={"tokens": fs_dsl.InputCausal(spec=fs_spec.INT64[1])},
            pipeline=[bad_pipeline_item],
            outputs={"emb": fs_dsl.Output(spec=fs_spec.INT64[1], src=fs_dsl.Ref(target="Model.inputs.tokens"))},
            bindings={},
        )

    bad_ref_binding: typing.Any = fs_dsl.Ref(target="Model.Embedding.weight")
    with pytest.raises(TypeError, match="Model.bindings must be Binding, got Ref"):
        fs_dsl.Model(
            inputs={"tokens": fs_dsl.InputCausal(spec=fs_spec.INT64[1])},
            pipeline=[fs_dsl.Embedding(src=fs_dsl.Ref(target="Model.inputs.tokens"), weight=fs_spec.BF16[16, 8])],
            outputs={"emb": fs_dsl.Output(spec=fs_spec.BF16[1, 8], src=fs_dsl.Ref(target="Model.Embedding"))},
            bindings={"Model.Embedding.weight": bad_ref_binding},
        )

    with pytest.raises(ValueError, match=r"Model\.bindings is missing paths: \['Model\.Embedding\.weight'\]"):
        fs_dsl.Model(
            inputs={"tokens": fs_dsl.InputCausal(spec=fs_spec.INT64[1])},
            pipeline=[fs_dsl.Embedding(src=fs_dsl.Ref(target="Model.inputs.tokens"), weight=fs_spec.BF16[16, 8])],
            outputs={"emb": fs_dsl.Output(spec=fs_spec.BF16[1, 8], src=fs_dsl.Ref(target="Model.Embedding"))},
            bindings={},
        )

    with pytest.raises(ValueError, match=r"Model\.bindings contains unknown or invalid paths"):
        fs_dsl.Model(
            inputs={"tokens": fs_dsl.InputCausal(spec=fs_spec.INT64[1])},
            pipeline=[fs_dsl.Embedding(src=fs_dsl.Ref(target="Model.inputs.tokens"), weight=fs_spec.BF16[16, 8])],
            outputs={"emb": fs_dsl.Output(spec=fs_spec.BF16[1, 8], src=fs_dsl.Ref(target="Model.Embedding"))},
            bindings={
                "Model.Embedding.weight": fs_bindings.Fill(value=0.0),
                "Model.inputs.tokens.spec": fs_bindings.Fill(value=0.0),
            },
        )

    with pytest.raises(ValueError, match="has arity 1, expected 0"):
        fs_dsl.Model(
            inputs={"tokens": fs_dsl.InputCausal(spec=fs_spec.INT64[1])},
            pipeline=[fs_dsl.Embedding(src=fs_dsl.Ref(target="Model.inputs.tokens"), weight=fs_spec.BF16[16, 8])],
            outputs={"emb": fs_dsl.Output(spec=fs_spec.BF16[1, 8], src=fs_dsl.Ref(target="Model.Embedding"))},
            bindings={"Model.Embedding.weight": fs_bindings.HF(key="model.layers.{0}.weight")},
        )

    # Forward Ref is rejected during single-pass Lower().
    forward_ref_model = fs_dsl.Model(
        inputs={"tokens": fs_dsl.InputCausal(spec=fs_spec.INT64[1])},
        pipeline=[
            fs_dsl.Embedding(src=fs_dsl.Ref(target="Model.Linear"), weight=fs_spec.BF16[16, 8]),
            fs_dsl.Linear(weight=fs_spec.BF16[16, 8]),
        ],
        outputs={"out": fs_dsl.Output(spec=fs_spec.BF16[1, 16], src=fs_dsl.Ref(target="Model.Linear"))},
        bindings={
            "Model.Embedding.weight": fs_bindings.Fill(value=0.0),
            "Model.Linear.weight": fs_bindings.Fill(value=0.0),
        },
    )
    with pytest.raises(ValueError, match="could not resolve reference 'Model.Linear'"):
        forward_ref_model.Lower(graph=torch.fx.Graph())

    # Un-indexed Parallel cannot be referenced directly; indexed Parallel[1] resolves cleanly.
    unindexed_parallel = fs_dsl.Model(
        inputs={"tokens": fs_dsl.InputCausal(spec=fs_spec.INT64[1])},
        pipeline=[
            fs_dsl.Embedding(src=fs_dsl.Ref(target="Model.inputs.tokens"), weight=fs_spec.BF16[16, 8]),
            fs_dsl.Parallel(count=2, body=[fs_dsl.RMSNorm(eps=1e-5, weight=fs_spec.BF16[8])]),
            fs_dsl.RMSNorm(src=fs_dsl.Ref(target="Model.Parallel"), eps=1e-5, weight=fs_spec.BF16[8]),
        ],
        outputs={"out": fs_dsl.Output(spec=fs_spec.BF16[1, 8], src=fs_dsl.Ref(target="Model.RMSNorm"))},
        bindings={
            "Model.Embedding.weight": fs_bindings.Fill(value=0.0),
            "Model.Parallel[*].RMSNorm.weight": fs_bindings.Fill(value=1.0),
            "Model.RMSNorm.weight": fs_bindings.Fill(value=1.0),
        },
    )
    with pytest.raises(ValueError, match="could not resolve reference 'Model.Parallel'"):
        unindexed_parallel.Lower(graph=torch.fx.Graph())

    indexed_refs_model = fs_dsl.Model(
        inputs={"tokens": fs_dsl.InputCausal(spec=fs_spec.INT64[1])},
        pipeline=[
            fs_dsl.Embedding(src=fs_dsl.Ref(target="Model.inputs.tokens"), weight=fs_spec.BF16[16, 8]),
            fs_dsl.Repeat(count=2, body=[fs_dsl.RMSNorm(eps=1e-5, weight=fs_spec.BF16[8])]),
            fs_dsl.Parallel(
                src=fs_dsl.Ref(target="Model.Repeat[0]"),
                count=2,
                body=[fs_dsl.RMSNorm(eps=1e-5, weight=fs_spec.BF16[8])],
            ),
            fs_dsl.RMSNorm(src=fs_dsl.Ref(target="Model.Parallel[1]"), eps=1e-5, weight=fs_spec.BF16[8]),
        ],
        outputs={
            "branch": fs_dsl.Output(spec=fs_spec.BF16[1, 8], src=fs_dsl.Ref(target="Model.RMSNorm")),
            "emb_w": fs_dsl.Output(spec=fs_spec.BF16[16, 8], src=fs_dsl.Ref(target="Model.Embedding.weight")),
            "mirror": fs_dsl.Output(spec=fs_spec.BF16[1, 8], src=fs_dsl.Ref(target="Model.outputs.branch")),
        },
        bindings={
            "Model.Embedding.weight": fs_bindings.Fill(value=0.0),
            "Model.Repeat[*].RMSNorm.weight": fs_bindings.Fill(value=1.0),
            "Model.Parallel[*].RMSNorm.weight": fs_bindings.Fill(value=1.0),
            "Model.RMSNorm.weight": fs_bindings.Fill(value=1.0),
        },
    )
    g_indexed = torch.fx.Graph()
    indexed_refs_model.Lower(graph=g_indexed)
    g_indexed.lint()


def test_numerical_parity_with_baseline_mistral_and_mixtral_and_hf_warpers() -> None:
    torch.manual_seed(0)
    hidden = 16
    inter = 32
    vocab = 64
    num_q = 4
    num_kv = 2
    head_dim = 4
    num_experts = 4
    top_k_moe = 2

    mistral_cfg = transformers.MistralConfig(
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=1,
        num_attention_heads=num_q,
        num_key_value_heads=num_kv,
        head_dim=head_dim,
        vocab_size=vocab,
        rms_norm_eps=1e-5,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    mixtral_cfg = transformers.MixtralConfig(
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=1,
        num_attention_heads=num_q,
        num_key_value_heads=num_kv,
        head_dim=head_dim,
        vocab_size=vocab,
        num_local_experts=num_experts,
        num_experts_per_tok=top_k_moe,
        rms_norm_eps=1e-5,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )

    base_dense = fs_base_mistral.CausalLM(config=mistral_cfg).to(dtype=torch.bfloat16).eval()
    base_moe_layer = fs_base_mixtral.SparseMoeBlock(config=mixtral_cfg).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for param in (*base_dense.parameters(), *base_moe_layer.parameters()):
            param.normal_(mean=0.0, std=0.05)

    # 1. Multi-step 1-token decode parity on full 1-layer Mistral (Embedding -> Attention -> SwiGLU -> RMSNorm -> Linear).
    dsl_mistral = fs_dsl.Model(
        inputs={"tokens": fs_dsl.InputCausal(spec=fs_spec.INT64[1])},
        pipeline=[
            fs_dsl.Embedding(src=fs_dsl.Ref(target="Model.inputs.tokens"), weight=fs_spec.BF16[vocab, hidden]),
            fs_dsl.Repeat(
                count=1,
                body=[
                    fs_dsl.Residual(
                        steps=[
                            fs_dsl.RMSNorm(eps=1e-5, weight=fs_spec.BF16[hidden]),
                            fs_dsl.Attention(
                                head_dim=head_dim,
                                num_q_heads=num_q,
                                num_kv_heads=num_kv,
                                rope_theta=10000.0,
                                q_proj=fs_dsl.Linear(weight=fs_spec.BF16[num_q * head_dim, hidden]),
                                k_proj=fs_dsl.Linear(weight=fs_spec.BF16[num_kv * head_dim, hidden]),
                                v_proj=fs_dsl.Linear(weight=fs_spec.BF16[num_kv * head_dim, hidden]),
                                o_proj=fs_dsl.Linear(weight=fs_spec.BF16[hidden, num_q * head_dim]),
                            ),
                        ]
                    ),
                    fs_dsl.Residual(
                        steps=[
                            fs_dsl.RMSNorm(eps=1e-5, weight=fs_spec.BF16[hidden]),
                            fs_dsl.SwiGLU(
                                gate_proj=fs_dsl.Linear(weight=fs_spec.BF16[inter, hidden]),
                                up_proj=fs_dsl.Linear(weight=fs_spec.BF16[inter, hidden]),
                                down_proj=fs_dsl.Linear(weight=fs_spec.BF16[hidden, inter]),
                            ),
                        ]
                    ),
                ],
            ),
            fs_dsl.RMSNorm(eps=1e-5, weight=fs_spec.BF16[hidden]),
            fs_dsl.Linear(weight=fs_spec.BF16[vocab, hidden]),
        ],
        outputs={"logits": fs_dsl.Output(spec=fs_spec.BF16[1, vocab], src=fs_dsl.Ref(target="Model.Linear"))},
        bindings={
            "Model.Embedding.weight": fs_bindings.HF(key="model.embed_tokens.weight"),
            "Model.Repeat[*].Residual[0].RMSNorm.weight": fs_bindings.HF(key="model.layers.{0}.input_layernorm.weight"),
            "Model.Repeat[*].Residual[0].Attention.q_proj.weight": fs_bindings.HF(key="model.layers.{0}.self_attn.q_proj.weight"),
            "Model.Repeat[*].Residual[0].Attention.k_proj.weight": fs_bindings.HF(key="model.layers.{0}.self_attn.k_proj.weight"),
            "Model.Repeat[*].Residual[0].Attention.v_proj.weight": fs_bindings.HF(key="model.layers.{0}.self_attn.v_proj.weight"),
            "Model.Repeat[*].Residual[0].Attention.o_proj.weight": fs_bindings.HF(key="model.layers.{0}.self_attn.o_proj.weight"),
            "Model.Repeat[*].Residual[1].RMSNorm.weight": fs_bindings.HF(key="model.layers.{0}.post_attention_layernorm.weight"),
            "Model.Repeat[*].Residual[1].SwiGLU.gate_proj.weight": fs_bindings.HF(key="model.layers.{0}.mlp.gate_proj.weight"),
            "Model.Repeat[*].Residual[1].SwiGLU.up_proj.weight": fs_bindings.HF(key="model.layers.{0}.mlp.up_proj.weight"),
            "Model.Repeat[*].Residual[1].SwiGLU.down_proj.weight": fs_bindings.HF(key="model.layers.{0}.mlp.down_proj.weight"),
            "Model.RMSNorm.weight": fs_bindings.HF(key="model.norm.weight"),
            "Model.Linear.weight": fs_bindings.HF(key="lm_head.weight"),
        },
    )

    g_dense = torch.fx.Graph()
    dsl_mistral.Lower(graph=g_dense)
    root_dense = torch.nn.Module()
    state_dense = base_dense.state_dict()
    for lhs, binding in dsl_mistral.bindings.items():
        assert isinstance(binding, fs_bindings.HF)
        if binding.arity == 0:
            flat_name = lhs.replace(".", "_").replace("[", "_").replace("]", "")
            root_dense.register_buffer(flat_name, state_dense[binding.key].clone())
        else:
            concrete_lhs = lhs.replace("[*]", "[0]")
            flat_name = concrete_lhs.replace(".", "_").replace("[", "_").replace("]", "")
            root_dense.register_buffer(flat_name, state_dense[binding.key.format(0)].clone())

    kv_spec_dense = fs_kv_cache_spec.KVCacheSpec(
        dtype=torch.bfloat16,
        head_dim=head_dim,
        num_kv_heads=num_kv,
        num_layers=1,
    )
    pool_dense = fs_torch_pool.TorchPool(
        device=torch.device("cpu"),
        page_bytes=kv_spec_dense.bytes_per_chunk,
        total_bytes=kv_spec_dense.bytes_per_chunk * 2,
    )
    shaper_dense = fs_torch_shaper.TorchShaper(
        device=torch.device("cpu"),
        dtype=torch.int32,
        fill_value=fs_kv_cache.UNUSED_PAGE_ID,
        initial_shape=(fs_kv_cache.DEFAULT_INITIAL_PAGES,),
    )
    cache_dense = fs_kv_cache.KVCache(pool=pool_dense, shaper=shaper_dense, spec=kv_spec_dense, total_tokens=0)

    root_dense.register_buffer(fs_kv_cache.POOL_ATTR, pool_dense.pool)
    root_dense.register_buffer(fs_kv_cache.NUM_TOKENS_ATTR, cache_dense.metadata.num_tokens)
    root_dense.register_buffer(fs_kv_cache.PAGE_IDS_ATTR, cache_dense.metadata.page_ids)
    root_dense.register_buffer("Model_outputs_logits", torch.zeros((1, vocab), dtype=torch.bfloat16))

    gm_dense = torch.fx.GraphModule(root_dense, g_dense)
    past_kv = transformers.DynamicCache(config=mistral_cfg)
    for step_idx, tok_id in enumerate((3, 11, 27, 5), start=1):
        assert gm_dense(torch.tensor([tok_id], dtype=torch.int64)) is None
        cache_dense.Advance()
        with torch.no_grad():
            ref_out = base_dense(input_ids=torch.tensor([[tok_id]], dtype=torch.int64), past_key_values=past_kv)
        torch.testing.assert_close(root_dense.Model_outputs_logits, ref_out.logits[:, 0, :], atol=1e-2, rtol=1e-2)
        assert cache_dense.total_tokens == step_idx
        assert int(gm_dense.kv_cache_num_tokens.item()) == step_idx

    # 2. Exact 0.0 diff parity on Mixtral MoE FP32 weighted expert reduction against baseline/mixtral.py.
    dsl_moe_model = fs_dsl.Model(
        inputs={"x": fs_dsl.InputCausal(spec=fs_spec.BF16[1, hidden])},
        pipeline=[
            fs_dsl.MoE(
                src=fs_dsl.Ref(target="Model.inputs.x"),
                top_k=top_k_moe,
                router=fs_dsl.Linear(weight=fs_spec.BF16[num_experts, hidden]),
                experts=fs_dsl.Parallel(
                    count=num_experts,
                    body=[
                        fs_dsl.SwiGLU(
                            gate_proj=fs_dsl.Linear(weight=fs_spec.BF16[inter, hidden]),
                            up_proj=fs_dsl.Linear(weight=fs_spec.BF16[inter, hidden]),
                            down_proj=fs_dsl.Linear(weight=fs_spec.BF16[hidden, inter]),
                        )
                    ],
                ),
            )
        ],
        outputs={"y": fs_dsl.Output(spec=fs_spec.BF16[1, hidden], src=fs_dsl.Ref(target="Model.MoE"))},
        bindings={
            "Model.MoE.router.weight": fs_bindings.HF(key="gate.weight"),
            "Model.MoE.experts[*].SwiGLU.gate_proj.weight": fs_bindings.HF(key="experts.{0}.w1.weight"),
            "Model.MoE.experts[*].SwiGLU.up_proj.weight": fs_bindings.HF(key="experts.{0}.w3.weight"),
            "Model.MoE.experts[*].SwiGLU.down_proj.weight": fs_bindings.HF(key="experts.{0}.w2.weight"),
        },
    )
    g_moe = torch.fx.Graph()
    dsl_moe_model.Lower(graph=g_moe)
    root_moe = torch.nn.Module()
    root_moe.register_buffer("Model_MoE_router_weight", base_moe_layer.gate.weight.detach().clone())
    for idx in range(num_experts):
        prefix = f"Model_MoE_experts_{idx}_SwiGLU"
        gate_up = base_moe_layer.experts.gate_up_proj[idx].detach()
        root_moe.register_buffer(f"{prefix}_gate_proj_weight", gate_up[:inter].clone())
        root_moe.register_buffer(f"{prefix}_up_proj_weight", gate_up[inter:].clone())
        root_moe.register_buffer(f"{prefix}_down_proj_weight", base_moe_layer.experts.down_proj[idx].detach().clone())
    root_moe.register_buffer("Model_outputs_y", torch.zeros((1, hidden), dtype=torch.bfloat16))
    gm_moe = torch.fx.GraphModule(root_moe, g_moe)

    x_moe = torch.randn((1, hidden), dtype=torch.bfloat16)
    assert gm_moe(x_moe) is None
    with torch.no_grad():
        ref_moe = base_moe_layer(x_moe.unsqueeze(0)).squeeze(0)
    assert torch.equal(root_moe.Model_outputs_y, ref_moe)

    # 3. Sampler warper support parity against HuggingFace Temperature -> TopK -> TopP -> MinP warpers.
    raw_logits = torch.randn((1, vocab), dtype=torch.bfloat16)
    dummy_ids = torch.zeros((1, 1), dtype=torch.int64)
    lp = transformers.generation.logits_process
    hf_scores = lp.TemperatureLogitsWarper(0.7)(dummy_ids, raw_logits.to(dtype=torch.float32))
    hf_scores = lp.TopKLogitsWarper(5)(dummy_ids, hf_scores)
    hf_scores = lp.TopPLogitsWarper(0.6)(dummy_ids, hf_scores)
    hf_scores = lp.MinPLogitsWarper(0.15)(dummy_ids, hf_scores)
    allowed_ids = set(torch.nonzero(torch.isfinite(hf_scores[0]), as_tuple=False).squeeze(-1).tolist())
    assert 1 <= len(allowed_ids) <= 5

    for rng_factory, seed_fn in (
        (fs_dsl.SplitMix64, fs_rng.SeedSplitMix64),
        (fs_dsl.Xoshiro128Plus, fs_rng.SeedXoshiro128Plus),
    ):
        sampler_model = fs_dsl.Model(
            inputs={
                "logits": fs_dsl.InputCausal(spec=fs_spec.BF16[1, vocab]),
                "min_p": fs_dsl.InputParam(spec=fs_spec.FP32[1], default=0.0),
                "temperature": fs_dsl.InputParam(spec=fs_spec.FP32[1], default=0.7),
                "top_k": fs_dsl.InputParam(spec=fs_spec.INT32[1], default=5),
                "top_p": fs_dsl.InputParam(spec=fs_spec.FP32[1], default=0.6),
            },
            pipeline=[
                fs_dsl.Sampler(
                    src=fs_dsl.Ref(target="Model.inputs.logits"),
                    min_p=fs_dsl.Ref(target="Model.inputs.min_p"),
                    temperature=fs_dsl.Ref(target="Model.inputs.temperature"),
                    top_k=fs_dsl.Ref(target="Model.inputs.top_k"),
                    top_p=fs_dsl.Ref(target="Model.inputs.top_p"),
                    rng=rng_factory(),
                )
            ],
            outputs={"tokens": fs_dsl.Output(spec=fs_spec.INT64[1], src=fs_dsl.Ref(target="Model.Sampler"))},
            bindings={},
        )
        g_samp = torch.fx.Graph()
        sampler_model.Lower(graph=g_samp)
        root_samp = torch.nn.Module()
        root_samp.register_buffer("Model_Sampler_rng_state", seed_fn(seed=77))
        root_samp.register_buffer("Model_outputs_tokens", torch.full((1,), -1, dtype=torch.int64))
        gm_samp = torch.fx.GraphModule(root_samp, g_samp)

        drawn_ids: set[int] = set()
        for _ in range(200):
            assert (
                gm_samp(
                    raw_logits,
                    torch.tensor([0.15], dtype=torch.float32),
                    torch.tensor([0.7], dtype=torch.float32),
                    torch.tensor([5], dtype=torch.int32),
                    torch.tensor([0.6], dtype=torch.float32),
                )
                is None
            )
            tok = int(root_samp.Model_outputs_tokens.item())
            assert tok in allowed_ids
            drawn_ids.add(tok)
        assert drawn_ids == allowed_ids


def test_mini_mixtral_end_to_end_decode_and_sampler_determinism() -> None:
    def BuildMiniMixtral() -> tuple[torch.nn.Module, torch.fx.GraphModule, fs_kv_cache.KVCache]:
        model = fs_dsl.Model(
            inputs={
                "tokens": fs_dsl.InputCausal(spec=fs_spec.INT64[1]),
                "min_p": fs_dsl.InputParam(spec=fs_spec.FP32[1], default=0.0),
                "seed": fs_dsl.InputParam(spec=fs_spec.INT64[1], default=None),
                "temperature": fs_dsl.InputParam(spec=fs_spec.FP32[1], default=0.7),
                "top_k": fs_dsl.InputParam(spec=fs_spec.INT32[1], default=4),
                "top_p": fs_dsl.InputParam(spec=fs_spec.FP32[1], default=0.9),
            },
            pipeline=[
                fs_dsl.Embedding(src=fs_dsl.Ref(target="Model.inputs.tokens"), weight=fs_spec.BF16[16, 8]),
                fs_dsl.Repeat(
                    count=2,
                    body=[
                        fs_dsl.Residual(
                            steps=[
                                fs_dsl.RMSNorm(eps=1e-5, weight=fs_spec.BF16[8]),
                                fs_dsl.Attention(
                                    head_dim=4,
                                    num_q_heads=2,
                                    num_kv_heads=1,
                                    rope_theta=10000.0,
                                    q_proj=fs_dsl.Linear(weight=fs_spec.BF16[8, 8]),
                                    k_proj=fs_dsl.Linear(weight=fs_spec.BF16[4, 8]),
                                    v_proj=fs_dsl.Linear(weight=fs_spec.BF16[4, 8]),
                                    o_proj=fs_dsl.Linear(weight=fs_spec.BF16[8, 8]),
                                ),
                            ]
                        ),
                        fs_dsl.Residual(
                            steps=[
                                fs_dsl.RMSNorm(eps=1e-5, weight=fs_spec.BF16[8]),
                                fs_dsl.MoE(
                                    top_k=2,
                                    router=fs_dsl.Linear(weight=fs_spec.BF16[4, 8]),
                                    experts=fs_dsl.Parallel(
                                        count=4,
                                        body=[
                                            fs_dsl.SwiGLU(
                                                gate_proj=fs_dsl.Linear(weight=fs_spec.BF16[12, 8]),
                                                up_proj=fs_dsl.Linear(weight=fs_spec.BF16[12, 8]),
                                                down_proj=fs_dsl.Linear(weight=fs_spec.BF16[8, 12]),
                                            )
                                        ],
                                    ),
                                ),
                            ]
                        ),
                    ],
                ),
                fs_dsl.RMSNorm(eps=1e-5, weight=fs_spec.BF16[8]),
                fs_dsl.Linear(weight=fs_spec.BF16[16, 8]),
                fs_dsl.Sampler(
                    min_p=fs_dsl.Ref(target="Model.inputs.min_p"),
                    seed=fs_dsl.Ref(target="Model.inputs.seed"),
                    temperature=fs_dsl.Ref(target="Model.inputs.temperature"),
                    top_k=fs_dsl.Ref(target="Model.inputs.top_k"),
                    top_p=fs_dsl.Ref(target="Model.inputs.top_p"),
                ),
            ],
            outputs={
                "logits": fs_dsl.Output(spec=fs_spec.BF16[1, 16], src=fs_dsl.Ref(target="Model.Linear")),
                "tokens": fs_dsl.Output(spec=fs_spec.INT64[1], src=fs_dsl.Ref(target="Model.Sampler")),
            },
            bindings={
                "Model.Embedding.weight": fs_bindings.Normal(mean=0.0, std=0.05),
                "Model.Repeat[*].Residual[0].RMSNorm.weight": fs_bindings.Fill(value=1.0),
                "Model.Repeat[*].Residual[0].Attention.q_proj.weight": fs_bindings.Normal(mean=0.0, std=0.05),
                "Model.Repeat[*].Residual[0].Attention.k_proj.weight": fs_bindings.Normal(mean=0.0, std=0.05),
                "Model.Repeat[*].Residual[0].Attention.v_proj.weight": fs_bindings.Normal(mean=0.0, std=0.05),
                "Model.Repeat[*].Residual[0].Attention.o_proj.weight": fs_bindings.Normal(mean=0.0, std=0.05),
                "Model.Repeat[*].Residual[1].RMSNorm.weight": fs_bindings.Fill(value=1.0),
                "Model.Repeat[*].Residual[1].MoE.router.weight": fs_bindings.Normal(mean=0.0, std=0.05),
                "Model.Repeat[*].Residual[1].MoE.experts[*].SwiGLU.gate_proj.weight": fs_bindings.Normal(
                    mean=0.0, std=0.05
                ),
                "Model.Repeat[*].Residual[1].MoE.experts[*].SwiGLU.up_proj.weight": fs_bindings.Normal(
                    mean=0.0, std=0.05
                ),
                "Model.Repeat[*].Residual[1].MoE.experts[*].SwiGLU.down_proj.weight": fs_bindings.Normal(
                    mean=0.0, std=0.05
                ),
                "Model.RMSNorm.weight": fs_bindings.Fill(value=1.0),
                "Model.Linear.weight": fs_bindings.Normal(mean=0.0, std=0.05),
            },
        )
        graph = torch.fx.Graph()
        model.Lower(graph=graph)
        graph.lint()

        root = torch.nn.Module()
        gen = torch.Generator().manual_seed(1234)
        weight_shapes: dict[str, tuple[int, ...]] = {
            "Model_Embedding_weight": (16, 8),
            "Model_RMSNorm_weight": (8,),
            "Model_Linear_weight": (16, 8),
        }
        for layer_idx in range(2):
            p_attn = f"Model_Repeat_{layer_idx}_Residual_0"
            weight_shapes[f"{p_attn}_RMSNorm_weight"] = (8,)
            weight_shapes[f"{p_attn}_Attention_q_proj_weight"] = (8, 8)
            weight_shapes[f"{p_attn}_Attention_k_proj_weight"] = (4, 8)
            weight_shapes[f"{p_attn}_Attention_v_proj_weight"] = (4, 8)
            weight_shapes[f"{p_attn}_Attention_o_proj_weight"] = (8, 8)

            p_moe = f"Model_Repeat_{layer_idx}_Residual_1"
            weight_shapes[f"{p_moe}_RMSNorm_weight"] = (8,)
            weight_shapes[f"{p_moe}_MoE_router_weight"] = (4, 8)
            for exp_idx in range(4):
                p_exp = f"{p_moe}_MoE_experts_{exp_idx}_SwiGLU"
                weight_shapes[f"{p_exp}_gate_proj_weight"] = (12, 8)
                weight_shapes[f"{p_exp}_up_proj_weight"] = (12, 8)
                weight_shapes[f"{p_exp}_down_proj_weight"] = (8, 12)

        for attr_name, shape in weight_shapes.items():
            if attr_name.endswith("RMSNorm_weight"):
                root.register_buffer(attr_name, torch.ones(shape, dtype=torch.bfloat16))
            else:
                root.register_buffer(attr_name, torch.randn(shape, generator=gen, dtype=torch.bfloat16) * 0.1)

        kv_spec = fs_kv_cache_spec.KVCacheSpec(dtype=torch.bfloat16, head_dim=4, num_kv_heads=1, num_layers=2)
        pool = fs_torch_pool.TorchPool(
            device=torch.device("cpu"),
            page_bytes=kv_spec.bytes_per_chunk,
            total_bytes=kv_spec.bytes_per_chunk * 2,
        )
        shaper = fs_torch_shaper.TorchShaper(
            device=torch.device("cpu"),
            dtype=torch.int32,
            fill_value=fs_kv_cache.UNUSED_PAGE_ID,
            initial_shape=(fs_kv_cache.DEFAULT_INITIAL_PAGES,),
        )
        cache = fs_kv_cache.KVCache(pool=pool, shaper=shaper, spec=kv_spec, total_tokens=0)

        root.register_buffer(fs_kv_cache.POOL_ATTR, pool.pool)
        root.register_buffer(fs_kv_cache.NUM_TOKENS_ATTR, cache.metadata.num_tokens)
        root.register_buffer(fs_kv_cache.PAGE_IDS_ATTR, cache.metadata.page_ids)
        root.register_buffer("Model_Sampler_rng_state", fs_rng.SeedSplitMix64(seed=42))
        root.register_buffer("Model_outputs_logits", torch.zeros((1, 16), dtype=torch.bfloat16))
        root.register_buffer("Model_outputs_tokens", torch.full((1,), -1, dtype=torch.int64))
        return root, torch.fx.GraphModule(root, graph), cache

    root_a, gm_a, cache_a = BuildMiniMixtral()
    root_b, gm_b, cache_b = BuildMiniMixtral()

    seq_a: list[int] = []
    seq_b: list[int] = []
    for step_idx, tok in enumerate((1, 5, 9, 2), start=1):
        for root_cur, gm_cur, cache_cur, seq_cur in (
            (root_a, gm_a, cache_a, seq_a),
            (root_b, gm_b, cache_b, seq_b),
        ):
            ret = gm_cur(
                torch.tensor([tok], dtype=torch.int64),
                torch.tensor([0.05], dtype=torch.float32),
                torch.tensor([42], dtype=torch.int64),
                torch.tensor([0.8], dtype=torch.float32),
                torch.tensor([4], dtype=torch.int32),
                torch.tensor([0.9], dtype=torch.float32),
            )
            assert ret is None
            cache_cur.Advance()
            sampled = root_cur.Model_outputs_tokens
            logits = root_cur.Model_outputs_logits
            assert sampled.dtype == torch.int64 and tuple(sampled.shape) == (1,)
            assert logits.dtype == torch.bfloat16 and tuple(logits.shape) == (1, 16)
            assert bool(torch.isfinite(logits).all())
            assert 0 <= int(sampled.item()) < 16
            assert int(gm_cur.kv_cache_num_tokens.item()) == step_idx
            seq_cur.append(int(sampled.item()))

    # Identical initial RNG state produces bit-identical multi-step token trajectories and final RNG state.
    assert seq_a == seq_b
    assert torch.equal(root_a.Model_Sampler_rng_state, root_b.Model_Sampler_rng_state)

    # Greedy (temperature=0.0) selects exact argmax of Model_outputs_logits.
    assert (
        gm_a(
            torch.tensor([7], dtype=torch.int64),
            torch.tensor([0.0], dtype=torch.float32),
            torch.tensor([42], dtype=torch.int64),
            torch.tensor([0.0], dtype=torch.float32),
            torch.tensor([4], dtype=torch.int32),
            torch.tensor([1.0], dtype=torch.float32),
        )
        is None
    )
    expected_greedy = int(torch.argmax(root_a.Model_outputs_logits.to(dtype=torch.float32), dim=-1).item())
    assert int(root_a.Model_outputs_tokens.item()) == expected_greedy


def test_attention_multi_page_growth_and_custom_kernel() -> None:
    torch.manual_seed(7)
    hidden = 16
    inter = 32
    vocab = 32
    num_q = 4
    num_kv = 2
    head_dim = 4
    num_layers = 2
    page_size = fs_kv_cache_spec.MIN_PAGE_SIZE

    mistral_cfg = transformers.MistralConfig(
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=num_layers,
        num_attention_heads=num_q,
        num_key_value_heads=num_kv,
        head_dim=head_dim,
        vocab_size=vocab,
        max_position_embeddings=512,
        rms_norm_eps=1e-5,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    base_dense = fs_base_mistral.CausalLM(config=mistral_cfg).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for param in base_dense.parameters():
            param.normal_(mean=0.0, std=0.05)

    def SmallPageKernel(
        *,
        k_new: torch.Tensor,
        kv_pool: torch.Tensor,
        local_layer: int,
        num_tokens: torch.Tensor,
        page_ids: torch.Tensor,
        q: torch.Tensor,
        scaling: float,
        v_new: torch.Tensor,
    ) -> torch.Tensor:
        return fs_kv_attention.AttendDecodeLoop(
            k_new=k_new,
            kv_pool=kv_pool,
            local_layer=local_layer,
            num_tokens=num_tokens,
            page_ids=page_ids,
            page_size=page_size,
            q=q,
            scaling=scaling,
            v_new=v_new,
        )

    dsl_model = fs_dsl.Model(
        inputs={"tokens": fs_dsl.InputCausal(spec=fs_spec.INT64[1])},
        pipeline=[
            fs_dsl.Embedding(src=fs_dsl.Ref(target="Model.inputs.tokens"), weight=fs_spec.BF16[vocab, hidden]),
            fs_dsl.Repeat(
                count=num_layers,
                body=[
                    fs_dsl.Residual(
                        steps=[
                            fs_dsl.RMSNorm(eps=1e-5, weight=fs_spec.BF16[hidden]),
                            fs_dsl.Attention(
                                head_dim=head_dim,
                                num_q_heads=num_q,
                                num_kv_heads=num_kv,
                                rope_theta=10000.0,
                                q_proj=fs_dsl.Linear(weight=fs_spec.BF16[num_q * head_dim, hidden]),
                                k_proj=fs_dsl.Linear(weight=fs_spec.BF16[num_kv * head_dim, hidden]),
                                v_proj=fs_dsl.Linear(weight=fs_spec.BF16[num_kv * head_dim, hidden]),
                                o_proj=fs_dsl.Linear(weight=fs_spec.BF16[hidden, num_q * head_dim]),
                                kernel=SmallPageKernel,
                            ),
                        ]
                    ),
                    fs_dsl.Residual(
                        steps=[
                            fs_dsl.RMSNorm(eps=1e-5, weight=fs_spec.BF16[hidden]),
                            fs_dsl.SwiGLU(
                                gate_proj=fs_dsl.Linear(weight=fs_spec.BF16[inter, hidden]),
                                up_proj=fs_dsl.Linear(weight=fs_spec.BF16[inter, hidden]),
                                down_proj=fs_dsl.Linear(weight=fs_spec.BF16[hidden, inter]),
                            ),
                        ]
                    ),
                ],
            ),
            fs_dsl.RMSNorm(eps=1e-5, weight=fs_spec.BF16[hidden]),
            fs_dsl.Linear(weight=fs_spec.BF16[vocab, hidden]),
        ],
        outputs={"logits": fs_dsl.Output(spec=fs_spec.BF16[1, vocab], src=fs_dsl.Ref(target="Model.Linear"))},
        bindings={
            "Model.Embedding.weight": fs_bindings.HF(key="model.embed_tokens.weight"),
            "Model.Repeat[*].Residual[0].RMSNorm.weight": fs_bindings.HF(key="model.layers.{0}.input_layernorm.weight"),
            "Model.Repeat[*].Residual[0].Attention.q_proj.weight": fs_bindings.HF(key="model.layers.{0}.self_attn.q_proj.weight"),
            "Model.Repeat[*].Residual[0].Attention.k_proj.weight": fs_bindings.HF(key="model.layers.{0}.self_attn.k_proj.weight"),
            "Model.Repeat[*].Residual[0].Attention.v_proj.weight": fs_bindings.HF(key="model.layers.{0}.self_attn.v_proj.weight"),
            "Model.Repeat[*].Residual[0].Attention.o_proj.weight": fs_bindings.HF(key="model.layers.{0}.self_attn.o_proj.weight"),
            "Model.Repeat[*].Residual[1].RMSNorm.weight": fs_bindings.HF(key="model.layers.{0}.post_attention_layernorm.weight"),
            "Model.Repeat[*].Residual[1].SwiGLU.gate_proj.weight": fs_bindings.HF(key="model.layers.{0}.mlp.gate_proj.weight"),
            "Model.Repeat[*].Residual[1].SwiGLU.up_proj.weight": fs_bindings.HF(key="model.layers.{0}.mlp.up_proj.weight"),
            "Model.Repeat[*].Residual[1].SwiGLU.down_proj.weight": fs_bindings.HF(key="model.layers.{0}.mlp.down_proj.weight"),
            "Model.RMSNorm.weight": fs_bindings.HF(key="model.norm.weight"),
            "Model.Linear.weight": fs_bindings.HF(key="lm_head.weight"),
        },
    )

    graph = torch.fx.Graph()
    dsl_model.Lower(graph=graph)
    root = torch.nn.Module()
    state_dict = base_dense.state_dict()
    for lhs, binding in dsl_model.bindings.items():
        assert isinstance(binding, fs_bindings.HF)
        if binding.arity == 0:
            flat_name = lhs.replace(".", "_").replace("[", "_").replace("]", "")
            root.register_buffer(flat_name, state_dict[binding.key].clone())
        else:
            for layer_idx in range(num_layers):
                concrete_lhs = lhs.replace("[*]", f"[{layer_idx}]")
                flat_name = concrete_lhs.replace(".", "_").replace("[", "_").replace("]", "")
                root.register_buffer(flat_name, state_dict[binding.key.format(layer_idx)].clone())

    kv_spec = fs_kv_cache_spec.KVCacheSpec(
        dtype=torch.bfloat16,
        head_dim=head_dim,
        num_kv_heads=num_kv,
        num_layers=num_layers,
        page_size=page_size,
    )
    pool = fs_torch_pool.TorchPool(
        device=torch.device("cpu"),
        page_bytes=kv_spec.bytes_per_chunk,
        total_bytes=kv_spec.bytes_per_chunk * 4,
    )
    shaper = fs_torch_shaper.TorchShaper(
        device=torch.device("cpu"),
        dtype=torch.int32,
        fill_value=fs_kv_cache.UNUSED_PAGE_ID,
        initial_shape=(2,),
    )
    cache = fs_kv_cache.KVCache(pool=pool, shaper=shaper, spec=kv_spec, total_tokens=0)

    root.register_buffer(fs_kv_cache.POOL_ATTR, pool.pool)
    root.register_buffer(fs_kv_cache.NUM_TOKENS_ATTR, cache.metadata.num_tokens)
    root.register_buffer(fs_kv_cache.PAGE_IDS_ATTR, cache.metadata.page_ids)
    root.register_buffer("Model_outputs_logits", torch.zeros((1, vocab), dtype=torch.bfloat16))
    gm = torch.fx.GraphModule(root, graph)

    past_kv = transformers.DynamicCache(config=mistral_cfg)
    tok_stream = torch.randint(0, vocab, (270,), dtype=torch.int64)
    for step_idx, tok_tensor in enumerate(tok_stream, start=1):
        gm.kv_cache_page_ids = cache.metadata.page_ids
        assert gm(tok_tensor.reshape((1,))) is None
        cache.Advance()
        with torch.no_grad():
            ref_out = base_dense(input_ids=tok_tensor.reshape((1, 1)), past_key_values=past_kv)
        torch.testing.assert_close(root.Model_outputs_logits, ref_out.logits[:, 0, :], atol=2e-2, rtol=2e-2)
        assert cache.total_tokens == step_idx

    # 270 tokens across 128-token pages spans 3 allocated pages and forces TorchShaper doubling (2 -> 4).
    assert cache.num_pages == 3
    assert shaper.size == 4
    assert pool.num_free_pages == 1
