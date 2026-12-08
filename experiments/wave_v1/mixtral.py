from frontiersplit.models import bindings as fs_bindings
from frontiersplit.models import dsl as fs_dsl
from frontiersplit.models import spec as fs_spec


def DefineModel() -> fs_dsl.Model:
    # HF Config
    HEAD_DIM = 128
    HIDDEN_SIZE = 4096
    INTERMEDIATE_SIZE = 14336
    NUM_ATTENTION_HEADS = 32
    NUM_EXPERTS_PER_TOK = 2
    NUM_HIDDEN_LAYERS = 32
    NUM_KEY_VALUE_HEADS = 8
    NUM_LOCAL_EXPERTS = 8
    RMS_NORM_EPS = 1e-5
    ROPE_THETA = 1_000_000.0
    VOCAB_SIZE = 32000

    # HF Parameters
    MIN_P = 0.0
    SEED = None
    TEMPERATURE = 0.0
    TOP_K = 50
    TOP_P = 1.0

    return fs_dsl.Model(
        inputs={
            "tokens":      fs_dsl.InputCausal(spec=fs_spec.INT64[1]),
            "min_p":       fs_dsl.InputParam(spec=fs_spec.FP32[1], default=MIN_P),
            "seed":        fs_dsl.InputParam(spec=fs_spec.INT64[1], default=SEED),
            "temperature": fs_dsl.InputParam(spec=fs_spec.FP32[1], default=TEMPERATURE),
            "top_k":       fs_dsl.InputParam(spec=fs_spec.INT32[1], default=TOP_K),
            "top_p":       fs_dsl.InputParam(spec=fs_spec.FP32[1], default=TOP_P),
        },
        pipeline=[
            fs_dsl.Embedding(
                src=fs_dsl.Ref(target="Model.inputs.tokens"),
                weight=fs_spec.BF16[VOCAB_SIZE, HIDDEN_SIZE],
            ),
            fs_dsl.Repeat(
                count=NUM_HIDDEN_LAYERS,
                body=[
                    fs_dsl.Residual(
                        steps=[
                            fs_dsl.RMSNorm(eps=RMS_NORM_EPS, weight=fs_spec.BF16[HIDDEN_SIZE]),
                            fs_dsl.Attention(
                                head_dim=HEAD_DIM,
                                num_q_heads=NUM_ATTENTION_HEADS,
                                num_kv_heads=NUM_KEY_VALUE_HEADS,
                                rope_theta=ROPE_THETA,
                                q_proj=fs_dsl.Linear(weight=fs_spec.BF16[NUM_ATTENTION_HEADS * HEAD_DIM, HIDDEN_SIZE]),
                                k_proj=fs_dsl.Linear(weight=fs_spec.BF16[NUM_KEY_VALUE_HEADS * HEAD_DIM, HIDDEN_SIZE]),
                                v_proj=fs_dsl.Linear(weight=fs_spec.BF16[NUM_KEY_VALUE_HEADS * HEAD_DIM, HIDDEN_SIZE]),
                                o_proj=fs_dsl.Linear(weight=fs_spec.BF16[HIDDEN_SIZE, NUM_ATTENTION_HEADS * HEAD_DIM]),
                            ),
                        ]
                    ),
                    fs_dsl.Residual(
                        steps=[
                            fs_dsl.RMSNorm(eps=RMS_NORM_EPS, weight=fs_spec.BF16[HIDDEN_SIZE]),
                            fs_dsl.MoE(
                                top_k=NUM_EXPERTS_PER_TOK,
                                router=fs_dsl.Linear(weight=fs_spec.BF16[NUM_LOCAL_EXPERTS, HIDDEN_SIZE]),
                                experts=fs_dsl.Parallel(
                                    count=NUM_LOCAL_EXPERTS,
                                    body=[
                                        fs_dsl.SwiGLU(
                                            gate_proj=fs_dsl.Linear(weight=fs_spec.BF16[INTERMEDIATE_SIZE, HIDDEN_SIZE]),
                                            up_proj=fs_dsl.Linear(weight=fs_spec.BF16[INTERMEDIATE_SIZE, HIDDEN_SIZE]),
                                            down_proj=fs_dsl.Linear(weight=fs_spec.BF16[HIDDEN_SIZE, INTERMEDIATE_SIZE]),
                                        ),
                                    ],
                                ),
                            ),
                        ]
                    ),
                ],
            ),
            fs_dsl.RMSNorm(eps=RMS_NORM_EPS, weight=fs_spec.BF16[HIDDEN_SIZE]),
            fs_dsl.Linear(weight=fs_spec.BF16[VOCAB_SIZE, HIDDEN_SIZE]),
            fs_dsl.Sampler(
                min_p=fs_dsl.Ref(target="Model.inputs.min_p"),
                seed=fs_dsl.Ref(target="Model.inputs.seed"),
                temperature=fs_dsl.Ref(target="Model.inputs.temperature"),
                top_k=fs_dsl.Ref(target="Model.inputs.top_k"),
                top_p=fs_dsl.Ref(target="Model.inputs.top_p"),
            ),
        ],
        outputs={
            "tokens": fs_dsl.Output(spec=fs_spec.INT64[1], src=fs_dsl.Ref(target="Model.Sampler")),
        },
        bindings={
            "Model.Embedding.weight":                                             fs_bindings.HF(key="model.embed_tokens.weight"),
            "Model.Repeat[*].Residual[0].RMSNorm.weight":                         fs_bindings.HF(key="model.layers.{0}.input_layernorm.weight"),
            "Model.Repeat[*].Residual[0].Attention.q_proj.weight":                fs_bindings.HF(key="model.layers.{0}.self_attn.q_proj.weight"),
            "Model.Repeat[*].Residual[0].Attention.k_proj.weight":                fs_bindings.HF(key="model.layers.{0}.self_attn.k_proj.weight"),
            "Model.Repeat[*].Residual[0].Attention.v_proj.weight":                fs_bindings.HF(key="model.layers.{0}.self_attn.v_proj.weight"),
            "Model.Repeat[*].Residual[0].Attention.o_proj.weight":                fs_bindings.HF(key="model.layers.{0}.self_attn.o_proj.weight"),
            "Model.Repeat[*].Residual[1].RMSNorm.weight":                         fs_bindings.HF(key="model.layers.{0}.post_attention_layernorm.weight"),
            "Model.Repeat[*].Residual[1].MoE.router.weight":                      fs_bindings.HF(key="model.layers.{0}.block_sparse_moe.gate.weight"),
            "Model.Repeat[*].Residual[1].MoE.experts[*].SwiGLU.gate_proj.weight": fs_bindings.HF(key="model.layers.{0}.block_sparse_moe.experts.{1}.w1.weight"),
            "Model.Repeat[*].Residual[1].MoE.experts[*].SwiGLU.up_proj.weight":   fs_bindings.HF(key="model.layers.{0}.block_sparse_moe.experts.{1}.w3.weight"),
            "Model.Repeat[*].Residual[1].MoE.experts[*].SwiGLU.down_proj.weight": fs_bindings.HF(key="model.layers.{0}.block_sparse_moe.experts.{1}.w2.weight"),
            "Model.RMSNorm.weight":                                               fs_bindings.HF(key="model.norm.weight"),
            "Model.Linear.weight":                                                fs_bindings.HF(key="lm_head.weight"),
        },
    )
