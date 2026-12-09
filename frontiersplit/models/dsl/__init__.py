"""Public DSL vocabulary facade."""

from frontiersplit.models.dsl import attention as fs_attention
from frontiersplit.models.dsl import model as fs_model
from frontiersplit.models.dsl import moe as fs_moe
from frontiersplit.models.dsl import primitives as fs_primitives
from frontiersplit.models.dsl import rng as fs_rng
from frontiersplit.models.dsl import sampler as fs_sampler
from frontiersplit.models.dsl import term as fs_term


Attention = fs_attention.Attention
Embedding = fs_primitives.Embedding
Input = fs_model.Input
InputCausal = fs_model.InputCausal
InputParam = fs_model.InputParam
Linear = fs_primitives.Linear
MoE = fs_moe.MoE
Model = fs_model.Model
Output = fs_model.Output
Parallel = fs_primitives.Parallel
PipelineTerm = fs_term.PipelineTerm
RMSNorm = fs_primitives.RMSNorm
Ref = fs_term.Ref
Repeat = fs_primitives.Repeat
Residual = fs_primitives.Residual
Sampler = fs_sampler.Sampler
SplitMix64 = fs_rng.SplitMix64
SwiGLU = fs_primitives.SwiGLU
Term = fs_term.Term
Xoshiro128Plus = fs_rng.Xoshiro128Plus
