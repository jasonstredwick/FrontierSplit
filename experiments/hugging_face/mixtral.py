import torch
import transformers.models.mixtral.modeling_mixtral

import experiments.hugging_face._transformers

from frontiersplit.models import interface as fs_interface


def LoadModel(
    *,
    checkpoint: str,
    revision: str,
    dtype: torch.dtype,
    device: torch.device,
    attention: str
) -> fs_interface.Model:
    return experiments.hugging_face._transformers.LoadModel(
        model_class=transformers.models.mixtral.modeling_mixtral.MixtralForCausalLM,
        checkpoint=checkpoint,
        revision=revision,
        dtype=dtype,
        device=device,
        attention=attention,
    )
