# Copyright 2026 Torc Robotics, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Model loading utilities for LTX-2.3 VAE and transformer under FSDP."""

import os
from functools import partial
from typing import Any, Dict, Optional

import torch
from diffusers import AutoencoderKLLTX2Video, LTX2VideoTransformer3DModel
from diffusers.models.transformers.transformer_ltx2 import LTX2VideoTransformerBlock
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import FullyShardedDataParallel, ShardingStrategy
from torch.distributed.fsdp.wrap import CustomPolicy

from .ltx23_meta import materialize_meta_params_from_renamed_checkpoint


def load_ltx23_vae_and_transformer_fsdp(
    rank: int,
    device: torch.device,
    model_id: str,
    resume_checkpoint: Optional[str],
    config_overrides: Dict[str, Any],
    prompt_adaln_renames: Dict[str, str],
    use_sequence_parallel_transformer: bool,
):
    """
    Load LTX-2.3 VAE (with upsample_type workaround) and transformer under FSDP.

    ``config_overrides`` / ``prompt_adaln_renames`` match the published LTX-2.3
    checkpoint quirks documented in ``examples/train_ltx23.py``.
    """
    vae_cfg = AutoencoderKLLTX2Video.load_config(model_id, subfolder="vae")
    upsample_type_reversed = tuple(reversed(vae_cfg["upsample_type"]))
    vae = AutoencoderKLLTX2Video.from_pretrained(
        model_id,
        subfolder="vae",
        torch_dtype=torch.bfloat16,
        upsample_type=upsample_type_reversed,
    ).to(device)

    if use_sequence_parallel_transformer:
        from .ltx23_sp import SpLTX2VideoTransformer3DModel

        transformer = SpLTX2VideoTransformer3DModel.from_pretrained(
            model_id,
            subfolder="transformer",
            prompt_adaln_renames=prompt_adaln_renames,
            **config_overrides,
        ).to(torch.bfloat16)
    else:
        transformer = LTX2VideoTransformer3DModel.from_pretrained(
            model_id, subfolder="transformer", **config_overrides
        ).to(torch.bfloat16)
        materialize_meta_params_from_renamed_checkpoint(
            transformer, model_id, "transformer", prompt_adaln_renames
        )

    if resume_checkpoint is not None:
        state_dict = torch.load(
            os.path.join(resume_checkpoint, "transformer.pt"), map_location="cpu"
        )
        transformer.load_state_dict(state_dict)
        if rank == 0:
            print(f"Resuming model training from checkpoint: {resume_checkpoint}")

    def wrap_fn(module):
        return isinstance(module, LTX2VideoTransformerBlock)

    wrap_policy = CustomPolicy(wrap_fn)
    fsdp_kwargs = {
        "auto_wrap_policy": wrap_policy,
        "sharding_strategy": ShardingStrategy.HYBRID_SHARD,
        "use_orig_params": True,
    }
    transformer = FullyShardedDataParallel(transformer, **fsdp_kwargs)
    transformer.to(device)

    apply_activation_checkpointing(
        transformer,
        checkpoint_wrapper_fn=partial(
            checkpoint_wrapper,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
        ),
        check_fn=lambda submodule: isinstance(submodule, LTX2VideoTransformerBlock),
    )
    return vae, transformer
