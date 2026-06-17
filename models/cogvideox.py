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

"""Model loading utilities for CogVideoX VAE and transformer under FSDP."""

import os
from functools import partial
from typing import Optional

import torch
from diffusers import AutoencoderKLCogVideoX, CogVideoXTransformer3DModel
from diffusers.models.transformers.cogvideox_transformer_3d import CogVideoXBlock
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import (
    FullStateDictConfig,
    FullyShardedDataParallel,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import CustomPolicy


def load_cogvideox_vae_and_transformer_fsdp(
    rank: int,
    device: torch.device,
    model_id: str,
    resume_checkpoint: Optional[str],
    use_sequence_parallel_transformer: bool,
):
    """Load CogVideoX VAE + transformer, optionally SP-wrapped, then apply FSDP + activation checkpointing."""
    vae = AutoencoderKLCogVideoX.from_pretrained(
        model_id, subfolder="vae", torch_dtype=torch.bfloat16
    ).to(device)

    if use_sequence_parallel_transformer:
        from .cogvideox_sp import SpCogVideoXTransformer3DModel

        transformer = SpCogVideoXTransformer3DModel.from_pretrained(
            model_id, subfolder="transformer"
        )
    else:
        transformer = CogVideoXTransformer3DModel.from_pretrained(
            model_id, subfolder="transformer"
        )

    if resume_checkpoint is not None:
        state_dict = torch.load(
            os.path.join(resume_checkpoint, "transformer.pt"), map_location="cpu"
        )
        transformer.load_state_dict(state_dict)
        if rank == 0:
            print(f"Resuming model training from checkpoint: {resume_checkpoint}")

    def wrap_fn(module):
        return isinstance(module, CogVideoXBlock)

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
        check_fn=lambda submodule: isinstance(submodule, CogVideoXBlock),
    )
    return vae, transformer
