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

"""Chopgrad fine-tuning script for LTX-2.3.

Uses the LTX2 VAE and transformer with zero audio inputs and
``isolate_modalities=True``. Transformer loading quirks (config renames,
meta-tensor patching) are handled in ``models/ltx23*.py``.

Usage::

    torchrun --nproc_per_node=N examples/train_ltx23.py \\
        --config configs/ltx23_lowres.py \\
        --TRAIN_DIR /path/to/data \\
        --VAL_DIR /path/to/val \\
        --CHECKPOINT_DIR /path/to/checkpoints
"""

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.distributed as dist
import torchvision
from diffusers.pipelines.ltx2.pipeline_ltx2 import LTX2Pipeline
from torch.distributed.fsdp import (
    FullStateDictConfig,
    FullyShardedDataParallel,
    StateDictType,
)

from chopgrad import ChopGrad
from common import (
    CheckpointManager,
    MetricLogger,
    config_to_dict,
    init_distributed,
    load_config,
    LPIPS,
    make_vis_dir,
    require_set,
    run_chopgrad_training_loop,
)
from models.ltx23 import load_ltx23_vae_and_transformer_fsdp


def save_checkpoint(step, transformer, optimizer, checkpoint_dir, rank, save_optimizer=True):
    os.makedirs(checkpoint_dir, exist_ok=True)
    dist.barrier()
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FullyShardedDataParallel.state_dict_type(transformer, StateDictType.FULL_STATE_DICT, cfg):
        state_dict = transformer.state_dict()
        if rank == 0:
            torch.save(state_dict, os.path.join(checkpoint_dir, "transformer.pt"))
    if save_optimizer:
        optim_state = FullyShardedDataParallel.full_optim_state_dict(
            transformer, optimizer, rank0_only=True
        )
        if rank == 0:
            torch.save(optim_state, os.path.join(checkpoint_dir, "optimizer.pt"))


def main():
    cfg = load_config()
    require_set(cfg, ["TRAIN_DIR", "VAL_DIR", "CHECKPOINT_DIR"])
    if cfg.MAX_TRAIN_STEPS <= 0:
        raise SystemExit("MAX_TRAIN_STEPS must be a positive integer")

    os.environ.setdefault("NCCL_MAX_NCHANNELS", "4")
    device, world_size, rank, local_rank, sp_size, sp_rank, sp_group = init_distributed(
        cfg.RING_SIZE, cfg.ULYSSES_SIZE
    )
    if rank == 0:
        print(f"Starting LTX-2.3 training with {world_size} workers, SP size {sp_size}")
        if sp_size == 1:
            print(
                f"  Pure data-parallel mode: {world_size} independent samples per step "
                f"(ULYSSES_SIZE={cfg.ULYSSES_SIZE}, RING_SIZE={cfg.RING_SIZE})"
            )

    vae, transformer = load_ltx23_vae_and_transformer_fsdp(
        rank,
        device,
        cfg.MODEL_ID,
        cfg.RESUME_CHECKPOINT,
        config_overrides=cfg.LTX23_CONFIG_OVERRIDES,
        prompt_adaln_renames=cfg.LTX23_PROMPT_ADALN_RENAMES,
        use_sequence_parallel_transformer=cfg.USE_SEQUENCE_PARALLEL_TRANSFORMER,
    )

    optimizer = torch.optim.AdamW(
        transformer.transformer_blocks.parameters(),
        lr=cfg.LEARNING_RATE,
    )
    if cfg.RESUME_CHECKPOINT is not None:
        opt_path = os.path.join(cfg.RESUME_CHECKPOINT, "optimizer.pt")
        if os.path.exists(opt_path):
            optim_state_dict = torch.load(opt_path, map_location="cpu")
            optim_state = FullyShardedDataParallel.scatter_full_optim_state_dict(
                optim_state_dict, transformer
            )
            optimizer.load_state_dict(optim_state)
            if rank == 0:
                print(f"Resumed optimizer state from: {opt_path}")

    generator = torch.Generator(device="cpu").manual_seed(cfg.GENERATOR_SEED)
    eval_generator = torch.Generator(device="cpu").manual_seed(cfg.GENERATOR_SEED + 1)

    chopgrad = ChopGrad(
        vae,
        LPIPS(),
        sp_rank=sp_rank,
        sp_group=sp_group,
        sp_world_size=sp_size,
        truncation_distance=cfg.CHOPGRAD_TRUNCATION_DISTANCE,
    )
    ckpt_manager = CheckpointManager(cfg.CHECKPOINT_DIR, max_to_keep=cfg.MAX_CHECKPOINTS)

    metric_logger = MetricLogger(
        backend=cfg.LOG_BACKEND,
        rank=rank,
        log_dir=cfg.LOG_DIR,
        project=cfg.WANDB_PROJECT,
        name=cfg.WANDB_RUN_NAME,
    )

    p = transformer.config.patch_size
    p_t = transformer.config.patch_size_t

    run_cfg = config_to_dict(cfg)
    run_cfg["script_path"] = os.path.abspath(__file__)
    run_cfg["config_path"] = getattr(cfg, "_config_path", None)
    run_cfg.update(
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
        sp_size=sp_size,
        sp_rank=sp_rank,
        patch_size=p,
        patch_size_t=p_t,
    )
    if hasattr(transformer.config, "to_dict"):
        run_cfg["transformer_hf_config"] = transformer.config.to_dict()
    metric_logger.log_config(run_cfg)

    vis_dir = make_vis_dir(rank)
    if rank == 0:
        metric_logger.print(f"[vis]  writing visualization videos under {vis_dir}")

    def _pack(latents):
        return LTX2Pipeline._pack_latents(latents, patch_size=p, patch_size_t=p_t)

    def _unpack(packed, t_lat, h_lat, w_lat):
        return LTX2Pipeline._unpack_latents(
            packed,
            t_lat // p_t,
            h_lat // p,
            w_lat // p,
            patch_size=p,
            patch_size_t=p_t,
        )

    def preprocess(input_video_path, target_video_path):
        input_frames, _, _ = torchvision.io.read_video(str(input_video_path), pts_unit="sec")
        target_frames, _, _ = torchvision.io.read_video(str(target_video_path), pts_unit="sec")

        T = input_frames.shape[0]
        indices = torch.linspace(0, T - 1, cfg.TARGET_FRAMES).long()
        input_frames = input_frames[indices]
        target_frames = target_frames[indices]

        def to_video_tensor(frames):
            t = frames.permute(0, 3, 1, 2).float() / 255.0
            t = torchvision.transforms.functional.resize(
                t, [cfg.TARGET_HEIGHT, cfg.TARGET_WIDTH], antialias=True
            )
            t = t * 2.0 - 1.0
            return t.permute(1, 0, 2, 3).unsqueeze(0)

        input_vid = to_video_tensor(input_frames).to(torch.bfloat16).to(device)
        target_vid = to_video_tensor(target_frames).to(device)
        input_latents = vae.encode(input_vid).latent_dist.sample()
        return input_latents, None, target_vid

    def transformer_forward(latents_input):
        B, C, T_lat, H_lat, W_lat = latents_input.shape
        packed = _pack(latents_input)

        t = torch.zeros(B, dtype=torch.long, device=device)
        sigma_t = torch.zeros(B, dtype=torch.float32, device=device)
        enc_hs = torch.zeros(B, cfg.TEXT_SEQ_LEN, cfg.TEXT_DIM, dtype=torch.bfloat16, device=device)
        enc_attn_mask = torch.ones(B, cfg.TEXT_SEQ_LEN, dtype=torch.long, device=device)

        audio_hs = torch.zeros(B, cfg.AUDIO_NUM_FRAMES, cfg.AUDIO_IN_CHANNELS, dtype=torch.bfloat16, device=device)
        audio_enc_hs = torch.zeros(B, cfg.TEXT_SEQ_LEN, cfg.AUDIO_TEXT_DIM, dtype=torch.bfloat16, device=device)
        audio_enc_attn_mask = torch.ones(B, cfg.TEXT_SEQ_LEN, dtype=torch.long, device=device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = transformer(
                hidden_states=packed,
                audio_hidden_states=audio_hs,
                encoder_hidden_states=enc_hs,
                audio_encoder_hidden_states=audio_enc_hs,
                timestep=t,
                audio_timestep=t,
                sigma=sigma_t,
                audio_sigma=sigma_t,
                encoder_attention_mask=enc_attn_mask,
                audio_encoder_attention_mask=audio_enc_attn_mask,
                num_frames=T_lat // p_t,
                height=H_lat // p,
                width=W_lat // p,
                fps=24.0,
                audio_num_frames=cfg.AUDIO_NUM_FRAMES,
                isolate_modalities=True,
            )

        return _unpack(out.sample, T_lat, H_lat, W_lat)

    run_chopgrad_training_loop(
        cfg,
        train_dir=cfg.TRAIN_DIR,
        preprocess=preprocess,
        transformer_forward=transformer_forward,
        chopgrad=chopgrad,
        optimizer=optimizer,
        transformer=transformer,
        vae=vae,
        device=device,
        rank=rank,
        generator=generator,
        eval_generator=eval_generator,
        metric_logger=metric_logger,
        ckpt_manager=ckpt_manager,
        vis_dir=vis_dir,
        save_checkpoint=save_checkpoint,
    )

    metric_logger.close()


if __name__ == "__main__":
    main()
