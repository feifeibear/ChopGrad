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

"""Run a trained CogVideoX transformer over a directory of input videos.

Usage::

    torchrun --nproc_per_node=N examples/inference_cogvideox.py \\
        --config configs/cogvideox_2b_lowres.py \\
        --RESUME_CHECKPOINT /path/to/cogvideox_checkpoints/step_000020 \\
        --INFERENCE_INPUT_DIR /path/to/data \\
        --INFERENCE_OUTPUT_DIR /path/to/results

Pick ``configs/cogvideox_2b_*.py`` or ``configs/cogvideox_5b_*.py`` to match the
checkpoint's parameter count (2B vs 5B) and resolution / SP layout.

``INFERENCE_INPUT_DIR`` must contain an ``input/`` subdirectory of mp4s.  All config
fields can be overridden on the CLI the same way as for training.
"""

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torchvision

from common import (
    MetricLogger,
    config_to_dict,
    init_distributed,
    load_config,
    require_set,
    run_inference,
)
from models.cogvideox import load_cogvideox_vae_and_transformer_fsdp


def main():
    cfg = load_config()
    require_set(cfg, ["RESUME_CHECKPOINT", "INFERENCE_INPUT_DIR", "INFERENCE_OUTPUT_DIR"])

    os.environ.setdefault("NCCL_MAX_NCHANNELS", "4")
    device, world_size, rank, local_rank, sp_size, sp_rank, sp_group = init_distributed(
        cfg.RING_SIZE, cfg.ULYSSES_SIZE
    )
    if rank == 0:
        print(f"Starting CogVideoX inference with {world_size} workers, SP size {sp_size}")

    vae, transformer = load_cogvideox_vae_and_transformer_fsdp(
        rank,
        device,
        cfg.MODEL_ID,
        cfg.RESUME_CHECKPOINT,
        use_sequence_parallel_transformer=cfg.USE_SEQUENCE_PARALLEL_TRANSFORMER,
    )
    transformer.eval()

    metric_logger = MetricLogger(backend="stdout", rank=rank)
    if rank == 0:
        run_cfg = config_to_dict(cfg)
        run_cfg["script_path"] = os.path.abspath(__file__)
        run_cfg["config_path"] = getattr(cfg, "_config_path", None)
        run_cfg.update(world_size=world_size, sp_size=sp_size)
        if hasattr(transformer.config, "to_dict"):
            run_cfg["transformer_hf_config"] = transformer.config.to_dict()
        metric_logger.log_config(run_cfg)

    def preprocess(input_video_path):
        input_frames, _, _ = torchvision.io.read_video(str(input_video_path), pts_unit="sec")
        T = input_frames.shape[0]
        indices = torch.linspace(0, T - 1, cfg.TARGET_FRAMES).long()
        input_frames = input_frames[indices]

        def to_video_tensor(frames):
            t = frames.permute(0, 3, 1, 2).float() / 255.0
            t = torchvision.transforms.functional.resize(
                t, [cfg.TARGET_HEIGHT, cfg.TARGET_WIDTH], antialias=True
            )
            t = t * 2.0 - 1.0
            return t.permute(1, 0, 2, 3).unsqueeze(0)

        input_vid = to_video_tensor(input_frames).to(torch.bfloat16).to(device)
        with torch.no_grad():
            return vae.encode(input_vid).latent_dist.sample()

    def transformer_forward(latents_input):
        latents_input = latents_input.permute(0, 2, 1, 3, 4)
        t = torch.zeros(1, dtype=torch.long, device=device)
        enc_hs = torch.zeros(1, cfg.TEXT_SEQ_LEN, cfg.TEXT_DIM, dtype=torch.bfloat16, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = transformer(
                hidden_states=latents_input,
                encoder_hidden_states=enc_hs,
                timestep=t,
            ).sample
        return out.permute(0, 2, 1, 3, 4)

    run_inference(
        cfg.INFERENCE_INPUT_DIR,
        cfg.INFERENCE_OUTPUT_DIR,
        preprocess,
        transformer_forward,
        vae,
        device,
        vis_fps=cfg.VIS_FPS,
        max_videos=cfg.INFERENCE_MAX_VIDEOS,
        logger=metric_logger,
    )
    metric_logger.close()


if __name__ == "__main__":
    main()
