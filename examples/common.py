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

"""Shared utilities for chopgrad training, evaluation, and inference scripts."""

import argparse
import ast
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import lpips as lpips_module
import torch
import torch.distributed as dist
import torchvision

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.distributed_env import (
    configure_sequence_parallel_backend,
    get_sequence_parallel_world_size,
    get_sp_device_group,
    maybe_init_torch_process_group,
)


def run_config_to_jsonable(obj: Any) -> Any:
    """Convert a nested run config (dicts, lists, tuples) to JSON-serializable data."""
    if isinstance(obj, Mapping):
        return {str(k): run_config_to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [run_config_to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _coerce_override(value: str, existing: Any) -> Any:
    """Convert a CLI string override to the type implied by ``existing``."""
    if isinstance(existing, bool):
        low = value.lower()
        if low in ("true", "1", "yes", "y"):
            return True
        if low in ("false", "0", "no", "n"):
            return False
    if value.lower() == "none":
        return None
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def _parse_overrides(unknown: Sequence[str]) -> Dict[str, str]:
    """Parse ``--KEY=VALUE`` / ``--KEY VALUE`` pairs into a dict of raw strings."""
    overrides: Dict[str, str] = {}
    i = 0
    while i < len(unknown):
        arg = unknown[i]
        if not arg.startswith("--"):
            raise SystemExit(f"unexpected positional argument: {arg!r}")
        token = arg[2:]
        if "=" in token:
            key, value = token.split("=", 1)
            i += 1
        else:
            key = token
            if i + 1 >= len(unknown) or unknown[i + 1].startswith("--"):
                raise SystemExit(f"missing value for --{key}")
            value = unknown[i + 1]
            i += 2
        overrides[key] = value
    return overrides


def load_config(argv: Optional[Sequence[str]] = None) -> types.ModuleType:
    """
    Load a Python config file via ``--config PATH`` and apply ``--KEY VALUE`` overrides.

    Any top-level UPPERCASE attribute of the loaded module is treated as a config
    field. Override values are parsed with ``ast.literal_eval`` (bools and ``None``
    handled separately), falling back to the raw string when that fails.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", required=True, help="Path to a .py config file.")
    parser.add_argument("-h", "--help", action="store_true")
    args, unknown = parser.parse_known_args(argv)
    if args.help:
        parser.print_help()
        sys.exit(0)

    config_path = Path(args.config).resolve()
    spec = importlib.util.spec_from_file_location("_chopgrad_run_config", config_path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"could not load config from {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    overrides = _parse_overrides(unknown)
    for key, raw in overrides.items():
        if not hasattr(module, key):
            print(f"[config]  WARNING: --{key} is not declared in {config_path}", flush=True)
        existing = getattr(module, key, None)
        setattr(module, key, _coerce_override(raw, existing))

    module._config_path = str(config_path)
    return module


def config_to_dict(cfg: types.ModuleType) -> Dict[str, Any]:
    """Return a dict of all uppercase, non-module attributes on ``cfg``."""
    out: Dict[str, Any] = {}
    for key in dir(cfg):
        if not key.isupper() or key.startswith("_"):
            continue
        value = getattr(cfg, key)
        if isinstance(value, types.ModuleType):
            continue
        out[key] = value
    return out


def require_set(cfg: types.ModuleType, keys: Iterable[str]) -> None:
    """Raise if any of ``keys`` is missing or ``None`` on ``cfg``."""
    missing = [k for k in keys if getattr(cfg, k, None) is None]
    if missing:
        config_path = getattr(cfg, "_config_path", "<config>")
        raise SystemExit(
            f"The following config keys must be set in {config_path} "
            f"or passed as --KEY VALUE on the command line: {missing}"
        )


class MetricLogger:
    """Thin wrapper that writes scalar metrics to stdout and optionally to
    TensorBoard or Weights & Biases.

    Always prints to stdout regardless of which backend is active.

    Args:
        backend: One of ``'stdout'``, ``'tensorboard'``, or ``'wandb'``.
        rank: Distributed rank; logging is a no-op on non-zero ranks.
        log_dir: Directory for TensorBoard event files (``'tensorboard'`` only).
        **wandb_kwargs: Forwarded verbatim to ``wandb.init`` (``'wandb'`` only).

    Example::

        logger = MetricLogger('tensorboard', rank=rank, log_dir='runs/exp1')
        logger.log('train', {'loss': 0.42, 'lr': 1e-5}, step=100)
        logger.print('[eval] running validation...')
        logger.log('eval', {'val_loss': 0.38}, step=100)
        logger.close()
    """

    def __init__(self, backend: str = 'stdout', rank: int = 0,
                 log_dir: str = None, **wandb_kwargs):
        self._rank = rank
        self._backend = backend
        self._tb_writer = None
        self._log_dir: Optional[str] = log_dir

        if rank != 0:
            return

        if backend == 'tensorboard':
            from torch.utils.tensorboard import SummaryWriter
            self._tb_writer = SummaryWriter(log_dir=log_dir)
        elif backend == 'wandb':
            import wandb
            wandb.init(**wandb_kwargs)
        elif backend != 'stdout':
            raise ValueError(
                f"Unknown backend {backend!r}. "
                "Choose 'stdout', 'tensorboard', or 'wandb'."
            )

    def log(self, tag: str, metrics: Dict[str, float], step: int):
        """
        Log a dict of scalar metrics.

        Always prints ``[tag] step=N  key=val  ...`` to stdout.
        Also writes ``tag/key`` scalars to TensorBoard / W&B when configured.
        """
        if self._rank != 0:
            return
        parts = '  '.join(f'{k}={v:.4f}' for k, v in metrics.items())
        print(f'[{tag}] step={step:6d}  {parts}', flush=True)
        if self._backend == 'tensorboard' and self._tb_writer is not None:
            for k, v in metrics.items():
                self._tb_writer.add_scalar(f'{tag}/{k}', v, step)
        elif self._backend == 'wandb':
            import wandb
            wandb.log({f'{tag}/{k}': v for k, v in metrics.items()}, step=step)

    def print(self, msg: str):
        """Print a plain status message to stdout (rank 0 only)."""
        if self._rank == 0:
            print(msg, flush=True)

    def log_config(self, config: Dict[str, Any]) -> None:
        """
        Record the full training run configuration.

        Prints JSON on stdout, writes ``run_config.json`` next to TensorBoard
        logs or under the W&B run directory, updates ``wandb.config``, and adds
        a text panel in TensorBoard.
        """
        if self._rank != 0:
            return
        safe = run_config_to_jsonable(config)
        blob = json.dumps(safe, indent=2, sort_keys=True)
        print(f'[config]\n{blob}\n', flush=True)

        if self._backend == 'wandb':
            import wandb

            wandb.config.update(safe, allow_val_change=True)
            run = wandb.run
            if run is not None and getattr(run, 'dir', None):
                cfg_path = Path(run.dir) / 'run_config.json'
                cfg_path.write_text(blob)
        elif self._backend == 'tensorboard' and self._tb_writer is not None:
            self._tb_writer.add_text('run_config', blob, 0)
            log_root = getattr(self._tb_writer, 'log_dir', None) or self._log_dir
            if log_root:
                cfg_path = Path(log_root) / 'run_config.json'
                cfg_path.parent.mkdir(parents=True, exist_ok=True)
                cfg_path.write_text(blob)

    def log_video(
        self,
        tag: str,
        frames: torch.Tensor,
        step: int,
        fps: int = 16,
        file_path: Union[str, Path, None] = None,
    ):
        """
        Log a decoded video to TensorBoard or W&B.

        ``frames`` must be ``(T, H, W, C)`` uint8 on CPU (same layout as
        ``torchvision.io.write_video``); used for TensorBoard.

        For Weights & Biases, the run uploads ``file_path`` (an existing mp4).
        Write the file first, then call this so W&B uses the encoded file
        instead of re-encoding raw frames.
        """
        if self._rank != 0:
            return
        if self._backend == 'tensorboard' and self._tb_writer is not None:
            # add_video expects (N, T, C, H, W) in [0, 1]
            v = frames.float().permute(0, 3, 1, 2) / 255.0
            v = v.unsqueeze(0)
            self._tb_writer.add_video(tag, v, step, fps=fps)
        elif self._backend == 'wandb':
            import wandb

            if file_path is None:
                print(
                    f'[{tag}] step={step:6d}  wandb: log_video skipped (file_path required)',
                    flush=True,
                )
            else:
                p = Path(file_path)
                if not p.is_file():
                    print(
                        f'[{tag}] step={step:6d}  wandb: video file missing: {p}',
                        flush=True,
                    )
                else:
                    wandb.log({tag: wandb.Video(str(p))}, step=step)
        elif file_path is not None:
            print(f'[{tag}] step={step:6d}  video saved to {file_path}', flush=True)

    def close(self):
        """Flush and close backend resources."""
        if self._rank != 0:
            return
        if self._tb_writer is not None:
            self._tb_writer.close()
        if self._backend == 'wandb':
            import wandb
            wandb.finish()


class LPIPS:
    """Callable LPIPS loss (VGG backbone) that lazily moves to the input device."""

    def __init__(self):
        self.lpips = lpips_module.LPIPS(net='vgg').eval()

    def __call__(self, pixel_output, pixel_target):
        self.lpips.to(pixel_output.device)
        return self.lpips(pixel_output, pixel_target).mean()


def init_distributed(ring_size, ulysses_size):
    """
    Initialize distributed training.

    When ``ring_size * ulysses_size == 1`` (pure data parallel), only
    ``torch.distributed`` is used and **xfuser is not imported**.

    When the product is greater than 1, xfuser is required for the SP process
    groups used by the training loop and SP transformers.
    """
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    sp_degree = ring_size * ulysses_size
    if sp_degree > 1:
        configure_sequence_parallel_backend(True)
        from xfuser.core.distributed import (
            get_sequence_parallel_rank,
            get_sequence_parallel_world_size,
            get_sp_group,
            init_distributed_environment,
            initialize_model_parallel,
        )

        init_distributed_environment(rank=rank, world_size=world_size)
        dp_degree = max(1, world_size // sp_degree)
        initialize_model_parallel(
            data_parallel_degree=dp_degree,
            sequence_parallel_degree=sp_degree,
            ring_degree=ring_size,
            ulysses_degree=ulysses_size,
        )
        sp_size = get_sequence_parallel_world_size()
        sp_rank = get_sequence_parallel_rank()
        sp_group = get_sp_group().device_group
    else:
        configure_sequence_parallel_backend(False)
        maybe_init_torch_process_group()
        sp_size, sp_rank, sp_group = 1, 0, None

    return device, world_size, rank, local_rank, sp_size, sp_rank, sp_group


def pad_to_world_size_multiple(world_size, generator, *files):
    """Pad each file list in ``files`` to a multiple of ``world_size`` by repeating random entries."""
    remainder = len(files[0]) % world_size
    num_to_add = (world_size - remainder) % world_size
    if num_to_add == 0:
        return list(files)
    add_indices = torch.randperm(len(files[0]), generator=generator)[:num_to_add]
    return [list(files[j]) + [files[j][i] for i in add_indices] for j in range(len(files))]


def _index_videos_by_basename(paths: Sequence[Path], role: str) -> Dict[str, Path]:
    """Map each file basename to its path; raise if the same basename appears twice under ``role``."""
    out: Dict[str, Path] = {}
    for p in paths:
        key = p.name
        if key in out:
            raise RuntimeError(
                f"Duplicate {role} basename {key!r}: {out[key]} and {p}. "
                "Basenames must be unique within each tree so pairing is unambiguous."
            )
        out[key] = p
    return out


def pair_train_or_eval_mp4s(input_root: Path, target_root: Path) -> tuple[list[Path], list[Path]]:
    """
    Pair ``input/*.mp4`` with ``target/*.mp4`` by **filename** (path ``.name``), not sort order.

    Every input file must have exactly one target with the same basename; every target must be
    consumed by some input (no orphan files on either side). Basenames must be unique within
    each directory tree (including under subdirectories).
    """
    input_files = sorted(input_root.rglob("*.mp4"))
    target_paths = sorted(target_root.rglob("*.mp4"))
    _index_videos_by_basename(input_files, "input")
    target_by_name = _index_videos_by_basename(target_paths, "target")

    paired_targets: list[Path] = []
    for inp in input_files:
        tgt = target_by_name.get(inp.name)
        if tgt is None:
            raise RuntimeError(
                f"No target mp4 with basename {inp.name!r} for input {inp}. "
                "Place a matching file in the target/ tree (same filename)."
            )
        paired_targets.append(tgt)

    used_target_paths = set(paired_targets)
    if len(used_target_paths) != len(target_by_name):
        unused = [p for p in target_paths if p not in used_target_paths]
        sample = ", ".join(str(p) for p in unused[:5])
        extra = f" (+{len(unused) - 5} more)" if len(unused) > 5 else ""
        raise RuntimeError(
            f"{len(unused)} target mp4(s) have no matching input basename (orphans). "
            f"Examples: {sample}{extra}"
        )

    return input_files, paired_targets


def training_hooks_after_step(
    global_step: int,
    last_val_loss: float,
    last_saved_step: int,
    cfg: types.ModuleType,
    *,
    rank: int,
    device: torch.device,
    vae: Any,
    transformer: Any,
    optimizer: torch.optim.Optimizer,
    preprocess: Callable,
    transformer_forward: Callable,
    chopgrad: Any,
    ckpt_manager: "CheckpointManager",
    metric_logger: MetricLogger,
    vis_dir: Optional[Path],
    eval_generator: torch.Generator,
    save_checkpoint: Callable[..., Any],
) -> Tuple[float, int]:
    """Run validation, visualization, and checkpointing after an optimizer step.

    Called after each ``optimizer.step()``, with ``global_step`` equal to the
    number of completed updates. Triggers eval when ``global_step`` is a
    multiple of ``EVAL_EVERY_STEPS`` and checkpointing when it is a multiple of
    ``CHECKPOINT_EVERY_STEPS``.

    Returns:
        ``(last_val_loss, last_saved_step)`` for the next iteration.
    """
    if global_step <= 0:
        return last_val_loss, last_saved_step

    ckpt_every = getattr(cfg, "CHECKPOINT_EVERY_STEPS", None)
    if ckpt_every is None or ckpt_every <= 0:
        raise SystemExit(
            "CHECKPOINT_EVERY_STEPS must be set to a positive integer in the config "
            "or via --CHECKPOINT_EVERY_STEPS"
        )

    val_loss = last_val_loss
    eval_every = getattr(cfg, "EVAL_EVERY_STEPS", None)
    if eval_every and eval_every > 0 and (global_step % eval_every == 0):
        val_loss, vis_latents, vis_input_latents, vis_target_pixels = do_eval(
            global_step,
            cfg.VAL_DIR,
            preprocess,
            transformer_forward,
            chopgrad,
            max_steps=cfg.MAX_VAL_STEPS,
            generator=eval_generator,
            logger=metric_logger,
        )
        if vis_latents is not None and rank == 0:
            with torch.no_grad():
                vis_pixels = vae.decode(vis_latents.to(device)).sample
                vis_input_pixels = vae.decode(vis_input_latents.to(device)).sample

            vis_frames = pixel_to_frames(vis_pixels)
            vis_input_frames = pixel_to_frames(vis_input_pixels)
            vis_target_frames = pixel_to_frames(vis_target_pixels)

            tag = f"step_{global_step:08d}"
            vis_path = str(vis_dir / f"vis_{tag}.mp4")
            vis_input_path = str(vis_dir / f"vis_input_{tag}.mp4")
            vis_target_path = str(vis_dir / f"vis_target_{tag}.mp4")
            torchvision.io.write_video(vis_path, vis_frames, fps=cfg.VIS_FPS)
            torchvision.io.write_video(vis_input_path, vis_input_frames, fps=cfg.VIS_FPS)
            torchvision.io.write_video(vis_target_path, vis_target_frames, fps=cfg.VIS_FPS)

            metric_logger.log_video(
                "eval/vis_video", vis_frames, step=global_step, fps=cfg.VIS_FPS, file_path=vis_path
            )
            metric_logger.log_video(
                "eval/vis_input_video",
                vis_input_frames,
                step=global_step,
                fps=cfg.VIS_FPS,
                file_path=vis_input_path,
            )
            metric_logger.log_video(
                "eval/vis_target_video",
                vis_target_frames,
                step=global_step,
                fps=cfg.VIS_FPS,
                file_path=vis_target_path,
            )

    new_saved = last_saved_step
    if global_step % ckpt_every == 0:
        ckpt_path = ckpt_manager.next_checkpoint_path(global_step)
        save_opt = getattr(cfg, "SAVE_OPTIMIZER", True)
        save_checkpoint(global_step, transformer, optimizer, ckpt_path, rank, save_optimizer=save_opt)
        if rank == 0:
            ckpt_manager.record(global_step, val_loss)
            metric_logger.print(f"[ckpt]  step={global_step:6d}  saved to {ckpt_path}")
        new_saved = global_step

    return val_loss, new_saved


def run_chopgrad_training_loop(
    cfg: types.ModuleType,
    *,
    train_dir: Union[str, Path],
    preprocess: Callable,
    transformer_forward: Callable,
    chopgrad: Any,
    optimizer: torch.optim.Optimizer,
    transformer: Any,
    vae: Any,
    device: torch.device,
    rank: int,
    generator: torch.Generator,
    eval_generator: torch.Generator,
    metric_logger: MetricLogger,
    ckpt_manager: "CheckpointManager",
    vis_dir: Optional[Path],
    save_checkpoint: Callable[..., Any],
) -> Tuple[int, float, int]:
    """Run the main chopgrad training loop until ``cfg.MAX_TRAIN_STEPS`` is reached.

    Shuffles the training file list, consumes every pair on this rank (SP
    unrolled), then reshuffles for the next epoch. Calls
    :func:`training_hooks_after_step` after each optimizer step for validation,
    visualization, and checkpointing.

    Returns:
        ``(global_step, last_val_loss, last_saved_step)``
    """
    world_size = dist.get_world_size()
    sp_world_size = get_sequence_parallel_world_size()
    sp_group = get_sp_device_group()
    train_root = Path(train_dir)
    _logger = metric_logger

    global_step = 0
    last_val_loss = float("inf")
    last_saved_step = -1
    max_train_steps = int(cfg.MAX_TRAIN_STEPS)
    t_step_start = time.time()

    while global_step < max_train_steps:
        if rank == 0:
            input_files, target_files = pair_train_or_eval_mp4s(
                train_root / "input", train_root / "target"
            )
            shuffle_indices = torch.randperm(len(input_files), generator=generator)
            input_files = [input_files[i] for i in shuffle_indices]
            target_files = [target_files[i] for i in shuffle_indices]
            input_files, target_files = pad_to_world_size_multiple(
                world_size, generator, input_files, target_files
            )
            broadcast_list = [input_files, target_files]
        else:
            broadcast_list = [None, None]

        dist.broadcast_object_list(broadcast_list, src=0)
        input_files, target_files = broadcast_list

        vids_per_rank = len(input_files) // world_size
        input_files = input_files[rank * vids_per_rank : (rank + 1) * vids_per_rank]
        target_files = target_files[rank * vids_per_rank : (rank + 1) * vids_per_rank]

        for input_file, target_file in zip(input_files, target_files):
            if global_step >= max_train_steps:
                break
            with torch.no_grad():
                my_latents_input, _, my_pixels_target = preprocess(input_file, target_file)
            for _sp_latent_source_rank in range(sp_world_size):
                if global_step >= max_train_steps:
                    break
                latents_input = my_latents_input.clone().contiguous()
                pixels_target = my_pixels_target.clone().contiguous()
                if sp_world_size > 1:
                    dist.broadcast(
                        latents_input, group_src=_sp_latent_source_rank, group=sp_group
                    )
                    dist.broadcast(
                        pixels_target, group_src=_sp_latent_source_rank, group=sp_group
                    )
                optimizer.zero_grad()
                transformer_out = transformer_forward(latents_input)
                loss = chopgrad(transformer_out, pixels_target)
                loss.backward()
                optimizer.step()
                step_time = time.time() - t_step_start
                _logger.log(
                    "train",
                    {"loss": loss.item(), "step_time_s": step_time},
                    step=global_step,
                )
                t_step_start = time.time()
                global_step += 1
                last_val_loss, last_saved_step = training_hooks_after_step(
                    global_step,
                    last_val_loss,
                    last_saved_step,
                    cfg,
                    rank=rank,
                    device=device,
                    vae=vae,
                    transformer=transformer,
                    optimizer=optimizer,
                    preprocess=preprocess,
                    transformer_forward=transformer_forward,
                    chopgrad=chopgrad,
                    ckpt_manager=ckpt_manager,
                    metric_logger=metric_logger,
                    vis_dir=vis_dir,
                    eval_generator=eval_generator,
                    save_checkpoint=save_checkpoint,
                )

    if global_step > 0 and global_step != last_saved_step:
        ckpt_path = ckpt_manager.next_checkpoint_path(global_step)
        save_opt = getattr(cfg, "SAVE_OPTIMIZER", True)
        save_checkpoint(
            global_step, transformer, optimizer, ckpt_path, rank, save_optimizer=save_opt
        )
        if rank == 0:
            ckpt_manager.record(global_step, last_val_loss)
            metric_logger.print(f"[ckpt]  step={global_step:6d}  saved to {ckpt_path} (final)")

    return global_step, last_val_loss, last_saved_step


def do_eval(start_step, eval_dir, preprocess_fn, forward_fn, chopgrad_loss_fn, max_steps=None, generator=None, logger=None):
    """Run the evaluation loop and return averaged validation loss and visualization tensors.

    Args:
        start_step: Training step at which evaluation is triggered (used for logging).
        eval_dir: Root directory with ``input/`` and ``target/`` subdirectories.
        preprocess_fn: Callable ``(input_path, target_path) -> (input_latents, _, pixel_target)``.
        forward_fn: Callable ``(input_latents) -> transformer_output_latents``.
        chopgrad_loss_fn: Callable ``(latents, pixel_target) -> scalar_loss``.
        max_steps: Maximum number of eval samples; ``None`` uses the full eval set.
        generator: Optional ``torch.Generator`` for reproducible shuffling.
        logger: Optional :class:`MetricLogger`; a stdout logger is used if ``None``.

    Returns:
        ``(avg_loss, vis_latents, vis_input_latents, vis_target_pixels)`` where the
        ``vis_*`` tensors are from the first eval sample (CPU), or ``None`` if no
        samples were processed.
    """
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    sp_world_size = get_sequence_parallel_world_size()
    sp_group = get_sp_device_group()
    eval_dir = Path(eval_dir)

    if rank == 0:
        input_files, target_files = pair_train_or_eval_mp4s(
            eval_dir / "input", eval_dir / "target"
        )
        shuffle_indices = torch.randperm(len(input_files), generator=generator)
        input_files = [input_files[i] for i in shuffle_indices]
        target_files = [target_files[i] for i in shuffle_indices]
        input_files, target_files = pad_to_world_size_multiple(world_size, generator, input_files, target_files)
        broadcast_list = [input_files, target_files]
    else:
        broadcast_list = [None, None]

    dist.broadcast_object_list(broadcast_list, src=0)
    input_files, target_files = broadcast_list

    vids_per_rank = len(input_files) // world_size
    input_files = input_files[rank * vids_per_rank:(rank + 1) * vids_per_rank]
    target_files = target_files[rank * vids_per_rank:(rank + 1) * vids_per_rank]

    _logger = logger or MetricLogger(backend='stdout', rank=rank)

    total_loss = 0.0
    num_steps = 0
    vis_latents = None
    vis_input_latents = None
    vis_target_pixels = None

    _logger.print(f"[eval]  step={start_step:6d}  running validation...")

    for input_file, target_file in zip(input_files, target_files):
        if (max_steps is not None) and (num_steps >= max_steps):
            break
        with torch.no_grad():
            my_latents_input, _, my_pixels_target = preprocess_fn(input_file, target_file)
        for sp_latent_source_rank in range(sp_world_size):
            if (max_steps is not None) and (num_steps >= max_steps):
                break
            latents_input = my_latents_input.clone().contiguous()
            pixels_target = my_pixels_target.clone().contiguous()
            if sp_world_size > 1:
                dist.broadcast(latents_input, group_src=sp_latent_source_rank, group=sp_group)
                dist.broadcast(pixels_target, group_src=sp_latent_source_rank, group=sp_group)
            with torch.no_grad():
                transformer_out = forward_fn(latents_input)
                loss = chopgrad_loss_fn(transformer_out, pixels_target)
            total_loss += loss.item()
            # Per-sample detail goes to stdout only (not useful as a time-series
            # in tensorboard/wandb since step is always start_step).
            _logger.print(f"[eval]  step={start_step:6d}  val_step={num_steps:3d}  loss={loss.item():.4f}")
            if vis_latents is None:
                vis_latents = transformer_out.detach().cpu()
                vis_input_latents = latents_input.detach().cpu()
                vis_target_pixels = pixels_target.detach().cpu()
            num_steps += 1

    loss_tensor = torch.tensor(
        total_loss / max(num_steps, 1), dtype=torch.float32,
        device=torch.cuda.current_device()
    )
    dist.all_reduce(loss_tensor)
    loss_tensor /= world_size
    avg_loss = loss_tensor.item()
    # Log the averaged val loss — this is the one worth tracking over time.
    _logger.log('eval', {'val_loss': avg_loss}, step=start_step)
    return avg_loss, vis_latents, vis_input_latents, vis_target_pixels


def make_vis_dir(rank: int, root: Optional[Union[str, Path]] = None) -> Optional[Path]:
    """Return a directory for visualization videos (rank 0 only).

    ``root`` overrides the default; otherwise a fresh ``tempfile`` directory is
    created so vis videos never land in the current working directory.
    """
    if rank != 0:
        return None
    if root is None:
        path = Path(tempfile.mkdtemp(prefix='chopgrad_vis_'))
    else:
        path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path


def pixel_to_frames(pixel_tensor: torch.Tensor) -> torch.Tensor:
    """Convert a ``(B, 3, T, H, W)`` decoded-pixel tensor to ``(T, H, W, 3)`` uint8 CPU frames."""
    p = (pixel_tensor.float().clamp(-1, 1) + 1) / 2 * 255
    return p[0].permute(1, 2, 3, 0).byte().cpu()


def run_inference(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    preprocess_fn: Callable,
    forward_fn: Callable,
    vae,
    device: torch.device,
    vis_fps: int = 16,
    max_videos: Optional[int] = None,
    logger: Optional['MetricLogger'] = None,
):
    """
    Run a trained transformer over a directory of input videos and save mp4s.

    The directory layout matches the training pipeline:

        input_dir/
          input/   *.mp4

    Writes model predictions only: ``output_dir/<name>_pred.mp4``.

    ``preprocess_fn`` is called with a single ``Path`` to an input mp4 and must
    return input latents as a ``torch.Tensor``.

    Videos are **sharded across ranks** (same padding scheme as before).  Under
    FSDP every rank must still enter ``forward_fn`` each step: ranks assigned a
    padding slot (``input_file is None``) run a **zero latent** with the same
    shape/dtype as a real batch.  Rank 0 probes one real file once and broadcasts
    ``(shape, dtype)`` so dummy tensors match without extra disk reads on other
    ranks.

    When sequence parallelism is enabled the prediction matches within each SP
    group, so only the lowest-ranked rank in each group writes disk outputs.
    """
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    sp_world_size = get_sequence_parallel_world_size()
    sp_group = get_sp_device_group()
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        input_files = sorted((input_dir / 'input').rglob('*.mp4'))
        if max_videos is not None:
            input_files = input_files[:max_videos]
        if len(input_files) % world_size != 0:
            pad = world_size - (len(input_files) % world_size)
            input_files.extend([None] * pad)
        broadcast_list = [input_files]
    else:
        broadcast_list = [None]

    dist.broadcast_object_list(broadcast_list, src=0)
    input_files = broadcast_list[0]

    probe = [None]
    if rank == 0:
        for inp in input_files:
            if inp is not None:
                ref_latents = preprocess_fn(inp)
                probe[0] = (tuple(ref_latents.shape), ref_latents.dtype)
                break
    dist.broadcast_object_list(probe, src=0)
    latent_template: Optional[Tuple[Tuple[int, ...], torch.dtype]] = probe[0]

    vids_per_rank = len(input_files) // world_size
    input_files = input_files[rank * vids_per_rank : (rank + 1) * vids_per_rank]

    _logger = logger or MetricLogger(backend='stdout', rank=rank)
    sp_writer = (rank % sp_world_size == 0) if sp_world_size > 1 else True

    global_num_videos = 0
    for input_file in input_files:
        if max_videos is not None and global_num_videos == max_videos:
            return
        with torch.no_grad():
            if input_file is not None:
                my_latents_input = preprocess_fn(input_file)
            else:
                if latent_template is None:
                    raise RuntimeError(
                        "inference: padded rank slot but no latent template "
                        "(empty input list?); this should not happen."
                    )
                shape, dtype = latent_template
                my_latents_input = torch.zeros(shape, dtype=dtype, device=device)

        for _sp_latent_source_rank in range(sp_world_size):
            if max_videos is not None and global_num_videos >= max_videos:
                break
            latents_input = my_latents_input.clone().contiguous()
            if sp_world_size > 1:
                dist.broadcast(
                    latents_input, group_src=_sp_latent_source_rank, group=sp_group
                )

            with torch.no_grad():
                transformer_out = forward_fn(latents_input)
                global_num_videos += 1
                if sp_writer and latents_input.sum() != 0:
                    pred_pixels = vae.decode(transformer_out.to(device)).sample
                    pred_frames = pixel_to_frames(pred_pixels)

                    stem = Path(input_file).stem
                    pred_path = output_dir / f"{stem}_pred.mp4"
                    torchvision.io.write_video(str(pred_path), pred_frames, fps=vis_fps)
                    _logger.print(f"[infer] rank={rank}  wrote {pred_path.name}")

    dist.barrier()
    if rank == 0:
        _logger.print(f"[infer] done. outputs under {output_dir}")


class CheckpointManager:
    """Tracks a rolling window of checkpoints, never deleting the best one by val loss."""

    def __init__(self, checkpoint_dir, max_to_keep=3):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.max_to_keep = max(max_to_keep, 2)
        self.checkpoints = []  # list of dicts: {step, val_loss, path}
        self.best_loss = float('inf')
        self.best_path = None
        self._meta_path = self.checkpoint_dir / 'checkpoint_meta.json'
        if self._meta_path.exists():
            self._load_meta()

    def _load_meta(self):
        with open(self._meta_path) as f:
            data = json.load(f)
        self.checkpoints = data['checkpoints']
        self.best_loss = data['best_loss']
        self.best_path = data['best_path']

    def _save_meta(self):
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        with open(self._meta_path, 'w') as f:
            json.dump({
                'checkpoints': self.checkpoints,
                'best_loss': self.best_loss,
                'best_path': self.best_path,
            }, f, indent=2)

    def next_checkpoint_path(self, step):
        return str(self.checkpoint_dir / f'step_{step:06d}')

    def record(self, step, val_loss):
        """Call after saving a checkpoint to update tracking state and trigger cleanup."""
        path = self.next_checkpoint_path(step)
        self.checkpoints.append({'step': step, 'val_loss': val_loss, 'path': path})
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_path = path
        self._cleanup()
        self._save_meta()

    def _cleanup(self):
        if len(self.checkpoints) <= self.max_to_keep:
            return
        candidates = self.checkpoints[:-self.max_to_keep]
        surviving_old = []
        for entry in candidates:
            if entry['path'] == self.best_path:
                surviving_old.append(entry)
            else:
                p = Path(entry['path'])
                if p.exists():
                    shutil.rmtree(p)
        self.checkpoints = surviving_old + self.checkpoints[-self.max_to_keep:]


# ---------------------------------------------------------------------------
# Chopgrad truncation-distance diagnostics (used by ``chopgrad/wan.py`` and
# ``chopgrad/cogvideox.py`` when run as modules)
# ---------------------------------------------------------------------------


def sweep_truncation_chopgrad_bias(device, depths, z_ref, pixel_target, grad_exact, impl_factory):
    """
    For each truncation distance ``d`` in ``depths``, build ``impl_factory(d)``,
    run chopgrad, and record L2 error and cosine distance to ``grad_exact``.

    ``impl_factory`` must return an implementation whose ``__call__`` matches
    ``(loss, grad)`` with grad w.r.t. latents, same convention as ``grad_exact``.
    """
    import torch
    import torch.nn.functional as F

    errors = []
    cosine_dists = []
    dev = str(device)
    for d in depths:
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()
        impl = impl_factory(d)
        _, grad_d = impl(z_ref.clone(), pixel_target)
        error = (grad_d - grad_exact).norm().item()
        cos_sim = F.cosine_similarity(
            grad_d.flatten().unsqueeze(0),
            grad_exact.flatten().unsqueeze(0),
        ).item()
        errors.append(error)
        cosine_dists.append(1.0 - cos_sim)
        print(f"  depth={d:2d}  |error|={error:.4f}  cos_dist={1.0 - cos_sim:.4f}")
    return errors, cosine_dists


def save_chopgrad_truncation_bias_plot(depths, errors, cosine_dists, suptitle, out_path, dpi=150):
    """Two-panel figure: L2 gradient error and cosine distance vs truncation depth."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(depths, errors, "o-", color="tab:blue", linewidth=2, markersize=6)
    ax1.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax1.set_xlabel("Truncation distance")
    ax1.set_ylabel(r"$\|\hat{g} - g\|_2$")
    ax1.set_title("Gradient error magnitude")
    ax1.grid(True, alpha=0.4)

    ax2.plot(depths, cosine_dists, "s-", color="tab:orange", linewidth=2, markersize=6)
    ax2.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax2.set_xlabel("Truncation distance")
    ax2.set_ylabel(r"$1 - \cos(\hat{g},\, g)$")
    ax2.set_title("Gradient cosine distance")
    ax2.set_ylim(bottom=0)
    ax2.grid(True, alpha=0.4)

    plt.suptitle(suptitle, fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()
    print(f"Saved {out_path}")
