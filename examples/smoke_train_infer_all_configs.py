#!/usr/bin/env python3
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

"""
Run every shipped training config for a short smoke, then matching inference,
using the existing ``train_*.py`` / ``inference_*.py`` entry points under ``torchrun``.

Features
--------
- Skips training if ``<artifacts>/<config_stem>/checkpoints/step_*/transformer.pt`` already exists.
- Skips inference if ``<artifacts>/<config_stem>/inference/.chopgrad_smoke_infer_ok`` exists.
- Continues to the next config after a failure (non-zero exit) and prints a summary at the end.
- Discovers every ``configs/*.py`` with a known prefix (``wan`` / ``cogvideox`` /
  ``ltx`` / ``ltx23``). Preferred run order is low-res first, then high-res; any new
  matching config is appended after the built-in order.

Typical usage (from repo root, with torch + diffusers + examples extras installed)::

    python examples/smoke_train_infer_all_configs.py \\
        --train-dir /data/train --val-dir /data/val \\
        --artifacts-dir /scratch/chopgrad_smoke

Each job uses ``torchrun --standalone --nproc_per_node=8`` so all eight A100s stay
busy for that job (every shipped config divides ``RING_SIZE * ULYSSES_SIZE`` into 8).

Override process count only if your machine differs::

    python examples/smoke_train_infer_all_configs.py ... --nproc-per-node 4
    # (will fail for configs with ``ULYSSES_SIZE == 8`` unless you use 8 ranks.)
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAIN_INFER_MARKER = ".chopgrad_smoke_infer_ok"


@dataclass(frozen=True)
class Job:
    config_name: str  # e.g. wan_lowres.py
    train_script: str
    infer_script: str


def _discover_jobs(repo: Path) -> List[Job]:
    """Ordered smoke list; unknown ``configs/*.py`` files are appended alphabetically."""

    def pair(cfg_stem: str) -> Job:
        name = f"{cfg_stem}.py"
        if cfg_stem.startswith("ltx23"):
            return Job(name, "train_ltx23.py", "inference_ltx23.py")
        if cfg_stem.startswith("ltx"):
            return Job(name, "train_ltx.py", "inference_ltx.py")
        if cfg_stem.startswith("cogvideox"):
            return Job(name, "train_cogvideox.py", "inference_cogvideox.py")
        if cfg_stem.startswith("wan"):
            return Job(name, "train_wan.py", "inference_wan.py")
        raise ValueError(f"no train/infer script mapping for config stem {cfg_stem!r}")

    preferred = [
        "wan_lowres",
        "wan_1.3b_lowres",
        "cogvideox_2b_lowres",
        "cogvideox_5b_lowres",
        "ltx_lowres",
        "ltx23_lowres",
        "wan_highres",
        "wan_1.3b_highres",
        "cogvideox_2b_highres",
        "cogvideox_5b_highres",
        "ltx_highres",
        "ltx23_highres",
    ]
    rank = {s: i for i, s in enumerate(preferred)}
    cfg_dir = repo / "configs"
    stems = sorted({p.stem for p in cfg_dir.glob("*.py")})
    stems.sort(key=lambda s: (rank.get(s, 10_000), s))
    out: List[Job] = []
    for stem in stems:
        try:
            out.append(pair(stem))
        except ValueError as e:
            print(f"[smoke]  skipping config {stem}.py: {e}", flush=True)
    return out


def _load_sp_degree(config_path: Path) -> int:
    spec = importlib.util.spec_from_file_location("_smoke_cfg_probe", config_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {config_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return int(mod.RING_SIZE) * int(mod.ULYSSES_SIZE)


def _find_latest_checkpoint_step_dir(checkpoint_root: Path) -> Optional[Path]:
    best: Optional[Tuple[int, Path]] = None
    if not checkpoint_root.is_dir():
        return None
    for child in checkpoint_root.iterdir():
        if not child.is_dir() or not child.name.startswith("step_"):
            continue
        try:
            step = int(child.name.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if (child / "transformer.pt").exists():
            if best is None or step > best[0]:
                best = (step, child)
    return best[1] if best else None


def _infer_done_marker(infer_out: Path) -> Path:
    return infer_out / _TRAIN_INFER_MARKER


def _run(
    cmd: Sequence[str],
    cwd: Path,
    log_file: Optional[Path],
    env: dict,
) -> int:
    print("\n" + "=" * 100, flush=True)
    print(" ", " ".join(cmd), flush=True)
    print("=" * 100 + "\n", flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "ab") as lf:
            lf.write(b"\n\n$ " + " ".join(cmd).encode("utf-8", errors="replace") + b"\n")
            p = subprocess.Popen(
                list(cmd),
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            assert p.stdout is not None
            for line in p.stdout:
                lf.write(line)
                sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
            return p.wait()
    return subprocess.call(list(cmd), cwd=str(cwd), env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", type=Path, default=_REPO_ROOT, help="ChopGrad repo root (default: parent of examples/)")
    parser.add_argument("--train-dir", type=Path, required=True, help="Training data root with input/ and target/")
    parser.add_argument("--val-dir", type=Path, required=True, help="Validation data root with input/ and target/")
    parser.add_argument("--artifacts-dir", type=Path, required=True, help="Per-config checkpoints + logs + inference outputs")
    parser.add_argument("--nproc-per-node", type=int, default=8, help="torchrun local world size (default: 8 A100s)")
    parser.add_argument("--max-train-steps", type=int, default=6, help="Override MAX_TRAIN_STEPS for a short smoke")
    parser.add_argument(
        "--checkpoint-every-steps",
        type=int,
        default=3,
        help="Override CHECKPOINT_EVERY_STEPS so a checkpoint is written during the smoke",
    )
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        default=0,
        help="Override EVAL_EVERY_STEPS (0 disables eval/vis during smoke)",
    )
    parser.add_argument("--inference-max-videos", type=int, default=1, help="Cap inference workload")
    parser.add_argument(
        "--log-backend",
        type=str,
        default="stdout",
        help="Override LOG_BACKEND for training (default: stdout to avoid W&B)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands only")
    parser.add_argument("--skip-train", action="store_true", help="Only run inference stages")
    parser.add_argument("--skip-infer", action="store_true", help="Only run training stages")
    parser.add_argument("--force-train", action="store_true", help="Run training even if a checkpoint already exists")
    parser.add_argument("--force-infer", action="store_true", help="Run inference even if the done marker exists")
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    train_dir = args.train_dir.resolve()
    val_dir = args.val_dir.resolve()
    art = args.artifacts_dir.resolve()

    if not train_dir.is_dir():
        raise SystemExit(f"--train-dir is not a directory: {train_dir}")
    if not val_dir.is_dir():
        raise SystemExit(f"--val-dir is not a directory: {val_dir}")

    torchrun = shutil.which("torchrun")
    if not torchrun and not args.dry_run:
        raise SystemExit("torchrun not found on PATH; ensure PyTorch is installed.")

    jobs = _discover_jobs(repo)
    failures: List[str] = []

    child_env = os.environ.copy()
    child_env.setdefault("PYTHONUNBUFFERED", "1")

    art.mkdir(parents=True, exist_ok=True)

    for job in jobs:
        cfg_path = repo / "configs" / job.config_name
        if not cfg_path.is_file():
            msg = f"MISSING CONFIG {cfg_path}"
            print(msg, flush=True)
            failures.append(msg)
            continue

        stem = cfg_path.stem
        job_root = art / stem
        ckpt_dir = job_root / "checkpoints"
        log_dir = job_root / "logs"
        infer_out = job_root / "inference"

        try:
            sp_degree = _load_sp_degree(cfg_path)
        except Exception as e:
            msg = f"{stem}: failed to read config ({e})"
            print(msg, flush=True)
            failures.append(msg)
            continue

        nproc = args.nproc_per_node
        if nproc < sp_degree or nproc % sp_degree != 0:
            msg = (
                f"{stem}: --nproc-per-node={nproc} is incompatible with "
                f"RING*ULYSSES={sp_degree} (need nproc >= sp and nproc % sp == 0)."
            )
            print(msg, flush=True)
            failures.append(msg)
            continue

        train_py = repo / "examples" / job.train_script
        infer_py = repo / "examples" / job.infer_script
        if not train_py.is_file() or not infer_py.is_file():
            msg = f"{stem}: missing script {train_py} or {infer_py}"
            print(msg, flush=True)
            failures.append(msg)
            continue

        latest_ckpt = _find_latest_checkpoint_step_dir(ckpt_dir)
        skip_train = (
            not args.force_train
            and latest_ckpt is not None
            and not args.skip_train
        )
        skip_infer = (
            not args.force_infer
            and _infer_done_marker(infer_out).is_file()
            and not args.skip_infer
        )

        common_train_overrides: List[str] = [
            "--TRAIN_DIR",
            str(train_dir),
            "--VAL_DIR",
            str(val_dir),
            "--CHECKPOINT_DIR",
            str(ckpt_dir),
            "--LOG_DIR",
            str(log_dir),
            "--MAX_TRAIN_STEPS",
            str(args.max_train_steps),
            "--CHECKPOINT_EVERY_STEPS",
            str(args.checkpoint_every_steps),
            "--EVAL_EVERY_STEPS",
            str(args.eval_every_steps),
            "--LOG_BACKEND",
            str(args.log_backend),
        ]

        if not args.skip_train and not skip_train:
            train_cmd: List[str] = [
                torchrun or "torchrun",
                "--standalone",
                f"--nproc_per_node={nproc}",
                str(train_py),
                "--config",
                str(cfg_path),
                *common_train_overrides,
            ]
            tlog = job_root / "train_subprocess.log"
            if args.dry_run:
                print("[dry-run] would run:", " ".join(train_cmd), flush=True)
            else:
                rc = _run(train_cmd, cwd=repo, log_file=tlog, env=child_env)
                if rc != 0:
                    msg = f"{stem}: TRAIN failed (exit {rc})"
                    print(msg, flush=True)
                    failures.append(msg)
                    latest_ckpt = _find_latest_checkpoint_step_dir(ckpt_dir)
                    if latest_ckpt is None:
                        print(f"  {stem}: no checkpoint; skipping inference.", flush=True)
                        continue
                else:
                    latest_ckpt = _find_latest_checkpoint_step_dir(ckpt_dir)
        elif skip_train:
            print(f"{stem}: SKIP train (checkpoint exists: {latest_ckpt})", flush=True)
        else:
            print(f"{stem}: SKIP train (--skip-train)", flush=True)
            latest_ckpt = _find_latest_checkpoint_step_dir(ckpt_dir)

        if args.skip_infer:
            print(f"{stem}: SKIP infer (--skip-infer)", flush=True)
            continue

        if skip_infer:
            print(f"{stem}: SKIP inference (marker {_infer_done_marker(infer_out)})", flush=True)
            continue

        if args.dry_run:
            resume_ph = latest_ckpt if latest_ckpt is not None else (ckpt_dir / f"step_{args.max_train_steps:06d}")
            infer_cmd_dr: List[str] = [
                torchrun or "torchrun",
                "--standalone",
                f"--nproc_per_node={nproc}",
                str(infer_py),
                "--config",
                str(cfg_path),
                "--RESUME_CHECKPOINT",
                str(resume_ph),
                "--INFERENCE_INPUT_DIR",
                str(val_dir),
                "--INFERENCE_OUTPUT_DIR",
                str(infer_out),
                "--INFERENCE_MAX_VIDEOS",
                str(args.inference_max_videos),
            ]
            print("[dry-run] would run:", " ".join(infer_cmd_dr), flush=True)
            continue

        if latest_ckpt is None:
            latest_ckpt = _find_latest_checkpoint_step_dir(ckpt_dir)
        if latest_ckpt is None:
            msg = f"{stem}: no checkpoint available; cannot run inference"
            print(msg, flush=True)
            failures.append(msg)
            continue

        infer_cmd: List[str] = [
            torchrun or "torchrun",
            "--standalone",
            f"--nproc_per_node={nproc}",
            str(infer_py),
            "--config",
            str(cfg_path),
            "--RESUME_CHECKPOINT",
            str(latest_ckpt),
            "--INFERENCE_INPUT_DIR",
            str(val_dir),
            "--INFERENCE_OUTPUT_DIR",
            str(infer_out),
            "--INFERENCE_MAX_VIDEOS",
            str(args.inference_max_videos),
        ]
        ilog = job_root / "infer_subprocess.log"
        infer_out.mkdir(parents=True, exist_ok=True)
        rc = _run(infer_cmd, cwd=repo, log_file=ilog, env=child_env)
        if rc != 0:
            msg = f"{stem}: INFER failed (exit {rc})"
            print(msg, flush=True)
            failures.append(msg)
        else:
            _infer_done_marker(infer_out).write_text(
                f"ok {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n",
                encoding="utf-8",
            )
            print(f"{stem}: inference OK; wrote {_infer_done_marker(infer_out)}", flush=True)

    print("\n" + "#" * 100, flush=True)
    if failures:
        print(f"Completed with {len(failures)} failure(s):", flush=True)
        for f in failures:
            print(f"  - {f}", flush=True)
        sys.exit(1)
    print("All jobs finished without recorded failures.", flush=True)


if __name__ == "__main__":
    main()
