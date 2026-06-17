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
Train and infer every ``configs/*.py`` entry using the existing ``examples/train_*.py``
and ``examples/inference_*.py`` scripts under ``torchrun``.

Compared to ``smoke_train_infer_all_configs.py``, this driver **overrides** step
count and checkpoint cadence (see below); other hyperparameters still come from
each config unless you pass CLI overrides. Pass ``--smoke`` for a short default
run length.

Behaviour
---------
- **GPUs:** ``torchrun --standalone --nproc_per_node=8`` by default so eight A100s
  stay busy; each shipped config uses ``RING_SIZE * ULYSSES_SIZE`` that divides 8.
- **Resume / skip:** Skips training if ``<artifacts>/<config_stem>/checkpoints/step_*/transformer.pt``
  already exists. Skips inference if a done marker is present **or** any ``*_pred.mp4``
  exists under the per-config inference directory (previous successful output).
- **Fault isolation:** A failed train or infer is logged; the driver continues with
  the remaining configs and exits non-zero at the end if anything failed.
- **Metrics:** Training uses ``LOG_BACKEND=wandb`` by default (override with
  ``--log-backend`` or ``--no-log-backend-override``). Console output still streams
  from subprocesses; inference scripts keep ``MetricLogger(..., backend='stdout')``.
- **Steps / checkpoints:** By default ``MAX_TRAIN_STEPS=400`` and
  ``CHECKPOINT_EVERY_STEPS`` is set to the same value so disk checkpoints are
  written once per run (at the final step, plus the training loop's final flush if
  needed). With ``--smoke``, the default length is 6 steps unless you pass
  ``--max-train-steps``.

Example (repo root)::

    python examples/train_infer_all_configs.py \\
        --train-dir /data/train --val-dir /data/val \\
        --artifacts-dir /scratch/chopgrad_all_configs

Smoke (few steps; still one checkpoint at the end of that short run)::

    python examples/train_infer_all_configs.py ... --smoke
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
_DONE_MARKER = ".chopgrad_train_infer_all_ok"
# Also honor the smoke driver's marker so one artifacts tree works for both drivers.
_SMOKE_INFER_MARKER = ".chopgrad_smoke_infer_ok"


@dataclass(frozen=True)
class Job:
    config_name: str
    train_script: str
    infer_script: str


def _discover_jobs(repo: Path) -> List[Job]:
    """Ordered list; unknown ``configs/*.py`` files are appended alphabetically."""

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
            print(f"[train_infer_all]  skipping config {stem}.py: {e}", flush=True)
    return out


def _load_sp_degree(config_path: Path) -> int:
    spec = importlib.util.spec_from_file_location("_chopgrad_cfg_probe", config_path)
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
    return infer_out / _DONE_MARKER


def _infer_already_complete(infer_out: Path) -> bool:
    """True if a prior run (this driver, smoke driver, or raw outputs) finished here."""
    if not infer_out.is_dir():
        return False
    if _infer_done_marker(infer_out).is_file():
        return True
    if (infer_out / _SMOKE_INFER_MARKER).is_file():
        return True
    if any(infer_out.glob("*_pred.mp4")):
        return True
    return False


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
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Short default run (6 train steps, eval disabled) unless --max-train-steps is set",
    )
    parser.add_argument(
        "--max-train-steps",
        type=int,
        default=None,
        help="MAX_TRAIN_STEPS (default: 400, or 6 when --smoke is set without an explicit value here)",
    )
    parser.add_argument(
        "--checkpoint-every-steps",
        type=int,
        default=None,
        help="CHECKPOINT_EVERY_STEPS (default: same as max train steps = one checkpoint at end of run)",
    )
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        default=0,
        help="With --smoke: EVAL_EVERY_STEPS (default: 0). Ignored without --smoke (config controls eval).",
    )
    parser.add_argument("--inference-max-videos", type=int, default=1, help="Cap passed to inference (default: 1)")
    parser.add_argument(
        "--log-backend",
        type=str,
        default="wandb",
        help="Training LOG_BACKEND override (default: wandb)",
    )
    parser.add_argument(
        "--no-log-backend-override",
        action="store_true",
        help="Do not pass --LOG_BACKEND; use each config file's LOG_BACKEND as-is",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands only")
    parser.add_argument("--skip-train", action="store_true", help="Only run inference stages")
    parser.add_argument("--skip-infer", action="store_true", help="Only run training stages")
    parser.add_argument("--force-train", action="store_true", help="Run training even if a checkpoint already exists")
    parser.add_argument("--force-infer", action="store_true", help="Run inference even if prior outputs/markers exist")
    args = parser.parse_args()

    if args.max_train_steps is None:
        args.max_train_steps = 6 if args.smoke else 400
    if args.checkpoint_every_steps is None:
        args.checkpoint_every_steps = args.max_train_steps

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
            and _infer_already_complete(infer_out)
            and not args.skip_infer
        )

        common_train: List[str] = [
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
        ]
        if args.smoke:
            common_train.extend(["--EVAL_EVERY_STEPS", str(args.eval_every_steps)])
        if not args.no_log_backend_override:
            common_train.extend(["--LOG_BACKEND", str(args.log_backend)])

        if not args.skip_train and not skip_train:
            train_cmd: List[str] = [
                torchrun or "torchrun",
                "--standalone",
                f"--nproc_per_node={nproc}",
                str(train_py),
                "--config",
                str(cfg_path),
                *common_train,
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
            print(f"{stem}: SKIP inference (existing outputs or marker under {infer_out})", flush=True)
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
        if args.dry_run:
            print("[dry-run] would run:", " ".join(infer_cmd), flush=True)
        else:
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
