# ChopGrad

**ChopGrad: Pixel-Wise Losses for Latent Video Diffusion via Truncated Backpropagation**

Dmitriy Rivkin, Parker Ewen, Lili Gao, Julian Ost, Stefanie Walz, Rasika Kangutkar, Mario Bijelic, Felix Heide

- 🌐 [Project page](https://princeton-computational-imaging.github.io/ChopGrad/)
- 📄 [Paper (PDF)](https://princeton-computational-imaging.github.io/ChopGrad/chopgrad.pdf)
- 📚 [arXiv:2603.17812](https://arxiv.org/abs/2603.17812)

---

ChopGrad makes pixel-wise losses tractable for latent video diffusion training by truncating backpropagation through the VAE decoder's recurrent cache, reducing activation memory from linear in video length to constant. This repo contains the standalone `chopgrad` package together with reference training and inference pipelines for Wan 2.1 (1.3B and 14B), CogVideoX-2B and -5B, LTX-Video, and LTX-2.3 — with sequence parallelism for the longer / higher-resolution regimes.

![Truncated backpropagation with ChopGrad](assets/network_diagram.png)

*Truncated backpropagation with ChopGrad. The video decoder processes latent embeddings group by group, appending a cache of decoded features from the previous group at each layer to maintain temporal context. During training, this recurrent structure causes activation accumulation across all prior groups, making pixel-wise losses prohibitively expensive. ChopGrad limits gradient flow to a fixed number of previous frame groups, breaking the recursive loop while preserving training signal.*

## Repository layout

```
pyproject.toml                 Package metadata and dependencies (pip install).
chopgrad/                       The ChopGrad package itself (this directory is all that the wheel installs).
  __init__.py                   exports ChopGrad, BaseChopgradImpl, ...
  chopgrad_public.py            Top-level ChopGrad(vae, loss_fn, ...) module.
  wan.py, cogvideox.py, ltx.py  Per-model backend implementations.
models/                         Sequence-parallel transformer wrappers (xfuser-backed).
  wan.py, wan_sp.py             VAE+transformer FSDP loaders (plain and SP variants).
  cogvideox.py, cogvideox_sp.py
  ltx.py,  ltx_sp.py
  ltx23.py, ltx23_sp.py, ltx23_meta.py
configs/                        Self-contained Python config files for the example loops.
  wan_lowres.py / wan_highres.py (Wan 2.1 14B)
  wan_1.3b_lowres.py / wan_1.3b_highres.py (Wan 2.1 1.3B)
  cogvideox_2b_lowres.py / cogvideox_2b_highres.py
  cogvideox_5b_lowres.py / cogvideox_5b_highres.py
  ltx_lowres.py / ltx_highres.py
  ltx23_lowres.py / ltx23_highres.py
examples/
  common.py                     Shared training loop (``run_chopgrad_training_loop``), eval, inference helpers, config loader.
  download_and_prepare_example_dataset.py
                                Downloads the SDSD dataset and lays it out for training.
  train_{wan,cogvideox,ltx,ltx23}.py        Training loops.
  inference_{wan,cogvideox,ltx,ltx23}.py    Inference scripts (same configs as training).
  smoke_train_infer_all_configs.py          Short train+infer over all shipped configs (optional).
```

The library at `chopgrad/` is independent of `models/` and `examples/`. The example loops show one way to wire ChopGrad into a real fine-tuning pipeline; you can pull `ChopGrad` into your own training code with no other dependencies on this repo.

## Installation

### Installing the package

The wheel installs **only** the `chopgrad` Python package. Runtime dependencies declared in `pyproject.toml` are [PyTorch](https://pytorch.org/) and [diffusers](https://github.com/huggingface/diffusers) (diffusers pulls its usual stack, for example `transformers` and `huggingface_hub`). Those pins are intentionally **loose** (wide `requires-python`, no upper caps); install PyTorch the way you normally do for your platform (CPU or CUDA wheels from the PyTorch index are recommended over a blind `pip install torch` if you need GPU).

From a clone of this repository (as the repo root):

```bash
pip install .
# editable while developing:
pip install -e .
```

The **`examples`** extra installs everything the shipped scripts may import: `torchvision`, `lpips`, `matplotlib`, `wandb`, `tensorboard`, `xfuser`, `yunchang`, and `gdown` (video I/O, default LPIPS loss, optional plotting, logging backends, sequence-parallel attention, and the SDSD download helper). It is not required to `import chopgrad`; use it when you run the repo’s training, inference, or dataset scripts.

```bash
pip install -e ".[examples]"
```

`examples/` and `models/` are **not** installed as importable packages; the scripts prepend the repo root to `sys.path`, so run them from a checkout with working directory at the repo root (for example `torchrun ... examples/train_wan.py`). If you install only `chopgrad` from a wheel into another project, copy or vendor the `examples/` and `models/` trees from a release tarball or git tag if you need those entry points.

### System tools

You will need `ffmpeg` and `p7zip-full` on `$PATH` if you plan to use `examples/download_and_prepare_example_dataset.py`.

### How this was tested

The **reference examples** (`examples/*.py`, `models/`, sequence-parallel configs) were exercised on **Python 3.12** with a **CUDA** build of **PyTorch 2.x** and a **diffusers** release **≥ 0.38** (LTX-2.3 paths need a recent diffusers API). The `chopgrad` package itself only needs PyTorch plus diffusers at import time for the diffusers VAE types; no other Python versions or diffusers releases have been systematically validated in CI, so treat `pyproject.toml` as a compatibility hint and bump versions if you hit missing symbols or API changes.

## Dataset layout

All training and inference scripts expect the dataset to look like this:

```
<DATA_ROOT>/
  train/
    input/   *.mp4
    target/  *.mp4
  val/
    input/   *.mp4
    target/  *.mp4
```

Input and target mp4s are paired **by filename** (the file basename, including `.mp4`): each file under `input/` must have exactly one file under `target/` with the same name. Basenames must be unique within each tree (including under subfolders).

Extra targets with no matching input are rejected for training and validation. At inference time, only targets whose basename matches an input are used; inputs without a matching target still produce predictions. The inference input directory uses the same `input/` plus optional `target/` layout as training data.

### Example dataset

`examples/download_and_prepare_example_dataset.py` will fetch the [SDSD low-light dataset](https://github.com/dvlab-research/SDSD) from Google Drive, extract it, encode the frame pairs to mp4, and lay them out in the format above. Run:

```bash
python examples/download_and_prepare_example_dataset.py --out_dir /path/to/sdsd_prepared
```

After it finishes, point the training and inference scripts at `/path/to/sdsd_prepared/train` and `/path/to/sdsd_prepared/val`.

Note that Google Drive may throttle your download, in which case you may have to download the dataset manually.

## Configuration system

Each example loop reads its hyperparameters from a Python config file. Every uppercase top-level attribute of the config is treated as a config field, and any field can be overridden on the command line.

There is no config hierarchy — each config in `configs/` is self-contained and contains everything needed to run a training / inference job. The intent is that you pick the config that matches the regime you want (low-res / no SP versus high-res / with SP), edit paths to taste, and run.

### What's in a config

Common fields (training and inference):

| Field | Meaning |
| --- | --- |
| `RING_SIZE`, `ULYSSES_SIZE` | Sequence-parallel degrees. `RING_SIZE * ULYSSES_SIZE == 1` means pure data parallel and `xfuser` is not imported. |
| `TARGET_FRAMES`, `TARGET_HEIGHT`, `TARGET_WIDTH` | Frame count and resolution that every input is resampled to. Chosen to divide cleanly through each model's VAE × patchifier. |
| `TEXT_SEQ_LEN`, `TEXT_DIM` | Shape of the (zero) text-encoder inputs fed to the transformer. |
| `MODEL_ID` | HuggingFace model ID for the VAE and transformer. |
| `RESUME_CHECKPOINT` | Path to a `step_NNNNNN/` directory containing `transformer.pt` (and optionally `optimizer.pt`). Used both to resume training and as the checkpoint loaded by the inference script. |
| `CHECKPOINT_DIR` | Where new training checkpoints are written. |
| `MAX_CHECKPOINTS`, `SAVE_OPTIMIZER`, `CHECKPOINT_EVERY_STEPS` | Checkpoint retention and how often (in **optimizer steps**) to save under `CHECKPOINT_DIR`. |
| `MAX_TRAIN_STEPS`, `EVAL_EVERY_STEPS`, `MAX_VAL_STEPS` | Training stops when the optimizer step counter reaches `MAX_TRAIN_STEPS`. The loop in ``examples/common.py`` shuffles the training list, walks every pair on each rank (with sequence-parallel micro-steps), reshuffles, and repeats. After **each** ``optimizer.step``, it checks ``EVAL_EVERY_STEPS`` / ``CHECKPOINT_EVERY_STEPS`` for validation, visualization, and checkpoints (`EVAL_EVERY_STEPS` unset or `0` disables eval and vis). `MAX_VAL_STEPS` caps validation micro-steps for the logged `val_loss`. |
| `TRAIN_DIR`, `VAL_DIR` | Training data directories (with `input/` and `target/` subdirs). |
| `LEARNING_RATE`, `GENERATOR_SEED` | Optimizer and dataloader randomness. |
| `LOG_BACKEND`, `LOG_DIR`, `WANDB_PROJECT`, `WANDB_RUN_NAME` | Metric backend (`stdout` / `tensorboard` / `wandb`) and where it writes. |
| `VIS_FPS` | fps used when encoding visualization / inference videos. |
| `CHOPGRAD_TRUNCATION_DISTANCE` | BPTT depth through the VAE decoder cache (see `chopgrad/`). |
| `USE_SEQUENCE_PARALLEL_TRANSFORMER` | Whether to load the SP-wrapped transformer from `models/*_sp.py`. |
| `INFERENCE_INPUT_DIR` | Directory of videos to run inference over (same `input/` + optional `target/` layout). |
| `INFERENCE_OUTPUT_DIR` | Where the inference script writes its mp4s. |
| `INFERENCE_MAX_VIDEOS` | Optional cap on how many videos to process per inference run. |

The sequence-parallel Wan transformer in [`models/wan_sp.py`](models/wan_sp.py) uses [`YunChang`](https://github.com/feifeibear/long-context-attention)'s `LongContextAttention` implementation. For the method behind the `RING_SIZE` and `ULYSSES_SIZE` configuration, see [USP: A Unified Sequence Parallelism Approach for Long Context Generative AI](https://arxiv.org/abs/2405.07719).

LTX-2.3 additionally carries `AUDIO_TEXT_DIM`, `AUDIO_IN_CHANNELS`, `AUDIO_NUM_FRAMES`, `LTX23_CONFIG_OVERRIDES`, and `LTX23_PROMPT_ADALN_RENAMES` for its multimodal transformer.

Every dataset / checkpoint / output path in the shipped configs defaults to `None`. You must either fill them in or pass them on the CLI; the script exits early with a helpful message otherwise.

### CLI overrides

Any uppercase field declared in the config can be overridden on the command line as `--KEY VALUE` or `--KEY=VALUE`. Values are parsed with `ast.literal_eval` (with friendly handling for `True` / `False` / `None`) and fall back to the raw string. Examples:

```bash
--TRAIN_DIR /scratch/data/train
--LEARNING_RATE 5e-6
--USE_SEQUENCE_PARALLEL_TRANSFORMER false
--LTX23_CONFIG_OVERRIDES='{"gated_attn": true, "use_prompt_embeddings": false}'
```

### Available configs

| Variant | Low-res / no SP | High-res / sequence-parallel |
| --- | --- | --- |
| Wan 2.1 (14B) | `configs/wan_lowres.py` — 33 frames @ 480×832 | `configs/wan_highres.py` — 81 frames @ 720×1280, `ULYSSES_SIZE=8` |
| Wan 2.1 (1.3B) | `configs/wan_1.3b_lowres.py` — same grid as 14B low-res | `configs/wan_1.3b_highres.py` — same grid as 14B high-res |
| CogVideoX-2b | `configs/cogvideox_2b_lowres.py` — 49 frames @ 256×384 | `configs/cogvideox_2b_highres.py` — 49 frames @ 720×1280, `ULYSSES_SIZE=4` |
| CogVideoX-5b | `configs/cogvideox_5b_lowres.py` — 49 frames @ 256×384 | `configs/cogvideox_5b_highres.py` — 49 frames @ 720×1280, `ULYSSES_SIZE=4` |
| LTX-Video | `configs/ltx_lowres.py` — 81 frames @ 512×704 | `configs/ltx_highres.py` — 161 frames @ 768×1280 |
| LTX-2.3 | `configs/ltx23_lowres.py` — 81 frames @ 512×704 | `configs/ltx23_highres.py` — 161 frames @ 768×1280 |

CogVideoX filenames encode both size (2b / 5b) and regime (lowres / highres): use the pair whose `MODEL_ID` matches the Hugging Face weights you load. Wan 1.3B and 14B share the same spatial and temporal grids in the table above; only `MODEL_ID` (and default wandb project) differ between `wan_*` and `wan_1.3b_*` files.

Frame counts and spatial dimensions divide cleanly through each model's VAE × patch sizes (Wan 8× / 4× / patch 2 spatial, CogVideoX 8× / 4× / patch 2, LTX 32× / 8× / patch 1).

## Training

All training scripts are launched with `torchrun`. The whole config is logged on startup, so the run is fully reproducible from the recorded `run_config.json` (or wandb config panel).

Training duration, checkpointing, and validation are all keyed off the same **optimizer step** counter. The shared ``run_chopgrad_training_loop`` in ``examples/common.py`` shuffles the dataset, trains through all paths on each rank, then shuffles again until ``MAX_TRAIN_STEPS``. After every optimizer step it evaluates ``EVAL_EVERY_STEPS`` and ``CHECKPOINT_EVERY_STEPS`` (no separate “interval end” phase). If a checkpoint fires on a step where no eval ran, `CheckpointManager` still records the most recent `val_loss` from the last validation (or infinity before the first eval).

```bash
# Low-res Wan, single sample per rank, pure data-parallel.
torchrun --nproc_per_node=8 examples/train_wan.py \
    --config configs/wan_lowres.py \
    --TRAIN_DIR /path/to/data/train \
    --VAL_DIR   /path/to/data/val \
    --CHECKPOINT_DIR /path/to/wan_ckpts \
    --LOG_DIR /path/to/runs

# High-res LTX-Video, sequence parallel across all ranks.
torchrun --nproc_per_node=8 examples/train_ltx.py \
    --config configs/ltx_highres.py \
    --TRAIN_DIR /path/to/data/train \
    --VAL_DIR   /path/to/data/val \
    --CHECKPOINT_DIR /path/to/ltx_ckpts \
    --LOG_DIR /path/to/runs
```

Switch to a different model by swapping the script and the config:

| Model family | Script | Config files (pick one low-res and matching high-res for SP runs) |
| --- | --- | --- |
| Wan 2.1 | `examples/train_wan.py` | `configs/wan_{lowres,highres}.py` (14B); `configs/wan_1.3b_{lowres,highres}.py` (1.3B) |
| CogVideoX | `examples/train_cogvideox.py` | `configs/cogvideox_2b_{lowres,highres}.py`; `configs/cogvideox_5b_{lowres,highres}.py` |
| LTX-Video | `examples/train_ltx.py` | `configs/ltx_{lowres,highres}.py` |
| LTX-2.3 | `examples/train_ltx23.py` | `configs/ltx23_{lowres,highres}.py` |

Checkpoints are written under `CHECKPOINT_DIR/step_NNNNNN/` (`transformer.pt` and, optionally, `optimizer.pt`) whenever `global_step` crosses a multiple of `CHECKPOINT_EVERY_STEPS`, and once more at the end of training if the final step is not already a checkpoint boundary. Validation loss and visualization videos (prediction / VAE-roundtrip input / target) run whenever a multiple of `EVAL_EVERY_STEPS` is crossed; files use a `step_XXXXXXXX` tag and live under a fresh `tempfile` directory (printed at startup, and uploaded to wandb when configured).

### Multi-config smoke (`smoke_train_infer_all_configs.py`)

For a machine with eight GPUs (e.g. eight A100s), `examples/smoke_train_infer_all_configs.py` walks **every** `configs/*.py` file that matches a known backbone prefix (`wan`, `cogvideox`, `ltx`, `ltx23`), and for each one runs the real `torchrun … examples/train_*.py` then `torchrun … examples/inference_*.py` with small CLI overrides (`MAX_TRAIN_STEPS`, `CHECKPOINT_EVERY_STEPS`, `EVAL_EVERY_STEPS`, `LOG_BACKEND=stdout`, etc.). Each job uses `--nproc_per_node=8` so all GPUs stay busy for that job (every shipped config satisfies `WORLD_SIZE % (RING_SIZE * ULYSSES_SIZE) == 0` with `WORLD_SIZE=8`).

- **Skip training** if `<artifacts>/<config_stem>/checkpoints/step_*/transformer.pt` already exists (unless `--force-train`).
- **Skip inference** if `<artifacts>/<config_stem>/inference/.chopgrad_smoke_infer_ok` exists (unless `--force-infer`).
- **Continue** after failures and exit non-zero if anything failed (see printed summary).

Example:

```bash
python examples/smoke_train_infer_all_configs.py \
  --train-dir /path/to/data/train \
  --val-dir   /path/to/data/val \
  --artifacts-dir /path/to/chopgrad_smoke_runs
```

Use `--dry-run` to print commands only. See `python examples/smoke_train_infer_all_configs.py --help` for tunables (`--max-train-steps`, `--nproc-per-node`, …).

## Inference

Each model has an inference script alongside its training script. The inference scripts use the same configs (same resolution, frame count, SP setup), so the typical workflow is to pick the matching config, point `RESUME_CHECKPOINT` at a trained `step_NNNNNN/` directory, and supply input / output paths:

```bash
torchrun --nproc_per_node=8 examples/inference_wan.py \
    --config configs/wan_lowres.py \
    --RESUME_CHECKPOINT /path/to/wan_ckpts/step_000100 \
    --INFERENCE_INPUT_DIR  /path/to/data/val \
    --INFERENCE_OUTPUT_DIR /path/to/results/wan_step100
```

Output layout:

```
<INFERENCE_OUTPUT_DIR>/
  <name>_pred.mp4    Transformer prediction decoded by the VAE.
  <name>_input.mp4   VAE round-trip of the conditioning input (sanity check).
  <name>_target.mp4  Copied through if INFERENCE_INPUT_DIR has a target/ subdir.
```

The inference scripts shard the input list across data-parallel ranks; within a sequence-parallel group every rank produces the same prediction, so only the group leader writes output files. Set `INFERENCE_MAX_VIDEOS` to cap the number of videos processed per run (useful while iterating).

The matching scripts and configs are:

| Model family | Script | Config files |
| --- | --- | --- |
| Wan 2.1 | `examples/inference_wan.py` | `configs/wan_{lowres,highres}.py` (14B); `configs/wan_1.3b_{lowres,highres}.py` (1.3B) |
| CogVideoX | `examples/inference_cogvideox.py` | `configs/cogvideox_2b_{lowres,highres}.py`; `configs/cogvideox_5b_{lowres,highres}.py` |
| LTX-Video | `examples/inference_ltx.py` | `configs/ltx_{lowres,highres}.py` |
| LTX-2.3 | `examples/inference_ltx23.py` | `configs/ltx23_{lowres,highres}.py` |

If a high-res checkpoint is loaded for inference, run with the corresponding `*_highres.py` config so that the same SP topology and resolution are used; otherwise the activation tensors will not match the trained weights' expected shapes.

## Using ChopGrad in your own code

ChopGrad itself is a single `nn.Module` that wraps a VAE and a pixel-space loss:

```python
import torch.nn.functional as F
from chopgrad import ChopGrad

chopgrad = ChopGrad(
    vae=vae,                       # AutoencoderKLWan / AutoencoderKLCogVideoX / AutoencoderKLLTX(2)Video
    loss_fn=F.mse_loss,            # or lpips.LPIPS(net='vgg'), DISTS, ...
    truncation_distance=1,         # BPTT depth through the decoder cache
)

loss = chopgrad(latents_pred, pixel_target)
loss.backward()
optimizer.step()
```

The VAE backend is auto-detected from the class hierarchy. See `chopgrad/chopgrad_public.py` for the full set of options (`num_windows`, `buffer_h`, `buffer_w`, SP arguments, model-specific extras).

## Citation

If you find this work useful, please cite:

```bibtex
@article{rivkin2026chopgrad,
  title={ChopGrad: Pixel-Wise Losses for Latent Video Diffusion via Truncated Backpropagation},
  author={Rivkin, Dmitriy and Ewen, Parker and Gao, Lili and Ost, Julian and Walz, Stefanie and Kangutkar, Rasika and Bijelic, Mario and Heide, Felix},
  journal={arXiv preprint arXiv:2603.17812},
  year={2026}
}
```
