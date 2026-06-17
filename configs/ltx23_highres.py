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

# High-resolution / long-duration LTX-2.3 config (sequence parallelism across
# the transformer; uses an SP-wrapped transformer from ``models/ltx23_sp.py``).
#
# Frame/spatial dimensions are chosen so they divide neatly through the LTX-2.3
# VAE (32x spatial, 8x temporal) and the transformer patchifier (1x1x1):
#   768x1280 -> 24x40 latent
#   161 frames -> 21 latent frames

RING_SIZE = 1
ULYSSES_SIZE = 4

TARGET_FRAMES = 161
TARGET_HEIGHT = 768
TARGET_WIDTH = 1280

TEXT_SEQ_LEN = 128
TEXT_DIM = 4096

AUDIO_TEXT_DIM = 2048
AUDIO_IN_CHANNELS = 128
AUDIO_NUM_FRAMES = 1

MODEL_ID = "CalamitousFelicitousness/LTX-2.3-dev-Diffusers"

TRAIN_DIR = None
VAL_DIR = None

RESUME_CHECKPOINT = None
CHECKPOINT_DIR = None
MAX_CHECKPOINTS = 3
SAVE_OPTIMIZER = True
CHECKPOINT_EVERY_STEPS = 100

# Inference-only (consumed by inference_ltx23.py; ignored by train_ltx23.py).
INFERENCE_INPUT_DIR = None
INFERENCE_OUTPUT_DIR = None
INFERENCE_MAX_VIDEOS = None

MAX_TRAIN_STEPS = 400
EVAL_EVERY_STEPS = 20
MAX_VAL_STEPS = 10

GENERATOR_SEED = 42
LEARNING_RATE = 1e-5

LOG_BACKEND = "wandb"
LOG_DIR = None
WANDB_PROJECT = "chopgrad-ltx23"
WANDB_RUN_NAME = None

VIS_FPS = 24

# Temporal tiling buffer (latent frames of context per side); see ``ChopGrad`` / LTX impl.
CHOPGRAD_TRUNCATION_DISTANCE = 1

# SP transformer: ``models/*_sp.py`` (needs xfuser when RING_SIZE * ULYSSES_SIZE > 1).
# Plain diffusers: set False. xfuser is never imported when RING_SIZE * ULYSSES_SIZE == 1.
USE_SEQUENCE_PARALLEL_TRANSFORMER = True

LTX23_CONFIG_OVERRIDES = dict(
    gated_attn=True,
    cross_attn_mod=True,
    audio_gated_attn=True,
    audio_cross_attn_mod=True,
    use_prompt_embeddings=False,
)

LTX23_PROMPT_ADALN_RENAMES = {
    "prompt_adaln.": "prompt_adaln_single.",
    "audio_prompt_adaln.": "audio_prompt_adaln_single.",
}
