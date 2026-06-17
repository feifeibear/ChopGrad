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

# High-resolution / long-duration Wan 2.1 **14B** config (sequence parallelism across the
# transformer; uses an SP-wrapped transformer from ``models/wan_sp.py``).
#
# Frame/spatial dimensions are chosen so they divide neatly through the Wan VAE
# (8x spatial, 4x temporal) and the transformer patchifier (1,2,2):
#   720x1280 ->  90x160 latent ->  45x80 post-patch
#   81 frames -> 21 latent frames

RING_SIZE = 1
ULYSSES_SIZE = 8

TARGET_FRAMES = 81
TARGET_HEIGHT = 720
TARGET_WIDTH = 1280

TEXT_SEQ_LEN = 512
TEXT_DIM = 4096

MODEL_ID = "Wan-AI/Wan2.1-T2V-14B-Diffusers"

TRAIN_DIR = None
VAL_DIR = None

RESUME_CHECKPOINT = None
CHECKPOINT_DIR = None
MAX_CHECKPOINTS = 3
SAVE_OPTIMIZER = True
CHECKPOINT_EVERY_STEPS = 100

# Inference-only (consumed by inference_wan.py; ignored by train_wan.py).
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
WANDB_PROJECT = "chopgrad-wan"
WANDB_RUN_NAME = None

VIS_FPS = 16

# BPTT depth through the VAE decoder cache (Wan); see ``ChopGrad`` docstring.
CHOPGRAD_TRUNCATION_DISTANCE = 2

# SP transformer: ``models/*_sp.py`` (needs xfuser when RING_SIZE * ULYSSES_SIZE > 1).
# Plain diffusers: set False. xfuser is never imported when RING_SIZE * ULYSSES_SIZE == 1.
USE_SEQUENCE_PARALLEL_TRANSFORMER = True
