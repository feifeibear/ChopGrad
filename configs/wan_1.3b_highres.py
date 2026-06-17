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

# High-resolution / long-duration Wan 2.1 **1.3B** config (sequence parallelism across the
# transformer; uses an SP-wrapped transformer from ``models/wan_sp.py``).
# Same grid as ``wan_highres.py`` (14B); only ``MODEL_ID`` differs.
#
# 720×1280 → 90×160 latent → 45×80 post-patch; 81 frames → 21 latent frames.

RING_SIZE = 1
# 1.3B has 12 attention heads; Ulysses SP requires heads % ULYSSES_SIZE == 0.
ULYSSES_SIZE = 4

TARGET_FRAMES = 81
TARGET_HEIGHT = 720
TARGET_WIDTH = 1280

TEXT_SEQ_LEN = 512
TEXT_DIM = 4096

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"

TRAIN_DIR = None
VAL_DIR = None

RESUME_CHECKPOINT = None
CHECKPOINT_DIR = None
MAX_CHECKPOINTS = 3
SAVE_OPTIMIZER = True
CHECKPOINT_EVERY_STEPS = 100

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
WANDB_PROJECT = "chopgrad-wan-1.3b"
WANDB_RUN_NAME = None

VIS_FPS = 16

CHOPGRAD_TRUNCATION_DISTANCE = 2

USE_SEQUENCE_PARALLEL_TRANSFORMER = True
