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

# Low-resolution / short-duration **CogVideoX-2b** config (single-sample-per-rank, no SP).
#
# Frame/spatial dimensions divide through the CogVideoX VAE (8× spatial, 4× temporal)
# and patchifier (patch_size=2): 256×384 → 32×48 latent → 16×24 post-patch;
# 49 frames → 13 latent frames.

RING_SIZE = 1
ULYSSES_SIZE = 1

TARGET_FRAMES = 49
TARGET_HEIGHT = 256
TARGET_WIDTH = 384

TEXT_SEQ_LEN = 226
TEXT_DIM = 4096

MODEL_ID = "THUDM/CogVideoX-2b"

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
WANDB_PROJECT = "chopgrad-cogvideox-2b"
WANDB_RUN_NAME = None

VIS_FPS = 8

CHOPGRAD_TRUNCATION_DISTANCE = 1

USE_SEQUENCE_PARALLEL_TRANSFORMER = False
