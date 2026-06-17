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
chopgrad – memory-efficient pixel-wise VAE losses for video diffusion training.

Supported models:
  - Wan 2.1 / 2.2 (original repo VAE and diffusers AutoencoderKLWan)
  - CogVideoX (diffusers AutoencoderKLCogVideoX)
  - LTX 2.3 (diffusers AutoencoderKLLTXVideo)

Quick start::

    from chopgrad import ChopGrad
    import torch.nn.functional as F

    chopgrad = ChopGrad(vae, loss_fn=F.mse_loss)
    loss = chopgrad(latent_pred, pixel_target)
    loss.backward()
"""

from .chopgrad_public import ChopGrad
from .wan import WanOriginalChopgradImpl, WanDiffusersChopgradImpl
from .cogvideox import CogVideoXDiffusersChopgradImpl
from .ltx import LTXDiffusersChopgradImpl
from .common import BaseChopgradImpl, BufferedChunk

__all__ = [
    "ChopGrad",
    "WanOriginalChopgradImpl",
    "WanDiffusersChopgradImpl",
    "CogVideoXDiffusersChopgradImpl",
    "LTXDiffusersChopgradImpl",
    "BaseChopgradImpl",
    "BufferedChunk",
]
