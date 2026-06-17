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

"""Shared base classes and autograd utilities used by all chopgrad backends."""

import math
import torch
import torch.distributed as dist
from torch.autograd import Function
from typing import Optional


class BufferedChunk(Function):
    """Extract a spatially buffered tile from a 5-D latent tensor (b, c, t, h, w).

    Enables tiled decoding with smooth gradient flow at tile boundaries.

    The forward pass returns the buffered tile and the inner-region indices
    ``(h0, hf, w0, wf)`` within the tile corresponding to the un-buffered window.
    The backward pass scatters gradients from the inner region back to the full
    latent tensor, with zero gradient outside the target window.

    When ``buffer_h == buffer_w == 0`` (single-tile / no-overlap mode) the tile
    equals the un-buffered window itself.
    """

    @staticmethod
    def forward(
        ctx,
        latent_x,
        i_start,
        i_end,
        h_start,
        w_start,
        window_h,
        window_w,
        buffer_h,
        buffer_w,
    ):
        ctx.i_start = i_start
        ctx.i_end = i_end
        ctx.h_start = h_start
        ctx.w_start = w_start
        ctx.window_h = window_h
        ctx.window_w = window_w
        ctx.latent_x_shape = latent_x.shape
        ctx.latent_x_device = latent_x.device
        ctx.latent_x_dtype = latent_x.dtype

        _, _, _, h, w = latent_x.shape

        if buffer_h == 0 and buffer_w == 0:
            ctx.h0 = 0
            ctx.hf = window_h
            ctx.w0 = 0
            ctx.wf = window_w
            tile = latent_x[
                :, :, i_start:i_end,
                h_start : h_start + window_h,
                w_start : w_start + window_w,
            ]
            return tile, (0, window_h, 0, window_w)

        assert window_h > buffer_h, f"window_h ({window_h}) must exceed buffer_h ({buffer_h})"
        assert window_w > buffer_w, f"window_w ({window_w}) must exceed buffer_w ({buffer_w})"
        assert h_start % window_h == 0, "h_start must be a multiple of window_h"
        assert w_start % window_w == 0, "w_start must be a multiple of window_w"

        hreq = window_h + 2 * buffer_h
        wreq = window_w + 2 * buffer_w

        h0 = max(0, h_start - buffer_h)
        hf = min(h, h_start + window_h + buffer_h)
        w0 = max(0, w_start - buffer_w)
        wf = min(w, w_start + window_w + buffer_w)

        # Compute inner-region (h0_inner, hf_inner) offsets within the tile.
        # bh0 / bhf track how much buffer we have on the left / right of the inner window.
        bh0 = bhf = buffer_h
        if h0 == 0:
            # Left edge: no room for left buffer, so slide hf right to fill hreq.
            hf = hreq
            bhf = bh0 + bhf   # = 2 * buffer_h; ctx.hf formula then gives window_h
            bh0 = 0
        elif hf == h:
            # Right edge: no room for right buffer, so slide h0 left to fill hreq.
            hreal = hf - h0 - bh0
            h0 = hf - hreq
            bh0 = hreq - hreal
            bhf = 0

        bw0 = bwf = buffer_w
        if w0 == 0:
            wf = wreq
            bwf = bw0 + bwf
            bw0 = 0
        elif wf == w:
            wreal = wf - w0 - bw0
            w0 = wf - wreq
            bw0 = wreq - wreal
            bwf = 0

        ctx.h0 = bh0
        ctx.hf = (hf - h0) - bhf
        ctx.w0 = bw0
        ctx.wf = (wf - w0) - bwf

        tile = latent_x[:, :, i_start:i_end, h0:hf, w0:wf]
        return tile, (ctx.h0, ctx.hf, ctx.w0, ctx.wf)

    @staticmethod
    def backward(ctx, grad_output, _ignored):
        out = torch.zeros(
            ctx.latent_x_shape,
            device=ctx.latent_x_device,
            dtype=ctx.latent_x_dtype,
        )
        out[
            :, :,
            ctx.i_start : ctx.i_end,
            ctx.h_start : ctx.h_start + ctx.window_h,
            ctx.w_start : ctx.w_start + ctx.window_w,
        ] = grad_output[:, :, :, ctx.h0 : ctx.hf, ctx.w0 : ctx.wf]
        # 9 inputs: latent_x, i_start, i_end, h_start, w_start, window_h, window_w, buffer_h, buffer_w
        return out, None, None, None, None, None, None, None, None


def _detach_cache_list(cache):
    """Detach a list of tensors / sentinel values and mark them as leaf variables."""
    detached = []
    for v in cache:
        if isinstance(v, torch.Tensor):
            d = v.detach().requires_grad_(True)
        else:
            d = v  # None or string sentinel (e.g. 'Rep' used by Wan VAE)
        detached.append(d)
    return detached


def _detach_cache_dict(cache):
    """Recursively detach a dict-of-tensors conv cache (used by CogVideoX).

    Iterates in insertion order so the resulting dict preserves ordering, which
    matters for :func:`_flatten_cache` when producing positionally matched
    tensor lists across calls.
    """
    out = {}
    for k, v in cache.items():
        if isinstance(v, dict):
            out[k] = _detach_cache_dict(v)
        elif isinstance(v, torch.Tensor):
            out[k] = v.detach().requires_grad_(True)
        else:
            out[k] = v
    return out


def _flatten_cache(cache):
    """Flatten a (possibly nested) dict-of-tensors conv cache into a list.

    Tensor leaves are returned in dict insertion order via depth-first
    recursion, giving a deterministic ordering across calls. Returns an
    empty list when ``cache`` is ``None``.
    """
    if cache is None:
        return []
    out = []
    for v in cache.values():
        if isinstance(v, dict):
            out.extend(_flatten_cache(v))
        elif isinstance(v, torch.Tensor):
            out.append(v)
    return out


class BaseChopgradImpl:
    """Base class for model-specific chopgrad implementations.

    Decodes video latents in spatial tiles and (for causal models) truncates
    temporal gradients through the decoder's conv cache, avoiding the
    activation-memory explosion of in-training decoding.

    Subclasses implement :meth:`__call__`, which accepts
    ``(latents, pixel_target)`` and returns ``(scalar_loss, grad_or_None)``.

    Args:
        vae: The VAE object (original or diffusers wrapper).
        loss_fn: Callable ``(pred, target) -> scalar`` where both inputs are
            ``(N, C, H, W)`` float tensors.
        sp_rank: Rank within the sequence-parallel group (0 if not using SP).
        sp_group: Process group for sequence parallelism (None = single GPU).
        sp_world_size: Size of the sequence-parallel group.
        num_windows: Spatial tiles per axis; ``None`` auto-selects (2 for
            decoded resolution ≤ 600 px, 4 otherwise).
        truncation_distance: BPTT depth through the temporal cache. 1 is a
            good default.
        buffer_h: Latent-space overlap on each H-side of a spatial tile.
        buffer_w: Latent-space overlap on each W-side of a spatial tile.
    """

    SPATIAL_SCALE: int = 8  # latent → pixel spatial scale factor (override per model)

    def __init__(
        self,
        vae,
        loss_fn,
        sp_rank: int = 0,
        sp_group=None,
        sp_world_size: int = 1,
        num_windows: Optional[int] = None,
        truncation_distance: int = 1,
        buffer_h: int = 2,
        buffer_w: int = 2,
    ):
        self.vae = vae
        self.loss_fn = loss_fn
        self.sp_rank = sp_rank
        self.sp_group = sp_group
        self.sp_world_size = sp_world_size
        self.num_windows = num_windows
        self.truncation_distance = truncation_distance
        self.buffer_h = buffer_h
        self.buffer_w = buffer_w

    def _auto_num_windows(self, h: int, w: int) -> int:
        """Return the number of spatial tiles per axis, using ``self.num_windows`` or auto-select."""
        if self.num_windows is not None:
            return self.num_windows
        if h * self.SPATIAL_SCALE <= 600:
            return 2
        return 4

    def __call__(self, latents: torch.Tensor, pixel_target: torch.Tensor):
        raise NotImplementedError
