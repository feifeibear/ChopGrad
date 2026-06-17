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
Chopgrad implementation for LTX-Video VAE.  Supports both LTX-1.0
(``AutoencoderKLLTXVideo``) and LTX-2.x (``AutoencoderKLLTX2Video``); the two
VAEs share the same decoder API (``decoder(z, temb, causal=None)``) and the
same ``(N_lat - 1) * S + 1`` temporal pixel mapping with ``decoder_causal=
False``, so a single implementation covers both.

Unlike Wan or CogVideoX, the LTX VAE decoder is **not causal**
(``decoder_causal=False``), so there is no temporal cache to manage across
frames.  Gradient through long temporal sequences still costs a lot of
activation memory though, because the decoder is a stack of 3D residual
blocks with a finite temporal receptive field — every output pixel frame
depends on a window of neighbouring latent frames.

We therefore tile both **spatially** and **temporally**:

  * Spatial tiles use :class:`BufferedChunk` with a small spatial buffer
    (same as Wan / CogVideoX).
  * Temporal tiles use a small **temporal buffer** on each side of the inner
    window.  ``truncation_distance`` controls how many extra latent frames
    of context are included on each side of the inner temporal window.
    Crucially, buffer latents are **not** detached — gradient flows through
    them naturally so each latent accumulates loss contributions from every
    tile whose buffered window covers it.  This is the LTX analogue of
    truncated BPTT through the Wan / CogVideoX causal cache: with
    ``truncation_distance = 0`` each latent only receives gradient from its
    own inner pixel slice (maximum bias) and as the buffer grows each latent
    picks up contributions from more neighbouring tiles (less bias),
    converging to the full backprop gradient once the buffer reaches the
    decoder's temporal receptive field.

Temporal latent→pixel mapping (no patching, ``patch_size_t = 1``)::

    num_pixel_frames = (num_latent_frames - 1) * temporal_compression_ratio + 1

Concretely, the LTX decoder maps ``N`` latent frames to ``1 + (N - 1) * S``
pixel frames (a singleton from the first latent plus ``S`` pixels per
subsequent latent, where ``S = temporal_compression_ratio``).  For non-first
temporal windows (``t_inner_start > 0``) we therefore always keep at least
**one** latent of left context — without it the tile decoder produces
``(window - 1) * S + 1`` pixel frames while the inner window's natural pixel
range is ``window * S`` frames, so the indexing would be off by one.
"""

import math
import torch
import torch.distributed as dist

from .common import BaseChopgradImpl, BufferedChunk


class LTXDiffusersChopgradImpl(BaseChopgradImpl):
    """Chopgrad for ``AutoencoderKLLTXVideo`` from diffusers.

    Calls ``vae.decoder(z_tile, temb)`` for each (spatial, temporal) tile
    without modifications to the diffusers source.

    Args:
        temb: Optional time-embedding tensor for the decoder (almost always
            ``None`` for LTX 2.3).
        spatial_scale: Latent → pixel spatial scale factor. If ``None``,
            read from ``vae.spatial_compression_ratio`` at call time.
        temporal_scale: Latent → pixel temporal scale factor. If ``None``,
            read from ``vae.temporal_compression_ratio`` at call time.
        truncation_distance: Extra latent frames of context on each side of
            each temporal tile. ``0`` keeps only the minimum for correct
            pixel-index alignment. Larger values reduce gradient bias at the
            cost of more decode FLOPs / activation memory.
        temporal_window: Inner latent frames per temporal tile (default ``1``).
            Set to ``num_t`` to disable temporal tiling.
    """

    def __init__(
        self,
        vae,
        loss_fn,
        sp_rank: int = 0,
        sp_group=None,
        sp_world_size: int = 1,
        num_windows=None,
        truncation_distance: int = 1,
        temporal_window: int = 1,
        buffer_h: int = 2,
        buffer_w: int = 2,
        temb=None,
        spatial_scale: int | None = None,
        temporal_scale: int | None = None,
    ):
        super().__init__(
            vae=vae,
            loss_fn=loss_fn,
            sp_rank=sp_rank,
            sp_group=sp_group,
            sp_world_size=sp_world_size,
            num_windows=num_windows,
            truncation_distance=truncation_distance,
            buffer_h=buffer_h,
            buffer_w=buffer_w,
        )
        self.temporal_window = temporal_window
        self.temb = temb
        self._spatial_scale = spatial_scale
        self._temporal_scale = temporal_scale

    def _spatial_compression_ratio(self):
        if self._spatial_scale is not None:
            return self._spatial_scale
        return self.vae.spatial_compression_ratio

    def _temporal_compression_ratio(self):
        if self._temporal_scale is not None:
            return self._temporal_scale
        return self.vae.temporal_compression_ratio

    def _auto_num_windows(self, h: int, w: int) -> int:
        if self.num_windows is not None:
            return self.num_windows
        pixel_h = h * self._spatial_compression_ratio()
        if pixel_h <= 600:
            return 2
        return 4

    # ------------------------------------------------------------------
    # Temporal tile geometry
    # ------------------------------------------------------------------

    def _temporal_tile_bounds(self, t_inner_start, t_inner_end, num_t):
        """Compute the buffered latent range and local/global pixel ranges
        for one inner temporal window.

        Returns:
            ``(i0_buf, if_buf, local_pt0, global_pt0, inner_pixel_len)``

        where ``[i0_buf, if_buf)`` is the latent range fed to the decoder,
        ``local_pt0`` is the start of the inner pixel slice within the tile's
        decoded output, ``global_pt0`` is the corresponding start in the full
        pixel target, and ``inner_pixel_len`` is the slice length (same for
        both).
        """
        S = self._temporal_compression_ratio()
        buf_t = self.truncation_distance
        win = t_inner_end - t_inner_start

        # Non-first windows need at least 1 left latent of context so the
        # decoder's "singleton frame from the first input latent" lines up
        # with the boundary between this window and the previous one.
        if t_inner_start == 0:
            desired_left = 0
        else:
            desired_left = 1 + buf_t
        desired_right = buf_t

        i0_buf = max(0, t_inner_start - desired_left)
        if_buf = min(num_t, t_inner_end + desired_right)
        left_buf = t_inner_start - i0_buf

        if t_inner_start == 0:
            # First window owns the singleton pixel frame produced by latent 0.
            local_pt0 = 0
            global_pt0 = 0
            inner_pixel_len = (win - 1) * S + 1
        else:
            assert left_buf >= 1, (
                f"non-first temporal window @ t={t_inner_start} requires "
                f"left_buf >= 1, got {left_buf}"
            )
            local_pt0 = (left_buf - 1) * S + 1
            global_pt0 = (t_inner_start - 1) * S + 1
            inner_pixel_len = win * S

        return i0_buf, if_buf, local_pt0, global_pt0, inner_pixel_len

    # ------------------------------------------------------------------
    # Core __call__
    # ------------------------------------------------------------------

    def __call__(self, latents: torch.Tensor, pixel_target: torch.Tensor):
        """Compute the pixel-wise loss for LTX with per-(spatial, temporal)-tile backward.

        Args:
            latents: ``(b, c, t, h, w)`` ready for ``vae.decoder``.
            pixel_target: ``(b, 3, t_pixel, H, W)`` reference pixels.

        Returns:
            ``(loss, grad_wrt_latents)``
        """
        device = latents.device
        b, c, num_t, h, w = latents.shape

        spatial_scale = self._spatial_compression_ratio()

        latents = latents.clone().detach()
        if torch.is_grad_enabled():
            latents.requires_grad_(True)

        nw = self._auto_num_windows(h, w)
        buf_h = self.buffer_h if nw > 1 else 0
        buf_w = self.buffer_w if nw > 1 else 0
        window_h = math.ceil(h / nw)
        window_w = math.ceil(w / nw)

        tw = self.temporal_window
        temporal_starts = list(range(0, num_t, tw))
        n_temporal = len(temporal_starts)

        global_chunk_num = 0
        total_chunks = nw * nw * n_temporal
        losses = torch.zeros(total_chunks, dtype=torch.float, device=device)

        for h_start in range(0, h, window_h):
            for w_start in range(0, w, window_w):
                for t_inner_start in temporal_starts:
                    if (global_chunk_num % self.sp_world_size) != self.sp_rank:
                        global_chunk_num += 1
                        continue

                    t_inner_end = min(t_inner_start + tw, num_t)

                    (i0_buf, if_buf,
                     local_pt0, global_pt0,
                     inner_pixel_len) = self._temporal_tile_bounds(
                        t_inner_start, t_inner_end, num_t,
                    )

                    # Buffered temporal slice.  Gradient flows through every
                    # frame in [i0_buf, if_buf): each latent therefore picks
                    # up loss contributions from every tile whose buffered
                    # window covers it.  See module docstring.
                    z_temporal = latents[:, :, i0_buf:if_buf, :, :]
                    n_t_tile = z_temporal.shape[2]
                    z_tile, (lh0, lhf, lw0, lwf) = BufferedChunk.apply(
                        z_temporal, 0, n_t_tile,
                        h_start, w_start,
                        window_h, window_w,
                        buf_h, buf_w,
                    )

                    decoded = self.vae.decoder(z_tile, self.temb)

                    y0 = h_start * spatial_scale
                    yf = y0 + window_h * spatial_scale
                    x0_px = w_start * spatial_scale
                    xf_px = x0_px + window_w * spatial_scale

                    local_ptf = local_pt0 + inner_pixel_len
                    global_ptf = global_pt0 + inner_pixel_len

                    pred = decoded[
                        :, :,
                        local_pt0:local_ptf,
                        lh0 * spatial_scale : lhf * spatial_scale,
                        lw0 * spatial_scale : lwf * spatial_scale,
                    ]
                    target = pixel_target[
                        :, :,
                        global_pt0:global_ptf,
                        y0:yf, x0_px:xf_px,
                    ]

                    pred_2d = pred.permute(0, 2, 1, 3, 4).reshape(
                        -1, pred.shape[1], pred.shape[3], pred.shape[4]
                    )
                    target_2d = target.permute(0, 2, 1, 3, 4).reshape(
                        -1, target.shape[1], target.shape[3], target.shape[4]
                    )

                    tile_loss = self.loss_fn(pred_2d, target_2d).mean()
                    scale_factor = math.prod(target.shape) / math.prod(pixel_target.shape)
                    tile_loss = tile_loss * scale_factor
                    losses[global_chunk_num] = losses[global_chunk_num] + tile_loss.item()

                    if torch.is_grad_enabled():
                        tile_loss.backward()

                    global_chunk_num += 1

        if torch.is_grad_enabled():
            out_grad = latents.grad
            if self.sp_world_size > 1 and self.sp_group is not None:
                if out_grad is None:
                    out_grad = torch.zeros_like(latents)
                dist.all_reduce(out_grad.contiguous(), group=self.sp_group)
        else:
            out_grad = None

        if self.sp_world_size > 1 and self.sp_group is not None:
            dist.all_reduce(losses, group=self.sp_group)

        return losses.sum(), out_grad


# ---------------------------------------------------------------------------
# Gradient-bias diagnostic
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    # Measures the exact vs chopgrad gradient discrepancy at each truncation
    # distance (temporal buffer size) and saves a two-panel bias plot.
    #
    # Run from the repo root:
    #   python -m chopgrad.ltx [--model Lightricks/LTX-Video] [--device cuda:0]
    #       [--max-depth 4] [--lat-frames 5] [--lat-h 8] [--lat-w 8]
    #       [--temporal-window 1] [--out ltx_chopgrad_bias.png]
    import argparse
    import sys
    from pathlib import Path

    import torch.nn.functional as F

    _repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_repo / 'examples'))
    from common import save_chopgrad_truncation_bias_plot, sweep_truncation_chopgrad_bias

    parser = argparse.ArgumentParser()
    parser.add_argument('--model',      default='Lightricks/LTX-Video')
    parser.add_argument('--device',     default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max-depth',  type=int, default=4)
    parser.add_argument('--lat-frames', type=int, default=5,
                        help='Number of latent temporal frames (keep small for full backprop)')
    parser.add_argument('--lat-h',      type=int, default=8,  help='Latent height')
    parser.add_argument('--lat-w',      type=int, default=8,  help='Latent width')
    parser.add_argument('--temporal-window', type=int, default=1,
                        help='Inner latent frames per temporal tile (default 1)')
    parser.add_argument('--seed',       type=int, default=0)
    parser.add_argument('--out',        default='ltx_chopgrad_bias.png')
    args = parser.parse_args()

    from diffusers import AutoencoderKLLTXVideo

    device = args.device
    torch.manual_seed(args.seed)

    print(f'Loading VAE from {args.model} ...')
    vae = AutoencoderKLLTXVideo.from_pretrained(
        args.model, subfolder='vae', torch_dtype=torch.float32
    ).to(device).eval()

    lat_c     = vae.config.latent_channels
    S         = vae.temporal_compression_ratio
    spatial_S = vae.spatial_compression_ratio

    num_t  = args.lat_frames
    num_px = (num_t - 1) * S + 1
    H_px   = args.lat_h * spatial_S
    W_px   = args.lat_w * spatial_S

    # ------------------------------------------------------------------ #
    # Data                                                                 #
    # Latent: (1, C_lat, T, H_lat, W_lat)                                #
    # Pixel:  (1, 3, T_px, H_px, W_px)   T_px = (T-1)*S + 1               #
    # ------------------------------------------------------------------ #
    z_ref        = torch.randn(1, lat_c, num_t, args.lat_h, args.lat_w, device=device) * 0.1
    pixel_target = torch.randn(1, 3,     num_px, H_px,      W_px,       device=device)

    # ------------------------------------------------------------------ #
    # Exact (full-backprop) gradient                                       #
    # ------------------------------------------------------------------ #
    def _exact_grad(vae, z, pixel_target):
        z = z.clone().detach().requires_grad_(True)
        decoded = vae.decoder(z, None)  # (b, 3, T_px, H_px, W_px)
        b_, c3, tp, hp, wp = decoded.shape
        pred = decoded.permute(0, 2, 1, 3, 4).reshape(b_ * tp, c3, hp, wp)
        tgt  = pixel_target.permute(0, 2, 1, 3, 4).reshape(b_ * tp, c3, hp, wp)
        loss = F.mse_loss(pred, tgt)
        loss.backward()
        return loss.item(), z.grad.clone()

    print('Computing exact (full-decode) gradient...')
    loss_exact, grad_exact = _exact_grad(vae, z_ref, pixel_target)
    print(f'  loss={loss_exact:.4f}  |grad|={grad_exact.norm():.4f}')

    # ------------------------------------------------------------------ #
    # Chopgrad at each truncation distance                                 #
    # ------------------------------------------------------------------ #
    depths = list(range(args.max_depth + 1))

    def _impl_factory(d):
        return LTXDiffusersChopgradImpl(
            vae=vae,
            loss_fn=F.mse_loss,
            num_windows=1,
            truncation_distance=d,
            temporal_window=args.temporal_window,
        )

    errors, cosine_dists = sweep_truncation_chopgrad_bias(
        device, depths, z_ref, pixel_target, grad_exact, _impl_factory
    )

    save_chopgrad_truncation_bias_plot(
        depths,
        errors,
        cosine_dists,
        suptitle=(
            f'Chopgrad bias (LTX)  |  {num_t} latent frames  '
            f'{args.lat_h}\u00d7{args.lat_w} latent  ({H_px}\u00d7{W_px} px)  '
            f'temporal_window={args.temporal_window}'
        ),
        out_path=args.out,
    )
