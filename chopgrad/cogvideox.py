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
Chopgrad implementation for CogVideoX VAE (diffusers ``AutoencoderKLCogVideoX``).

CogVideoX uses a causal 3-D conv decoder with a ``conv_cache`` dict that must
be warm-started from the previous temporal batch.  The decoder is *very*
sensitive to how latents are sliced: feeding it ``M`` latents (with or without
a cache) produces

    n_pix(M)  =  (M % 2)  +  (M // 2) * 8     pixel frames.

i.e. a single latent decodes to a single pixel frame (the causal "first
frame") while each *pair* of latents decodes to ``8`` pixel frames.  To stay
on the well-trained code path, this implementation processes latents in
batches of

    batch 0 : 1 latent  → 1 pixel frame   (the causal first frame)
    batch k≥1: 2 latents → 8 pixel frames each

This requires the total latent count to satisfy ``num_t == 1 + 2 * k`` (i.e.
``num_t`` is odd) and the pixel target to have ``4 * num_t - 3`` frames
(equivalently ``1 + 8 * k`` pixel frames for ``k`` pair-batches).  These two
conditions are asserted at the top of ``__call__``.

Pixel frame mapping for batch ``k``:

    k == 0   : pixel frames [0, 1)
    k >= 1   : pixel frames [1 + 8 * (k - 1), 1 + 8 * k)

We use truncated BPTT through the conv_cache: at each batch we snapshot the
(detached, leaf) input cache and the (in-graph) output cache, and after the
local backward we propagate gradients backward through up to
``truncation_distance`` prior batches' decoder graphs via
``torch.autograd.backward`` on the historical output caches.
``truncation_distance=0`` disables the back-propagation through the cache
entirely (per-batch backward only); larger values reduce the gradient bias
relative to full-temporal backprop.

This mirrors the logic in :mod:`chopgrad.wan`, the only difference being that
the cache here is a (nested) ``dict`` of tensors instead of a list, so we
flatten it via :func:`chopgrad.common._flatten_cache` to obtain positionally
matched tensor lists for the autograd-backward call.
"""

import math
import torch
import torch.distributed as dist

from chopgrad.common import (
    BaseChopgradImpl,
    BufferedChunk,
    _detach_cache_dict,
    _flatten_cache,
)


class CogVideoXDiffusersChopgradImpl(BaseChopgradImpl):
    """Chopgrad for ``AutoencoderKLCogVideoX`` from diffusers.

    Accesses ``vae.decoder`` (``CogVideoXDecoder3D``) and ``vae.post_quant_conv``
    directly without modifications to the diffusers source.

    ``vae.decoder(sample, conv_cache=cache)`` returns ``(decoded, new_cache)``
    where ``new_cache`` is a dict. The cache is detached between batches to
    truncate the gradient path through the temporal cache chain.

    Args:
        latent_batch_size: Latent frames per non-first decode batch. The decoder
            is only well-defined for pairs of latents (→ 8 pixel frames), so
            this must be ``2``.
        frames_per_latent: Pixel frames produced per latent frame in steady
            state (``temporal_compression_ratio``, ``4`` for CogVideoX).
    """

    SPATIAL_SCALE = 8  # CogVideoX: 2^3 from 4 down-blocks (each 2× except the last)

    def __init__(
        self,
        vae,
        loss_fn,
        sp_rank: int = 0,
        sp_group=None,
        sp_world_size: int = 1,
        num_windows=None,
        truncation_distance: int = 1,
        buffer_h: int = 2,
        buffer_w: int = 2,
        latent_batch_size: int = 2,
        frames_per_latent: int = 4,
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
        self.latent_batch_size = latent_batch_size
        self.frames_per_latent = frames_per_latent

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _decode_batch(self, z_batch, conv_cache):
        """
        Decode one temporal batch of latent frames.

        Applies ``post_quant_conv`` if present, then calls the decoder.

        Args:
            z_batch: ``(b, c, batch_t, tile_h, tile_w)``
            conv_cache: dict or None

        Returns:
            ``(decoded, new_conv_cache)``
        """
        if self.vae.post_quant_conv is not None:
            z_batch = self.vae.post_quant_conv(z_batch)
        decoded, new_cache = self.vae.decoder(z_batch, conv_cache=conv_cache)
        return decoded, new_cache

    # ------------------------------------------------------------------
    # Core __call__
    # ------------------------------------------------------------------

    def __call__(self, latents: torch.Tensor, pixel_target: torch.Tensor):
        """Compute the pixel-wise loss for CogVideoX with per-batch backward.

        Args:
            latents: ``(b, c, t, h, w)`` – divided by ``scaling_factor``
                and ready for ``vae.decoder``.
            pixel_target: ``(b, 3, t_pixel, H, W)`` reference pixels matching
                the VAE output range.

        Returns:
            ``(loss, grad_wrt_latents)``
        """
        device = latents.device
        b, c, num_t, h, w = latents.shape

        # CogVideoX decoder scheme: 1 latent → 1 pixel frame, then pairs of
        # latents → 8 pixel frames each.  We enforce the corresponding shape
        # contracts here so misalignment fails loudly instead of silently
        # producing pixelated trash.
        bs = self.latent_batch_size
        fpl = self.frames_per_latent
        assert bs == 2, (
            f'CogVideoX chopgrad requires latent_batch_size == 2 (got {bs}); '
            'the decoder is only well-defined for pairs of latents → 8 pixel frames.'
        )
        assert fpl == 4, (
            f'CogVideoX chopgrad requires frames_per_latent == 4 (got {fpl}).'
        )
        assert num_t >= 1 and (num_t - 1) % 2 == 0, (
            f'CogVideoX chopgrad requires num_t = 1 + 2*k; got num_t={num_t}.'
        )
        expected_pix_t = 4 * num_t - 3  # = 1 + 8 * ((num_t - 1) // 2)
        assert pixel_target.shape[2] == expected_pix_t, (
            f'pixel_target temporal length {pixel_target.shape[2]} is '
            f'incompatible with num_t={num_t} (expected {expected_pix_t}).'
        )

        latents = latents.clone().detach()
        if torch.is_grad_enabled():
            latents.requires_grad_(True)

        nw = self._auto_num_windows(h, w)
        buf_h = self.buffer_h if nw > 1 else 0
        buf_w = self.buffer_w if nw > 1 else 0
        window_h = math.ceil(h / nw)
        window_w = math.ceil(w / nw)

        # batch 0 is the singleton first-frame latent, then (num_t - 1) // 2
        # batches of 2 latents each.
        n_pair_batches = (num_t - 1) // 2
        num_batches = 1 + n_pair_batches

        global_chunk_num = 0
        total_chunks = nw * nw
        losses = torch.zeros(total_chunks, dtype=torch.float, device=device)

        for h_start in range(0, h, window_h):
            for w_start in range(0, w, window_w):
                if (global_chunk_num % self.sp_world_size) != self.sp_rank:
                    global_chunk_num += 1
                    continue

                # ---- per-tile temporal loop ----
                # conv_cache is the *detached* cache going into the next batch
                # (i.e. a tree of leaf tensors with requires_grad=True after
                # _detach_cache_dict).  It starts as None for the first batch.
                conv_cache = None
                # cache_history: list of (cache_in_tensors, cache_out_tensors)
                # cache_in_tensors  : flat list of detached-leaf tensors that were
                #                     passed in as `conv_cache` for that batch.
                # cache_out_tensors : flat list of in-graph tensors returned as
                #                     the new conv_cache from that batch's decode.
                cache_history = []

                for k in range(num_batches):
                    # Latent slice for this batch:
                    #   k == 0  : latent[0:1]            (1 latent, causal first)
                    #   k >= 1  : latent[2k-1 : 2k+1]    (2 latents per pair)
                    if k == 0:
                        t_start, t_end = 0, 1
                        t0_px, tf_px = 0, 1
                    else:
                        t_start, t_end = 2 * k - 1, 2 * k + 1
                        t0_px = 1 + 8 * (k - 1)
                        tf_px = 1 + 8 * k

                    z_batch, (lh0, lhf, lw0, lwf) = BufferedChunk.apply(
                        latents, t_start, t_end,
                        h_start, w_start,
                        window_h, window_w,
                        buf_h, buf_w,
                    )

                    # Snapshot the input cache as flat list of leaf tensors.
                    # For k == 0 this is [] (conv_cache is None).
                    cache_in = _flatten_cache(conv_cache)

                    # Decode this batch.  new_cache is a fresh dict from the
                    # decoder; its tensors are in-graph and depend on z_batch
                    # AND on cache_in's leaf tensors.
                    decoded, new_cache = self._decode_batch(z_batch, conv_cache)

                    # Snapshot the output cache before detaching, in dict
                    # insertion order (matches the input-cache order of the
                    # NEXT batch, since _detach_cache_dict preserves order).
                    cache_out = _flatten_cache(new_cache)

                    # Sanity check: decoder must produce exactly the pixel
                    # frame count we just allocated for it.
                    assert decoded.shape[2] == tf_px - t0_px, (
                        f'CogVideoX decoder produced {decoded.shape[2]} pixel '
                        f'frames for batch k={k} (latents [{t_start}:{t_end}]); '
                        f'expected {tf_px - t0_px}.'
                    )

                    y0 = h_start * self.SPATIAL_SCALE
                    yf = y0 + window_h * self.SPATIAL_SCALE
                    x0_px = w_start * self.SPATIAL_SCALE
                    xf_px = x0_px + window_w * self.SPATIAL_SCALE

                    pred = decoded[:, :, :,
                                   lh0 * self.SPATIAL_SCALE : lhf * self.SPATIAL_SCALE,
                                   lw0 * self.SPATIAL_SCALE : lwf * self.SPATIAL_SCALE]
                    target = pixel_target[:, :, t0_px:tf_px, y0:yf, x0_px:xf_px]

                    pred_2d = pred.permute(0, 2, 1, 3, 4).reshape(-1, pred.shape[1], pred.shape[3], pred.shape[4])
                    target_2d = target.permute(0, 2, 1, 3, 4).reshape(-1, target.shape[1], target.shape[3], target.shape[4])

                    batch_loss = self.loss_fn(pred_2d, target_2d).mean()
                    scale_factor = math.prod(target.shape) / math.prod(pixel_target.shape)
                    batch_loss = batch_loss * scale_factor
                    losses[global_chunk_num] = losses[global_chunk_num] + batch_loss.item()

                    # --- truncated BPTT through conv_cache history ---
                    if torch.is_grad_enabled():
                        depth = self.truncation_distance
                        # retain_graph only when we still need to push
                        # gradients further back through cache history.
                        retain = depth > 0
                        batch_loss.backward(retain_graph=retain)

                        # `head` holds the leaf cache_in tensors whose .grad
                        # we want to propagate one step further back via the
                        # corresponding c_out's computation graph.
                        head = cache_in
                        for j, (c_in, c_out) in enumerate(reversed(cache_history)):
                            retain_inner = j != (depth - 1)
                            # Clear stale .grad attributes on the non-leaf
                            # c_out tensors.  This is a no-op for autograd
                            # accounting but avoids confusing inspection.
                            for v in c_out:
                                v.grad = None
                            # Pair each historical output tensor with the
                            # corresponding head's .grad.  Skip any pairs
                            # whose head .grad is None (that head tensor
                            # didn't influence the loss in the current batch).
                            backward_outs = []
                            backward_grads = []
                            for v_out, v_head in zip(c_out, head):
                                if v_head.grad is not None:
                                    backward_outs.append(v_out)
                                    backward_grads.append(v_head.grad)
                            if backward_outs:
                                torch.autograd.backward(
                                    backward_outs,
                                    grad_tensors=backward_grads,
                                    retain_graph=retain_inner,
                                )
                            # Zero the head tensors' .grad now that we've
                            # consumed them, so the next iteration of the
                            # main loop starts from a clean slate when those
                            # same leaf tensors are used as cache_in of a
                            # subsequent batch's decode.
                            for v in head:
                                if v.grad is not None:
                                    v.grad = torch.zeros_like(v.grad)
                            head = c_in

                    # Detach output cache for the next batch's input.  After
                    # detach the tensors are fresh leaves with requires_grad.
                    if new_cache is not None:
                        conv_cache = _detach_cache_dict(new_cache)
                    else:
                        conv_cache = None

                    cache_history.append((cache_in, cache_out))
                    if len(cache_history) > self.truncation_distance:
                        cache_history.pop(0)

                global_chunk_num += 1

        if torch.is_grad_enabled():
            out_grad = latents.grad
            if self.sp_world_size > 1 and self.sp_group is not None:
                if out_grad is None:
                    out_grad = torch.zeros_like(latents)
                out_grad = out_grad.contiguous()
                dist.all_reduce(out_grad, group=self.sp_group)
        else:
            out_grad = None

        if self.sp_world_size > 1 and self.sp_group is not None:
            dist.all_reduce(losses, group=self.sp_group)

        return losses.sum(), out_grad


def _exact_grad_cogvideox(vae, z, pixel_target, loss_fn=torch.nn.functional.mse_loss):
    """
    Full backprop through ``vae._decode`` (conv_cache carried across latent batches,
    not detached), matching diffusers ``AutoencoderKLCogVideoX._decode``.
    """
    z = z.clone().detach().requires_grad_(True)
    decoded = vae._decode(z).sample
    b_, c3, tp, hp, wp = decoded.shape
    pred = decoded.permute(0, 2, 1, 3, 4).reshape(b_ * tp, c3, hp, wp)
    tgt = pixel_target.permute(0, 2, 1, 3, 4).reshape(b_ * tp, c3, hp, wp)
    loss = loss_fn(pred, tgt)
    loss.backward()
    return loss.item(), z.grad.clone()


if __name__ == '__main__':
    # Measures the exact vs chopgrad gradient discrepancy at each truncation
    # distance and saves a two-panel bias plot.
    #
    # --lat-frames must be of the form 1 + 2*k (odd) for CogVideoX batching.
    #
    # Run from the repo root:
    #   python -m chopgrad.cogvideox [--model THUDM/CogVideoX-2b] [--device cuda:0]
    #       [--max-depth 5] [--lat-frames 9] [--lat-h 8] [--lat-w 16]
    #       [--out cogvideox_chopgrad_bias.png]
    import argparse
    import sys
    from pathlib import Path

    import torch.nn.functional as F

    _repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_repo / 'examples'))
    from common import save_chopgrad_truncation_bias_plot, sweep_truncation_chopgrad_bias

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--model',
        default='THUDM/CogVideoX-2b',
        help='Diffusers repo id containing a ``vae`` subfolder',
    )
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max-depth', type=int, default=5)
    parser.add_argument(
        '--lat-frames',
        type=int,
        default=9,
        help='Latent temporal length; must be 1 + 2*k (odd) for CogVideoX batching',
    )
    parser.add_argument('--lat-h', type=int, default=16, help='Latent height')
    parser.add_argument('--lat-w', type=int, default=32, help='Latent width')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default='cogvideox_chopgrad_bias.png')
    args = parser.parse_args()

    from diffusers import AutoencoderKLCogVideoX

    device = args.device
    torch.manual_seed(args.seed)

    print(f'Loading VAE from {args.model} ...')
    vae = AutoencoderKLCogVideoX.from_pretrained(
        args.model, subfolder='vae', torch_dtype=torch.float32
    ).to(device).eval()

    lat_c = vae.config.latent_channels
    num_t = args.lat_frames
    z_ref = torch.randn(1, lat_c, num_t, args.lat_h, args.lat_w, device=device) * 0.1

    with torch.no_grad():
        pixel_shape = vae._decode(z_ref).sample.shape
    pixel_target = torch.randn(pixel_shape, device=device)

    print('Computing exact (full-backprop) gradient...')
    loss_exact, grad_exact = _exact_grad_cogvideox(vae, z_ref, pixel_target, loss_fn=F.mse_loss)
    print(f'  loss={loss_exact:.4f}  |grad|={grad_exact.norm():.4f}')

    fpl = int(getattr(vae.config, 'temporal_compression_ratio', 4))
    depths = list(range(args.max_depth + 1))

    def _impl_factory(d):
        return CogVideoXDiffusersChopgradImpl(
            vae=vae,
            loss_fn=F.mse_loss,
            num_windows=1,
            truncation_distance=d,
            latent_batch_size=vae.num_latent_frames_batch_size,
            frames_per_latent=fpl,
        )

    errors, cosine_dists = sweep_truncation_chopgrad_bias(
        device, depths, z_ref, pixel_target, grad_exact, _impl_factory
    )

    H_px = args.lat_h * CogVideoXDiffusersChopgradImpl.SPATIAL_SCALE
    W_px = args.lat_w * CogVideoXDiffusersChopgradImpl.SPATIAL_SCALE
    save_chopgrad_truncation_bias_plot(
        depths,
        errors,
        cosine_dists,
        suptitle=(
            f'Chopgrad bias (CogVideoX)  |  {num_t} latent frames  '
            f'{args.lat_h}\u00d7{args.lat_w} latent  ({H_px}\u00d7{W_px} px)'
        ),
        out_path=args.out,
    )
