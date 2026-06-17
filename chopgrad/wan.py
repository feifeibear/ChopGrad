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
Chopgrad implementations for Wan 2.1 / 2.2 VAEs.

Two backends are supported:
  - ``WanOriginalChopgradImpl``:  works with the unmodified ``WanVAE`` class from
      https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/vae.py
  - ``WanDiffusersChopgradImpl``: works with ``AutoencoderKLWan`` from diffusers.

Both share the same temporal BPTT logic (VACE-style rolling window) and spatial
tiling logic.  The only differences are how the per-frame pre-decode transform and
the feat-cache are accessed.

Temporal frame mapping (same for both):
  Latent frame 0  →  1 pixel frame  (causal first-frame handling)
  Latent frame i  →  4 pixel frames  (for i > 0)
"""

import math
import torch
import torch.distributed as dist

from chopgrad.common import BaseChopgradImpl, BufferedChunk, _detach_cache_list


class _WanChopgradBase(BaseChopgradImpl):
    """Shared chopgrad logic for Wan VAE backends.

    Subclasses must implement the four abstract helpers below.
    """

    SPATIAL_SCALE = 8

    # ------------------------------------------------------------------
    # Abstract interface – override in subclasses
    # ------------------------------------------------------------------

    def _init_cache(self):
        """Reset the decoder feat-cache to its initial (all-None) state."""
        raise NotImplementedError

    def _get_feat_map(self):
        """Return the current feat-cache list (list of tensors / None)."""
        raise NotImplementedError

    def _set_feat_map(self, feat_map):
        """Set the decoder feat-cache list."""
        raise NotImplementedError

    def _pre_decode(self, z_frame):
        """
        Apply the model-specific pre-decoder transform to a single latent frame.

        Args:
            z_frame: ``(b, c_latent, 1, tile_h, tile_w)``
        Returns:
            ``(b, c_latent, 1, tile_h, tile_w)`` ready for the decoder.
        """
        raise NotImplementedError

    def _decode_frame(self, x_frame, is_first: bool):
        """
        Decode one pre-processed latent frame using the current feat-cache.

        The feat-cache is updated in-place during this call; callers read back
        the updated cache via :meth:`_get_feat_map` afterwards.

        Args:
            x_frame:  ``(b, c_latent, 1, tile_h, tile_w)``
            is_first: True for the very first frame of a spatial tile.
        Returns:
            ``(b, 3, t_out, tile_h * 8, tile_w * 8)``
            where ``t_out == 1`` for the first frame and ``4`` for all subsequent.
        """
        raise NotImplementedError

    def _finalize(self):
        """Called once after all spatial tiles are processed (e.g. clear_cache)."""
        pass

    # ------------------------------------------------------------------
    # Temporal frame → pixel frame mapping
    # ------------------------------------------------------------------

    @staticmethod
    def _pixel_range(i: int):
        """Return (t0, tf) pixel frame slice for latent frame index i."""
        if i == 0:
            return 0, 1
        return 4 * (i - 1) + 1, 4 * i + 1

    # ------------------------------------------------------------------
    # Core __call__
    # ------------------------------------------------------------------

    def __call__(self, latents: torch.Tensor, pixel_target: torch.Tensor):
        """Compute the pixel-wise loss with truncated BPTT through the Wan decoder.

        Args:
            latents: ``(b, c, t, h, w)`` latent tensor in the normalisation
                expected by the VAE's decode method.
            pixel_target: ``(b, 3, t_pixel, H, W)`` reference pixel tensor.

        Returns:
            ``(loss, grad_wrt_latents)`` – grad is ``None`` when grad is disabled.
        """
        device = latents.device
        b, c, num_t, h, w = latents.shape

        # Detach and re-leaf the latent so we can collect .grad on it.
        latents = latents.clone().detach().to(self.vae.dtype if hasattr(self.vae, 'dtype') else latents.dtype)
        if torch.is_grad_enabled():
            latents.requires_grad_(True)

        nw = self._auto_num_windows(h, w)
        buf_h = self.buffer_h if nw > 1 else 0
        buf_w = self.buffer_w if nw > 1 else 0
        window_h = math.ceil(h / nw)
        window_w = math.ceil(w / nw)

        global_chunk_num = 0
        total_chunks = nw * nw
        losses = torch.zeros(total_chunks, dtype=torch.float, device=device)

        for h_start in range(0, h, window_h):
            for w_start in range(0, w, window_w):
                if (global_chunk_num % self.sp_world_size) != self.sp_rank:
                    global_chunk_num += 1
                    continue

                # ---- per-tile temporal loop ----
                self._init_cache()
                cache_history = []   # list of (cache_input, cache_output) pairs

                for i in range(num_t):
                    # --- grab spatial tile for this temporal frame ---
                    z_frame, (lh0, lhf, lw0, lwf) = BufferedChunk.apply(
                        latents, i, i + 1,
                        h_start, w_start,
                        window_h, window_w,
                        buf_h, buf_w,
                    )

                    # The feat-cache at this point has already been detached
                    # (or is the initial None-filled list for i==0).
                    # We take a snapshot of it as the "input cache" for this frame.
                    cache_in = list(self._get_feat_map())  # shallow copy of list

                    # Pre-decode transform (scale + conv2 for original, post_quant_conv for diffusers)
                    x_frame = self._pre_decode(z_frame)

                    # Decode – feat-cache is mutated in-place
                    out = self._decode_frame(x_frame, is_first=(i == 0))

                    # Snapshot the updated cache (still in the computation graph)
                    cache_out = list(self._get_feat_map())

                    # Detach cache for next frame (truncating the gradient path)
                    detached_for_next = _detach_cache_list(cache_out)
                    self._set_feat_map(list(detached_for_next))

                    # --- compute loss on the inner spatial window ---
                    t0, tf = self._pixel_range(i)
                    y0 = h_start * self.SPATIAL_SCALE
                    yf = y0 + window_h * self.SPATIAL_SCALE
                    x0_px = w_start * self.SPATIAL_SCALE
                    xf_px = x0_px + window_w * self.SPATIAL_SCALE

                    # out: (b, 3, t_out, tile_h_px, tile_w_px)
                    # inner crop in pixel space
                    pred = out[:, :, :, lh0 * self.SPATIAL_SCALE : lhf * self.SPATIAL_SCALE,
                                        lw0 * self.SPATIAL_SCALE : lwf * self.SPATIAL_SCALE]
                    target = pixel_target[:, :, t0:tf, y0:yf, x0_px:xf_px]

                    # Reshape to (N, C, H, W) for loss_fn: treat (b, t) as batch
                    # pred: (b, 3, t_out, h_px, w_px) → (b*t_out, 3, h_px, w_px)
                    pred_2d = pred.permute(0, 2, 1, 3, 4).reshape(-1, pred.shape[1], pred.shape[3], pred.shape[4])
                    target_2d = target.permute(0, 2, 1, 3, 4).reshape(-1, target.shape[1], target.shape[3], target.shape[4])

                    frame_loss = self.loss_fn(pred_2d, target_2d).mean()
                    scale_factor = math.prod(target.shape) / math.prod(pixel_target.shape)
                    frame_loss = frame_loss * scale_factor
                    losses[global_chunk_num] = losses[global_chunk_num] + frame_loss.item()

                    # --- BPTT ---
                    if torch.is_grad_enabled():
                        depth = self.truncation_distance
                        # retain_graph only when we have history to propagate through
                        retain = depth > 0
                        frame_loss.backward(retain_graph=retain)

                        # Propagate gradients through cache history (up to depth steps)
                        head = cache_in  # input cache to the current frame (detached leaf)
                        for j, (c_in, c_out) in enumerate(reversed(cache_history)):
                            retain_inner = j != (depth - 1)
                            # Zero out any stale gradients on c_out tensors.
                            # Unconditional write avoids reading .grad on non-leaf tensors
                            # (which triggers a PyTorch warning and returns None anyway).
                            for v in c_out:
                                if isinstance(v, torch.Tensor):
                                    v.grad = None
                            # Allow None entries so grad_tensors and out_tensors stay
                            # the same length (torch.autograd.backward treats None as zero).
                            grad_tensors = [v.grad for v in head if isinstance(v, torch.Tensor)]
                            out_tensors = [v for v in c_out if isinstance(v, torch.Tensor)]
                            if out_tensors:
                                torch.autograd.backward(
                                    out_tensors,
                                    grad_tensors=grad_tensors,
                                    retain_graph=retain_inner,
                                )
                            for v in head:
                                if isinstance(v, torch.Tensor) and v.grad is not None:
                                    v.grad = torch.zeros_like(v.grad)
                            head = c_in

                    cache_history.append((cache_in, cache_out))
                    if len(cache_history) > self.truncation_distance:
                        cache_history.pop(0)

                global_chunk_num += 1

        self._finalize()

        if torch.is_grad_enabled():
            out_grad = latents.grad
            if self.sp_world_size > 1 and self.sp_group is not None:
                if out_grad is None:
                    out_grad = torch.zeros_like(latents)
                dist.all_reduce(out_grad, group=self.sp_group)
        else:
            out_grad = None

        if self.sp_world_size > 1 and self.sp_group is not None:
            dist.all_reduce(losses, group=self.sp_group)

        return losses.sum(), out_grad


# ---------------------------------------------------------------------------
# Wan Original VAE backend
# ---------------------------------------------------------------------------

class WanOriginalChopgradImpl(_WanChopgradBase):
    """Chopgrad for the unmodified ``WanVAE`` from the Wan 2.1 repository.

    Accesses ``vae.model._feat_map``, ``vae.model.conv2``, and
    ``vae.model.decoder`` directly without modifications to the VAE source.

    Latents passed to ``__call__`` must be in normalised space (the output of
    ``WanVAE.encode``). The inverse normalisation is applied before decoding,
    matching ``WanVAE.decode``.
    """

    def _init_cache(self):
        self.vae.model.clear_cache()

    def _get_feat_map(self):
        return self.vae.model._feat_map

    def _set_feat_map(self, feat_map):
        self.vae.model._feat_map = feat_map

    def _pre_decode(self, z_frame):
        # Un-normalise: z_raw = z_normalised * std + mean
        # vae.scale = [mean, 1/std]  →  z_raw = z / (1/std) + mean = z * std + mean
        scale = self.vae.scale
        if isinstance(scale[0], torch.Tensor):
            z_dim = scale[0].shape[0]
            z_raw = (z_frame / scale[1].view(1, z_dim, 1, 1, 1)
                     + scale[0].view(1, z_dim, 1, 1, 1))
        else:
            z_raw = z_frame / scale[1] + scale[0]
        # conv2 is a 1×1×1 causal conv with no temporal dependency
        return self.vae.model.conv2(z_raw)

    def _decode_frame(self, x_frame, is_first: bool):
        # Reset the feature-index counter before each frame.
        # Decoder3d.forward creates a local copy of feat_cache and returns the
        # updated copy as its second return value.  We must capture it and write
        # it back to _feat_map so that _get_feat_map() sees the new tensors.
        self.vae.model._conv_idx = [0]
        out, feat_cache = self.vae.model.decoder(
            x_frame,
            feat_cache=self.vae.model._feat_map,
            feat_idx=self.vae.model._conv_idx,
        )
        self.vae.model._feat_map = feat_cache
        return out

    def _finalize(self):
        self.vae.model.clear_cache()


# ---------------------------------------------------------------------------
# Wan Diffusers VAE backend
# ---------------------------------------------------------------------------

class WanDiffusersChopgradImpl(_WanChopgradBase):
    """Chopgrad for ``AutoencoderKLWan`` from diffusers.

    Accesses ``vae._feat_map``, ``vae.post_quant_conv``, and ``vae.decoder``
    directly without modifications to the diffusers source.

    Latents passed to ``__call__`` should already be scaled for ``vae.decode``
    (i.e. divided by ``scaling_factor``). ``post_quant_conv`` is applied here
    per-frame, replicating the internal transform of ``vae.decode``.
    """

    def _init_cache(self):
        self.vae.clear_cache()

    def _get_feat_map(self):
        return self.vae._feat_map

    def _set_feat_map(self, feat_map):
        self.vae._feat_map = feat_map

    def _pre_decode(self, z_frame):
        return self.vae.post_quant_conv(z_frame)

    def _decode_frame(self, x_frame, is_first: bool):
        # The diffusers WanDecoder3d.forward mutates feat_cache IN-PLACE and
        # returns only the output tensor (unlike the original Wan VAE Decoder3d
        # which creates a local copy and returns a (output, feat_cache) tuple).
        # So _feat_map is already updated after this call; no reassignment needed.
        self.vae._conv_idx = [0]
        return self.vae.decoder(
            x_frame,
            feat_cache=self.vae._feat_map,
            feat_idx=self.vae._conv_idx,
            first_chunk=is_first,
        )

    def _finalize(self):
        self.vae.clear_cache()

# ---------------------------------------------------------------------------
# Gradient-bias diagnostic
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    # Measures the discrepancy between the exact gradient (full temporal backprop
    # through the decoder cache) and the chopgrad approximation at increasing
    # truncation distances, then saves a two-panel plot.
    #
    # Run with:
    #   python wan.py [--model MODEL_ID] [--device cuda:0] [--max-depth 5]
    #                 [--lat-frames 5] [--lat-h 8] [--lat-w 16] [--out bias.png]
    import argparse
    import sys
    from pathlib import Path

    import torch.nn.functional as F

    _repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_repo / 'examples'))
    from common import save_chopgrad_truncation_bias_plot, sweep_truncation_chopgrad_bias

    parser = argparse.ArgumentParser()
    parser.add_argument('--model',      default='Wan-AI/Wan2.1-T2V-1.3B-Diffusers')
    parser.add_argument('--device',     default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max-depth',  type=int, default=5)
    parser.add_argument('--lat-frames', type=int, default=5,
                        help='Number of latent temporal frames (keep small for full backprop)')
    parser.add_argument('--lat-h',      type=int, default=16,  help='Latent height')
    parser.add_argument('--lat-w',      type=int, default=32, help='Latent width')
    parser.add_argument('--seed',       type=int, default=0)
    parser.add_argument('--out',        default='chopgrad_bias.png')
    args = parser.parse_args()

    from diffusers import AutoencoderKLWan

    device = args.device
    torch.manual_seed(args.seed)

    # ------------------------------------------------------------------ #
    # Data                                                                 #
    # Latent: (1, 16, T, H_lat, W_lat)                                    #
    # Pixel:  (1,  3, T_px, H_px, W_px)   T_px = 1 + 4*(T-1)             #
    # ------------------------------------------------------------------ #
    LAT_C   = 16
    num_t   = args.lat_frames
    num_px  = 1 + 4 * (num_t - 1)
    H_px    = args.lat_h * 8
    W_px    = args.lat_w * 8

    z_ref        = torch.randn(1, LAT_C, num_t, args.lat_h, args.lat_w, device=device) * 0.1
    pixel_target = torch.randn(1, 3,     num_px, H_px,      W_px,       device=device)

    # ------------------------------------------------------------------ #
    # Model                                                                #
    # ------------------------------------------------------------------ #
    print(f'Loading VAE from {args.model} ...')
    vae = AutoencoderKLWan.from_pretrained(
        args.model, subfolder='vae', torch_dtype=torch.float32
    ).to(device).eval()

    # ------------------------------------------------------------------ #
    # Exact (full-backprop) gradient                                       #
    #                                                                      #
    # Decode frame-by-frame without detaching the temporal feat-cache so  #
    # gradient flows through every causal dependency.                      #
    # ------------------------------------------------------------------ #
    def _exact_grad(vae, z, pixel_target):
        z = z.clone().detach().requires_grad_(True)
        b, c, nt, h, w = z.shape
        vae.clear_cache()
        outputs = []
        for i in range(nt):
            vae._conv_idx = [0]
            x = vae.post_quant_conv(z[:, :, i:i+1, :, :])
            out = vae.decoder(
                x,
                feat_cache=vae._feat_map,   # mutated in-place; NOT detached
                feat_idx=vae._conv_idx,
                first_chunk=(i == 0),
            )
            outputs.append(out)             # (b, 3, t_out, H, W)
        decoded = torch.cat(outputs, dim=2) # (b, 3, T_px, H, W)
        b_, c3, tp, hp, wp = decoded.shape
        pred = decoded.permute(0, 2, 1, 3, 4).reshape(b_ * tp, c3, hp, wp)
        tgt  = pixel_target.permute(0, 2, 1, 3, 4).reshape(b_ * tp, c3, hp, wp)
        loss = F.mse_loss(pred, tgt)
        loss.backward()
        vae.clear_cache()
        return loss.item(), z.grad.clone()

    print('Computing exact (full-backprop) gradient...')
    loss_exact, grad_exact = _exact_grad(vae, z_ref, pixel_target)
    print(f'  loss={loss_exact:.4f}  |grad|={grad_exact.norm():.4f}')

    # ------------------------------------------------------------------ #
    # Chopgrad at each truncation distance                                 #
    # ------------------------------------------------------------------ #
    depths = list(range(args.max_depth + 1))

    def _impl_factory(d):
        return WanDiffusersChopgradImpl(
            vae=vae,
            loss_fn=F.mse_loss,
            num_windows=1,
            truncation_distance=d,
        )

    errors, cosine_dists = sweep_truncation_chopgrad_bias(
        device, depths, z_ref, pixel_target, grad_exact, _impl_factory
    )

    save_chopgrad_truncation_bias_plot(
        depths,
        errors,
        cosine_dists,
        suptitle=(
            f'Chopgrad bias  |  {num_t} latent frames  '
            f'{args.lat_h}\u00d7{args.lat_w} latent  ({H_px}\u00d7{W_px} px)'
        ),
        out_path=args.out,
    )
