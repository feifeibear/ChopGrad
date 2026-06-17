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
Top-level ``ChopGrad`` module and implementation factory.

Usage::

    from chopgrad import ChopGrad
    import torch.nn.functional as F

    chopgrad = ChopGrad(
        vae=vae,
        loss_fn=F.mse_loss,        # or lpips, DISTS, etc.
        vae_type='auto',           # or 'wan_original', 'wan_diffusers', ...
        num_windows=2,             # spatial tiles per axis (None = auto)
        truncation_distance=1,     # BPTT depth for causal models
    )

    # In your training loop:
    loss = chopgrad(latent_pred, hq_video)  # differentiable w.r.t. latent_pred
    loss.backward()
"""

import torch
import torch.nn as nn
from typing import Callable, Optional


# ---------------------------------------------------------------------------
# VAE type detection helpers
# ---------------------------------------------------------------------------

def _class_name(obj) -> str:
    return type(obj).__name__


def _detect_vae_type(vae) -> str:
    """
    Try to infer the VAE backend from the class hierarchy.

    Recognised backends:
      ``wan_original``    – ``WanVAE`` (original Wan 2.1 repository)
      ``wan_diffusers``   – ``AutoencoderKLWan`` (diffusers)
      ``cogvideox``       – ``AutoencoderKLCogVideoX`` (diffusers)
      ``ltx``             – ``AutoencoderKLLTXVideo`` or ``AutoencoderKLLTX2Video``
                            (diffusers). Both share the same decoder API
                            (``decoder(z, temb, causal=None)``) and the same
                            ``(N_lat - 1) * S + 1`` temporal pixel mapping with
                            ``decoder_causal=False``, so the LTX backend works
                            transparently for both LTX-1.0 and LTX-2.x.
    """
    name = _class_name(vae)
    qualnames = {c.__name__ for c in type(vae).__mro__}

    if "WanVAE" in qualnames and not name.startswith("Autoencoder"):
        return "wan_original"
    if "AutoencoderKLWan" in qualnames:
        return "wan_diffusers"
    if "AutoencoderKLCogVideoX" in qualnames:
        return "cogvideox"
    if "AutoencoderKLLTXVideo" in qualnames or "AutoencoderKLLTX2Video" in qualnames:
        return "ltx"

    raise ValueError(
        f"Cannot auto-detect VAE type for {name!r}.  "
        "Pass vae_type= explicitly: one of 'wan_original', 'wan_diffusers', "
        "'cogvideox', 'ltx'."
    )


def _build_implementation(
    vae,
    vae_type: str,
    loss_fn: Callable,
    sp_rank: int,
    sp_group,
    sp_world_size: int,
    num_windows: Optional[int],
    truncation_distance: int,
    buffer_h: int,
    buffer_w: int,
    **extra_kwargs,
):
    """Instantiate the backend-specific chopgrad implementation for ``vae_type``."""
    common_kw = dict(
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

    if vae_type == "wan_original":
        from .wan import WanOriginalChopgradImpl
        return WanOriginalChopgradImpl(**common_kw)

    if vae_type == "wan_diffusers":
        from .wan import WanDiffusersChopgradImpl
        return WanDiffusersChopgradImpl(**common_kw)

    if vae_type == "cogvideox":
        from .cogvideox import CogVideoXDiffusersChopgradImpl
        cogvx_kw = {
            "latent_batch_size": extra_kwargs.get("latent_batch_size", 2),
            "frames_per_latent": extra_kwargs.get(
                "frames_per_latent",
                int(getattr(vae.config, "temporal_compression_ratio", 4)),
            ),
        }
        return CogVideoXDiffusersChopgradImpl(**common_kw, **cogvx_kw)

    if vae_type == "ltx":
        from .ltx import LTXDiffusersChopgradImpl
        # LTX has no causal cache, but truncation_distance is still meaningful:
        # it sets the temporal buffer (latent frames of context per side) used
        # by the temporal tiling in ``LTXDiffusersChopgradImpl``.
        ltx_kw = {
            "temb": extra_kwargs.get("temb", None),
            "spatial_scale": extra_kwargs.get("spatial_scale", None),
            "temporal_scale": extra_kwargs.get("temporal_scale", None),
            "temporal_window": extra_kwargs.get("temporal_window", 1),
        }
        return LTXDiffusersChopgradImpl(**common_kw, **ltx_kw)

    raise ValueError(
        f"Unknown vae_type {vae_type!r}.  Expected one of: "
        "'wan_original', 'wan_diffusers', 'cogvideox', 'ltx'."
    )


# ---------------------------------------------------------------------------
# Custom autograd function that injects pre-computed gradients
# ---------------------------------------------------------------------------

class _GradInjector(torch.autograd.Function):
    """Inject a pre-computed gradient tensor into the PyTorch autograd graph.

    VAE decode, pixel loss, and BPTT are performed outside this function in
    normal (grad-enabled) context. This function connects the pre-computed
    ``grads`` to the original ``latents`` leaf so that ``loss.backward()``
    propagates the correct gradients.
    """

    @staticmethod
    def forward(ctx, latents, grads, loss_val):
        # grads and loss_val are treated as constants in the forward graph;
        # the backward returns grads as the gradient for latents.
        ctx.save_for_backward(grads)
        return loss_val

    @staticmethod
    def backward(ctx, grad_output):
        (grads,) = ctx.saved_tensors
        if grads is not None:
            return grads * grad_output, None, None
        return None, None, None


# ---------------------------------------------------------------------------
# Public Module
# ---------------------------------------------------------------------------

class ChopGrad(nn.Module):
    """Memory-efficient pixel-wise VAE loss for video diffusion model training.

    Decodes latents in spatial tiles while propagating gradients through the
    decoder's temporal causal cache via truncated BPTT, avoiding the activation
    memory cost of decoding inside a training step.

    Supported VAEs:

    - Wan 2.1 / 2.2 (original repository VAE and diffusers ``AutoencoderKLWan``)
    - CogVideoX (diffusers ``AutoencoderKLCogVideoX``)
    - LTX 2.3 (diffusers ``AutoencoderKLLTXVideo``)

    Args:
        vae: The VAE object. Must not be modified.
        loss_fn: Callable ``(pred, target) -> loss`` where both tensors have
            shape ``(N, C, H, W)``. Common choices: ``F.mse_loss``,
            ``lpips.LPIPS(net='vgg')``, a DISTS instance, etc.
        vae_type: Backend to use. ``'auto'`` (default) infers the type from
            the VAE class name. Explicit values: ``'wan_original'``,
            ``'wan_diffusers'``, ``'cogvideox'``, ``'ltx'``.
        sp_rank: Rank within a sequence-parallel group (0 = no parallelism).
        sp_group: ``torch.distributed`` process group for SP (None = single GPU).
        sp_world_size: Size of the SP group.
        num_windows: Spatial tiles per axis; ``None`` auto-selects based on
            decoded resolution.
        truncation_distance: BPTT depth for causal decoders (Wan, CogVideoX).
            0 disables cache backprop; 1 (default) propagates one step back
            per latent frame.
        buffer_h: Latent-space spatial overlap on each H-side (default 2).
        buffer_w: Latent-space spatial overlap on each W-side (default 2).
        **extra_kwargs: Backend-specific parameters (e.g. ``latent_batch_size``
            for CogVideoX, ``temb`` for LTX).

    Example::

        import torch.nn.functional as F
        chopgrad = ChopGrad(vae, loss_fn=F.mse_loss)
        loss = chopgrad(latent_pred, pixel_target)
        loss.backward()
        optimizer.step()
    """

    def __init__(
        self,
        vae,
        loss_fn: Callable,
        vae_type: str = "auto",
        sp_rank: int = 0,
        sp_group=None,
        sp_world_size: int = 1,
        num_windows: Optional[int] = None,
        truncation_distance: int = 1,
        buffer_h: int = 2,
        buffer_w: int = 2,
        **extra_kwargs,
    ):
        super().__init__()

        if vae_type == "auto":
            vae_type = _detect_vae_type(vae)

        self._impl = _build_implementation(
            vae=vae,
            vae_type=vae_type,
            loss_fn=loss_fn,
            sp_rank=sp_rank,
            sp_group=sp_group,
            sp_world_size=sp_world_size,
            num_windows=num_windows,
            truncation_distance=truncation_distance,
            buffer_h=buffer_h,
            buffer_w=buffer_w,
            **extra_kwargs,
        )
        self.vae_type = vae_type

    def forward(
        self,
        latents: torch.Tensor,
        pixel_target: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the pixel-wise VAE loss and return a differentiable scalar.

        Args:
            latents: ``(b, c, t, h, w)`` latent tensor in the VAE's expected
                input scale for decoding.
            pixel_target: ``(b, 3, t_pixel, H, W)`` reference pixel tensor.

        Returns:
            Scalar loss tensor, differentiable w.r.t. ``latents``.
        """
        # The implementation runs the VAE decode and BPTT *here*, in the normal
        # (grad-enabled) context.  It returns the accumulated loss scalar and the
        # gradient of that loss w.r.t. latents (computed internally via backward).
        loss_val, grads = self._impl(latents, pixel_target)

        if grads is not None and latents.requires_grad:
            # Inject the pre-computed gradient into the autograd graph so that
            # a subsequent loss.backward() correctly sets latents.grad.
            return _GradInjector.apply(latents, grads, loss_val)

        return loss_val
