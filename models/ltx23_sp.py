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

"""Sequence-parallel LTX-2.3 transformer (Ulysses/Ring via yunchang LongContextAttention)."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from diffusers import LTX2VideoTransformer3DModel
from diffusers.models.transformers.transformer_ltx2 import (
    LTX2AudioVideoAttnProcessor,
    apply_interleaved_rotary_emb,
    apply_split_rotary_emb,
    AudioVisualModelOutput,
)
from diffusers.utils import USE_PEFT_BACKEND, scale_lora_layers, unscale_lora_layers
from .distributed_env import get_sequence_parallel_rank, get_sequence_parallel_world_size
from yunchang import LongContextAttention

from .collect_sp import CollectSp
from .ltx23_meta import materialize_meta_params_from_renamed_checkpoint

logger = logging.getLogger(__name__)


class SpLTX2VideoAttnProcessor(LTX2AudioVideoAttnProcessor):
    """
    LTX-2 video self-attention processor with Ulysses/Ring sequence parallelism.

    Plugged into the per-block ``attn1`` on the video branch only.  Audio
    ``attn1`` keeps its default processor (the audio sequence is tiny, and is
    never sharded).  Cross-attention (``attn2``, audio<->video) also keeps its
    default processor; queries are this rank's local video chunk and K/V are
    fully replicated, so per-rank attention produces correctly-sharded output.

    For self-attention we slice ``query_rotary_emb`` to this rank's window
    (matching the SP processor in train_ltx.py) and dispatch to yunchang's
    ``LongContextAttention`` (the fused Ulysses+Ring attention).  With
    ``ULYSSES_SIZE = RING_SIZE = 1`` this degrades to plain local SDPA, but the
    code path is structured so we can scale SP up by changing only the top-of-
    file constants.
    """

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        query_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        key_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        # Cross-attention (encoder_hidden_states is not None): defer to the
        # default LTX-2 processor.  Queries are this rank's local chunk; K/V
        # come from the full (replicated) text/audio context.
        if encoder_hidden_states is not None:
            return super().__call__(
                attn, hidden_states, encoder_hidden_states, attention_mask,
                query_rotary_emb, key_rotary_emb,
            )

        assert attention_mask is None, "self-attention masks not supported in the SP path"
        hidden_states = hidden_states.to(torch.bfloat16)

        sp_size = get_sequence_parallel_world_size()
        sp_rank = get_sequence_parallel_rank()
        batch_size, local_seq_len, _ = hidden_states.shape

        # LTX-2 supports per-head gates ('to_gate_logits') on the OUTPUT of
        # attention.  Compute the gate logits on this rank's local hidden
        # states (the gate is purely per-token, no cross-token interaction).
        if attn.to_gate_logits is not None:
            gate_logits = attn.to_gate_logits(hidden_states)
        else:
            gate_logits = None

        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        # qk_norm acts on the flat (B, S, heads*head_dim) tensor, before head
        # unflatten — same convention as the default processor.
        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if query_rotary_emb is not None:
            # query_rotary_emb is computed once at the top of the transformer
            # forward, on the FULL video-token sequence.  Slice to this rank's
            # window.
            cos, sin = query_rotary_emb
            total_len = local_seq_len * sp_size
            if cos.shape[1] < total_len:
                pad_size = total_len - cos.shape[1]
                cos_pad = torch.ones(
                    cos.shape[0], pad_size, *cos.shape[2:],
                    dtype=cos.dtype, device=cos.device,
                )
                sin_pad = torch.zeros(
                    sin.shape[0], pad_size, *sin.shape[2:],
                    dtype=sin.dtype, device=sin.device,
                )
                cos = torch.cat([cos, cos_pad], dim=1)
                sin = torch.cat([sin, sin_pad], dim=1)

            cos_local = cos[:, sp_rank * local_seq_len:(sp_rank + 1) * local_seq_len]
            sin_local = sin[:, sp_rank * local_seq_len:(sp_rank + 1) * local_seq_len]
            freqs_local = (cos_local, sin_local)

            if attn.rope_type == "interleaved":
                query = apply_interleaved_rotary_emb(query, freqs_local)
                key = apply_interleaved_rotary_emb(key, freqs_local)
            elif attn.rope_type == "split":
                query = apply_split_rotary_emb(query, freqs_local)
                key = apply_split_rotary_emb(key, freqs_local)
            else:
                raise NotImplementedError(f"Unknown rope_type {attn.rope_type!r}")

        # Unflatten heads for the attention fn.
        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        hidden_states = LongContextAttention()(
            query, key, value, dropout_p=0.0,
        )
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)

        if gate_logits is not None:
            # Apply per-head gates.  The factor of 2.0 mirrors the default
            # processor — if gate_logits are zero-initialized the gates start
            # at 1, so the gated attn output equals the raw attn output.
            hidden_states = hidden_states.unflatten(2, (attn.heads, -1))
            gates = 2.0 * torch.sigmoid(gate_logits)
            hidden_states = hidden_states * gates.unsqueeze(-1)
            hidden_states = hidden_states.flatten(2, 3)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states

class SpLTX2VideoTransformer3DModel(LTX2VideoTransformer3DModel):
    """
    LTX-2 transformer with SP-aware video self-attention and a forward that
    shards the video token sequence across SP ranks.

    The audio path runs in full on every rank (sequences are tiny, 1 token).
    Cross-modality (a2v / v2a) attention is skipped via
    ``isolate_modalities=True`` in the caller.
    """

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        prompt_adaln_renames = kwargs.pop("prompt_adaln_renames", None)
        if prompt_adaln_renames is None:
            raise ValueError(
                "SpLTX2VideoTransformer3DModel.from_pretrained requires "
                "prompt_adaln_renames=<dict of prefix renames> (see train_ltx23.py)."
            )
        subfolder = kwargs.get("subfolder", "")
        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        materialize_meta_params_from_renamed_checkpoint(
            model, pretrained_model_name_or_path, subfolder, prompt_adaln_renames,
        )
        for b in model.transformer_blocks:
            b.attn1.set_processor(SpLTX2VideoAttnProcessor())
        return model

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        audio_encoder_hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        audio_timestep: Optional[torch.LongTensor] = None,
        sigma: Optional[torch.Tensor] = None,
        audio_sigma: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        audio_encoder_attention_mask: Optional[torch.Tensor] = None,
        num_frames: Optional[int] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        fps: float = 24.0,
        audio_num_frames: Optional[int] = None,
        video_coords: Optional[torch.Tensor] = None,
        audio_coords: Optional[torch.Tensor] = None,
        isolate_modalities: bool = True,
        spatio_temporal_guidance_blocks: Optional[List[int]] = None,
        perturbation_mask: Optional[torch.Tensor] = None,
        use_cross_timestep: bool = False,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
    ):
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                logger.warning(
                    "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
                )

        audio_timestep = audio_timestep if audio_timestep is not None else timestep
        audio_sigma = audio_sigma if audio_sigma is not None else sigma

        if encoder_attention_mask is not None and encoder_attention_mask.ndim == 2:
            encoder_attention_mask = (1 - encoder_attention_mask.to(hidden_states.dtype)) * -10000.0
            encoder_attention_mask = encoder_attention_mask.unsqueeze(1)

        if audio_encoder_attention_mask is not None and audio_encoder_attention_mask.ndim == 2:
            audio_encoder_attention_mask = (1 - audio_encoder_attention_mask.to(audio_hidden_states.dtype)) * -10000.0
            audio_encoder_attention_mask = audio_encoder_attention_mask.unsqueeze(1)

        batch_size = hidden_states.size(0)

        # 1. Rotary embeddings — computed on the FULL video-token sequence;
        # per-rank slicing happens inside SpLTX2VideoAttnProcessor.
        if video_coords is None:
            video_coords = self.rope.prepare_video_coords(
                batch_size, num_frames, height, width, hidden_states.device, fps=fps,
            )
        if audio_coords is None:
            audio_coords = self.audio_rope.prepare_audio_coords(
                batch_size, audio_num_frames, audio_hidden_states.device,
            )

        video_rotary_emb = self.rope(video_coords, device=hidden_states.device)
        audio_rotary_emb = self.audio_rope(audio_coords, device=audio_hidden_states.device)

        video_cross_attn_rotary_emb = self.cross_attn_rope(
            video_coords[:, 0:1, :], device=hidden_states.device,
        )
        audio_cross_attn_rotary_emb = self.cross_attn_audio_rope(
            audio_coords[:, 0:1, :], device=audio_hidden_states.device,
        )

        # 2. Project inputs.
        hidden_states = self.proj_in(hidden_states)
        audio_hidden_states = self.audio_proj_in(audio_hidden_states)

        # 3. Timestep / modulation embeddings.
        timestep_cross_attn_gate_scale_factor = (
            self.config.cross_attn_timestep_scale_multiplier / self.config.timestep_scale_multiplier
        )

        temb, embedded_timestep = self.time_embed(
            timestep.flatten(), batch_size=batch_size, hidden_dtype=hidden_states.dtype,
        )
        temb = temb.view(batch_size, -1, temb.size(-1))
        embedded_timestep = embedded_timestep.view(batch_size, -1, embedded_timestep.size(-1))

        temb_audio, audio_embedded_timestep = self.audio_time_embed(
            audio_timestep.flatten(), batch_size=batch_size, hidden_dtype=audio_hidden_states.dtype,
        )
        temb_audio = temb_audio.view(batch_size, -1, temb_audio.size(-1))
        audio_embedded_timestep = audio_embedded_timestep.view(batch_size, -1, audio_embedded_timestep.size(-1))

        if self.prompt_modulation:
            # LTX-2.3 path — requires ``sigma`` / ``audio_sigma``.
            if sigma is None:
                sigma = torch.zeros(batch_size, dtype=hidden_states.dtype, device=hidden_states.device)
            if audio_sigma is None:
                audio_sigma = sigma
            temb_prompt, _ = self.prompt_adaln(
                sigma.flatten(), batch_size=batch_size, hidden_dtype=hidden_states.dtype,
            )
            temb_prompt_audio, _ = self.audio_prompt_adaln(
                audio_sigma.flatten(), batch_size=batch_size, hidden_dtype=audio_hidden_states.dtype,
            )
            temb_prompt = temb_prompt.view(batch_size, -1, temb_prompt.size(-1))
            temb_prompt_audio = temb_prompt_audio.view(batch_size, -1, temb_prompt_audio.size(-1))
        else:
            temb_prompt = temb_prompt_audio = None

        video_ca_timestep = audio_sigma.flatten() if use_cross_timestep else timestep.flatten()
        if video_ca_timestep is None:
            video_ca_timestep = timestep.flatten()
        video_cross_attn_scale_shift, _ = self.av_cross_attn_video_scale_shift(
            video_ca_timestep, batch_size=batch_size, hidden_dtype=hidden_states.dtype,
        )
        video_cross_attn_a2v_gate, _ = self.av_cross_attn_video_a2v_gate(
            video_ca_timestep * timestep_cross_attn_gate_scale_factor,
            batch_size=batch_size, hidden_dtype=hidden_states.dtype,
        )
        video_cross_attn_scale_shift = video_cross_attn_scale_shift.view(
            batch_size, -1, video_cross_attn_scale_shift.shape[-1],
        )
        video_cross_attn_a2v_gate = video_cross_attn_a2v_gate.view(
            batch_size, -1, video_cross_attn_a2v_gate.shape[-1],
        )

        audio_ca_timestep = sigma.flatten() if use_cross_timestep else audio_timestep.flatten()
        if audio_ca_timestep is None:
            audio_ca_timestep = audio_timestep.flatten()
        audio_cross_attn_scale_shift, _ = self.av_cross_attn_audio_scale_shift(
            audio_ca_timestep, batch_size=batch_size, hidden_dtype=audio_hidden_states.dtype,
        )
        audio_cross_attn_v2a_gate, _ = self.av_cross_attn_audio_v2a_gate(
            audio_ca_timestep * timestep_cross_attn_gate_scale_factor,
            batch_size=batch_size, hidden_dtype=audio_hidden_states.dtype,
        )
        audio_cross_attn_scale_shift = audio_cross_attn_scale_shift.view(
            batch_size, -1, audio_cross_attn_scale_shift.shape[-1],
        )
        audio_cross_attn_v2a_gate = audio_cross_attn_v2a_gate.view(
            batch_size, -1, audio_cross_attn_v2a_gate.shape[-1],
        )

        # 4. Text projections (LTX-2.0 path; LTX-2.3 with use_prompt_embeddings
        # also still uses caption_projection).
        if self.config.use_prompt_embeddings:
            encoder_hidden_states = self.caption_projection(encoder_hidden_states)
            encoder_hidden_states = encoder_hidden_states.view(batch_size, -1, hidden_states.size(-1))

            audio_encoder_hidden_states = self.audio_caption_projection(audio_encoder_hidden_states)
            audio_encoder_hidden_states = audio_encoder_hidden_states.view(
                batch_size, -1, audio_hidden_states.size(-1),
            )

        # 5. STG bookkeeping (off by default; left for forward-compatibility).
        spatio_temporal_guidance_blocks = spatio_temporal_guidance_blocks or []
        if len(spatio_temporal_guidance_blocks) > 0 and perturbation_mask is None:
            perturbation_mask = torch.zeros((batch_size,))
        if perturbation_mask is not None and perturbation_mask.ndim == 1:
            perturbation_mask = perturbation_mask[:, None, None]
        all_perturbed = torch.all(perturbation_mask == 0) if perturbation_mask is not None else False
        stg_blocks = set(spatio_temporal_guidance_blocks)

        # BEGIN CHOPGRAD ADDITIONS — shard the video-token sequence across SP
        # ranks.  Audio tokens are left fully replicated (sequence is tiny).
        og_shape = hidden_states.shape
        chunks = torch.chunk(hidden_states, get_sequence_parallel_world_size(), dim=1)
        hidden_states = chunks[get_sequence_parallel_rank()]
        # END CHOPGRAD ADDITIONS

        for block_idx, block in enumerate(self.transformer_blocks):
            block_perturbation_mask = perturbation_mask if block_idx in stg_blocks else None
            block_all_perturbed = all_perturbed if block_idx in stg_blocks else False

            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states, audio_hidden_states = self._gradient_checkpointing_func(
                    block,
                    hidden_states,
                    audio_hidden_states,
                    encoder_hidden_states,
                    audio_encoder_hidden_states,
                    temb,
                    temb_audio,
                    video_cross_attn_scale_shift,
                    audio_cross_attn_scale_shift,
                    video_cross_attn_a2v_gate,
                    audio_cross_attn_v2a_gate,
                    temb_prompt,
                    temb_prompt_audio,
                    video_rotary_emb,
                    audio_rotary_emb,
                    video_cross_attn_rotary_emb,
                    audio_cross_attn_rotary_emb,
                    encoder_attention_mask,
                    audio_encoder_attention_mask,
                    None,  # self_attention_mask
                    None,  # audio_self_attention_mask
                    None,  # a2v_cross_attention_mask
                    None,  # v2a_cross_attention_mask
                    not isolate_modalities,
                    not isolate_modalities,
                    block_perturbation_mask,
                    block_all_perturbed,
                )
            else:
                hidden_states, audio_hidden_states = block(
                    hidden_states=hidden_states,
                    audio_hidden_states=audio_hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    audio_encoder_hidden_states=audio_encoder_hidden_states,
                    temb=temb,
                    temb_audio=temb_audio,
                    temb_ca_scale_shift=video_cross_attn_scale_shift,
                    temb_ca_audio_scale_shift=audio_cross_attn_scale_shift,
                    temb_ca_gate=video_cross_attn_a2v_gate,
                    temb_ca_audio_gate=audio_cross_attn_v2a_gate,
                    temb_prompt=temb_prompt,
                    temb_prompt_audio=temb_prompt_audio,
                    video_rotary_emb=video_rotary_emb,
                    audio_rotary_emb=audio_rotary_emb,
                    ca_video_rotary_emb=video_cross_attn_rotary_emb,
                    ca_audio_rotary_emb=audio_cross_attn_rotary_emb,
                    encoder_attention_mask=encoder_attention_mask,
                    audio_encoder_attention_mask=audio_encoder_attention_mask,
                    self_attention_mask=None,
                    audio_self_attention_mask=None,
                    a2v_cross_attention_mask=None,
                    v2a_cross_attention_mask=None,
                    use_a2v_cross_attention=not isolate_modalities,
                    use_v2a_cross_attention=not isolate_modalities,
                    perturbation_mask=block_perturbation_mask,
                    all_perturbed=block_all_perturbed,
                )

        # BEGIN CHOPGRAD ADDITIONS — gather the video tokens back to the full
        # sequence before the output projection.
        hidden_states = CollectSp.apply(hidden_states, og_shape)
        # END CHOPGRAD ADDITIONS

        # 6. Output norm + projection (video and audio).
        scale_shift_values = self.scale_shift_table[None, None] + embedded_timestep[:, :, None]
        shift, scale = scale_shift_values[:, :, 0], scale_shift_values[:, :, 1]

        hidden_states = self.norm_out(hidden_states)
        hidden_states = hidden_states * (1 + scale) + shift
        output = self.proj_out(hidden_states)

        audio_scale_shift_values = self.audio_scale_shift_table[None, None] + audio_embedded_timestep[:, :, None]
        audio_shift, audio_scale = audio_scale_shift_values[:, :, 0], audio_scale_shift_values[:, :, 1]

        audio_hidden_states = self.audio_norm_out(audio_hidden_states)
        audio_hidden_states = audio_hidden_states * (1 + audio_scale) + audio_shift
        audio_output = self.audio_proj_out(audio_hidden_states)

        if USE_PEFT_BACKEND:
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output, audio_output)
        return AudioVisualModelOutput(sample=output, audio_sample=audio_output)
