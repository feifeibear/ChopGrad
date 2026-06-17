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

"""Checkpoint utilities for LTX-2.3 (prompt_adaln tensor naming); shared by SP and plain loads."""


def materialize_meta_params_from_renamed_checkpoint(model, model_id, subfolder, rename_map):
    """Patch meta-device parameters after ``from_pretrained`` using alternate checkpoint key names."""
    import json
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file as safe_load

    def _meta_named_tensors(m):
        for n, p in m.named_parameters():
            if p.is_meta:
                yield n, p
        for n, b in m.named_buffers():
            if b.is_meta:
                yield n, b

    meta_items = list(_meta_named_tensors(model))
    if not meta_items:
        return

    ckpt_name_for = {}
    for our_name, _ in meta_items:
        for our_prefix, ckpt_prefix in rename_map.items():
            if our_name.startswith(our_prefix):
                ckpt_name_for[our_name] = ckpt_prefix + our_name[len(our_prefix) :]
                break
        else:
            raise RuntimeError(
                f"unmapped meta parameter {our_name!r}: not covered by any rename in {rename_map}"
            )

    try:
        idx_path = hf_hub_download(
            model_id,
            f"{subfolder}/diffusion_pytorch_model.safetensors.index.json",
        )
        weight_map = json.load(open(idx_path))["weight_map"]
        shards_needed = sorted({weight_map[c] for c in ckpt_name_for.values()})
    except Exception:
        shards_needed = ["diffusion_pytorch_model.safetensors"]

    patch_state = {}
    for shard in shards_needed:
        shard_path = hf_hub_download(model_id, f"{subfolder}/{shard}")
        shard_sd = safe_load(shard_path)
        for our_name, ckpt_name in ckpt_name_for.items():
            if ckpt_name in shard_sd:
                patch_state[our_name] = shard_sd[ckpt_name]

    missing_keys = [n for n in ckpt_name_for if n not in patch_state]
    if missing_keys:
        raise RuntimeError(
            "could not find these checkpoint tensors for meta-param patching: "
            + ", ".join(f"{n} -> {ckpt_name_for[n]}" for n in missing_keys)
        )

    model.load_state_dict(patch_state, strict=False, assign=True)

    still_meta = [n for n, p in _meta_named_tensors(model)]
    if still_meta:
        raise RuntimeError(f"meta parameters remaining after patch: {still_meta}")
