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

"""Sequence-parallel helpers that gate xfuser imports behind a runtime flag.

xfuser is used only when ``ring_degree * ulysses_degree > 1``. Otherwise
plain ``torch.distributed`` is used and this module reports SP size 1 /
rank 0 so no xfuser import is needed.
"""

from __future__ import annotations

import torch.distributed as dist

_use_xfuser_sequence_parallel: bool = False


def configure_sequence_parallel_backend(use_xfuser: bool) -> None:
    """Call from ``init_distributed`` after deciding whether xfuser is active."""
    global _use_xfuser_sequence_parallel
    _use_xfuser_sequence_parallel = use_xfuser


def sequence_parallel_uses_xfuser() -> bool:
    """Return ``True`` when xfuser sequence parallelism is active."""
    return _use_xfuser_sequence_parallel


def get_sequence_parallel_world_size() -> int:
    """Return the SP group size (1 when SP is disabled)."""
    if not _use_xfuser_sequence_parallel:
        return 1
    from xfuser.core.distributed import get_sequence_parallel_world_size as _fn

    return _fn()


def get_sequence_parallel_rank() -> int:
    """Return the rank within the SP group (0 when SP is disabled)."""
    if not _use_xfuser_sequence_parallel:
        return 0
    from xfuser.core.distributed import get_sequence_parallel_rank as _fn

    return _fn()


def get_sp_device_group():
    """Return the xfuser SP process group, or ``None`` when SP degree is 1."""
    if not _use_xfuser_sequence_parallel:
        return None
    from xfuser.core.distributed import get_sp_group

    return get_sp_group().device_group


def maybe_init_torch_process_group() -> None:
    """NCCL process group for torch-only (no xfuser) multi-GPU."""
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
