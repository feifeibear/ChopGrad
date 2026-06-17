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

"""Autograd function for gathering SP sequence shards after transformer blocks."""

import torch
import torch.distributed as dist

from .distributed_env import (
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    get_sp_device_group,
)


class CollectSp(torch.autograd.Function):
    """All-reduce gather of sequence shards for the final norm / projection."""

    @staticmethod
    def forward(ctx, hidden_states_chunk, og_shape):
        sp_size = get_sequence_parallel_world_size()
        if sp_size == 1:
            return hidden_states_chunk

        out = torch.zeros(
            og_shape, dtype=hidden_states_chunk.dtype, device=hidden_states_chunk.device
        )
        chunk_size = og_shape[1] // sp_size
        start_idx = get_sequence_parallel_rank() * chunk_size
        out[:, start_idx : start_idx + hidden_states_chunk.shape[1], ...] = (
            hidden_states_chunk
        )
        dist.all_reduce(out, group=get_sp_device_group())
        return out

    @staticmethod
    def backward(ctx, grad_output):
        sp_size = get_sequence_parallel_world_size()
        if sp_size == 1:
            return grad_output, None
        chunks = torch.chunk(grad_output, sp_size, dim=1)
        return chunks[get_sequence_parallel_rank()], None
