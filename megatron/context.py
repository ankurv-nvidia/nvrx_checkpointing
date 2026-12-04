# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Initialize rank-local writers for distributed native checkpoints."""

from __future__ import annotations

from random import SystemRandom
from typing import TYPE_CHECKING

import torch.distributed as dist

from .. import checkpoint  # noqa: TID252
from ..peers import detect_peers_from_process_group, get_ordered_peers  # noqa: TID252

if TYPE_CHECKING:
    from pathlib import Path

_writers: dict[tuple[object, str], checkpoint.model_state] = {}


def initialize_checkpoint_writer(process_group: object, *, checkpoint_root: str | Path) -> checkpoint.model_state:
    """Initialize and retain a rank-local writer for the checkpoint process group."""
    if process_group is None:
        raise TypeError("process_group must be a concrete process group")
    if not dist.is_initialized():
        raise RuntimeError("native checkpoint writers require initialized distributed communication")
    key = process_group, str(checkpoint_root)
    if key not in _writers:
        rank, world_size = process_group.rank(), process_group.size()
        peers = get_ordered_peers(rank, world_size, process_group) or detect_peers_from_process_group(process_group)
        session = [SystemRandom().randrange(1, (1 << 32) - 1) if rank == 0 else None]
        if world_size > 1:
            dist.broadcast_object_list(session, src=dist.get_global_rank(process_group, 0), group=process_group)
        _writers[key] = checkpoint.model_state.create_root(session[0], rank, world_size, **peers.checkpoint_args())
    return _writers[key]
