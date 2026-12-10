# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# ruff: noqa: ANN401

"""Route filesystem checkpoint loads through the native dictionary binding."""

from __future__ import annotations

import inspect
import io
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from nvrx_checkpointing import checkpoint

if TYPE_CHECKING:
    from collections.abc import Callable

_INSTALL_MARKER = "_nvrx_checkpointing_dictionary_load_installed"


def _wrap_load(function: Callable[..., Any]) -> Callable[..., Any]:
    signature = inspect.signature(function)

    @wraps(function)
    def load(*args: Any, **kwargs: Any) -> Any:
        try:
            call = signature.bind(*args, **kwargs)
        except TypeError:
            return function(*args, **kwargs)
        call.apply_defaults()
        reader = call.arguments.get("storage_reader")
        if reader is not None and not isinstance(reader, dcp.FileSystemReader):
            return function(*args, **kwargs)
        directory = getattr(reader, "path", None) if reader is not None else call.arguments.get("checkpoint_id")
        if directory is None:
            return function(*args, **kwargs)
        directory = Path(directory)
        if not (directory / ".metadata").is_file():
            return function(*args, **kwargs)
        planner = call.arguments.get("planner")
        if (directory / "metadata.json").is_file():
            return function(*args, **kwargs)
        state = call.arguments["state_dict"]
        if "args" in state:
            state["args"] = None
        initialized = dist.is_available() and dist.is_initialized()
        rank, world_size = (dist.get_rank(), dist.get_world_size()) if initialized else (0, 1)
        root = checkpoint.model_state.create_root(0, rank, world_size, [], world_size)
        root.load_checkpoint(directory, state, getattr(planner, "allow_partial_load", False))
        if "args" in state:
            state["args"] = torch.load(io.BytesIO(state["args"]), weights_only=False)
        return None

    return load


def install() -> None:
    """Install the dictionary load hook in Megatron's filesystem load path."""
    if not getattr(dcp, _INSTALL_MARKER, False):
        dcp.load = _wrap_load(dcp.load)
        dcp.load_state_dict = _wrap_load(dcp.load_state_dict)
        setattr(dcp, _INSTALL_MARKER, True)
