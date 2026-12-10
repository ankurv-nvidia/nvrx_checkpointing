# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# ruff: noqa: INP001, NPY002, PLR0915, S101, SLF001

"""Native dictionary load fills a caller's state dict from a native checkpoint."""

from __future__ import annotations

import argparse
import enum
import io
import os
import random
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
import torch.distributed as dist
from nvrx_checkpointing import checkpoint
from nvrx_checkpointing.megatron import load
from torch.distributed.checkpoint import DefaultLoadPlanner
from torch.distributed.tensor import DeviceMesh, Shard, distribute_tensor

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("MEGATRON_NATIVE_RUN_SERVER_TESTS") != "1",
        reason="requires checkpoint-server IPC support",
    ),
]


class _Mode(enum.IntEnum):
    FIRST = 1
    SECOND = 2


def _stock_load(state_dict: dict, *, checkpoint_id: Path, planner: object = None) -> str:  # noqa: ARG001
    return f"stock {checkpoint_id.name}"


def test_load_hook_fills_template_state_in_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        mesh = DeviceMesh("cpu", [0])
        numpy_state = np.random.get_state()
        arguments = io.BytesIO()
        torch.save(argparse.Namespace(lr=0.5), arguments)
        saved = {
            "model": {"module.weight": distribute_tensor(torch.arange(6.0).reshape(2, 3), mesh, [Shard(0)]), "step": torch.tensor(5.0)},
            "iteration": 7,
            "lr": 0.5,
            "flag": True,
            "name": "cosine-é",
            "blob": b"\x00\x01",
            "betas": (0.9, 0.95),
            "params": [3, 1],
            "names": ["a", "bc"],
            "matrix": [[1, 2], [3]],
            "mode": _Mode.SECOND,
            "window": slice(1, 5, 2),
            "random": random.getstate(),
            "numpy": numpy_state,
            "dtype": torch.bfloat16,
            "generator": torch.Generator().manual_seed(11),
            "groups": [{"lr": 0.25}],
            "namespace": argparse.Namespace(hidden=8, tokenizer="gpt2"),
            "args": arguments.getvalue(),
        }
        checkpoint_dir = tmp_path / "iter_1"
        root = checkpoint.model_state.create_root(5000, 0, 1, ["localhost"], 1)
        root.register_state_dict(saved)
        root.finalize_registry()
        root.save(1, checkpoint_dir)
        checkpoint.wait_for_ckpt_finalize(5000, 1)

        random.seed(1)
        np.random.seed(1)
        weight = distribute_tensor(torch.zeros(2, 3), mesh, [Shard(0)])
        generator = torch.Generator().manual_seed(0)
        namespace = argparse.Namespace(hidden=4, tokenizer=None, extra=1)
        live_args = argparse.Namespace(lr=0.0)
        loaded = {
            "model": {"module.weight": weight, "step": torch.tensor(0.0)},
            "iteration": None,
            "lr": 0.0,
            "flag": False,
            "name": "",
            "blob": b"",
            "betas": (0.0, 0.0),
            "params": [0, 0],
            "names": ["", ""],
            "matrix": [[0, 0], [0]],
            "mode": _Mode.FIRST,
            "window": slice(0, 1, 1),
            "random": random.getstate(),
            "numpy": np.random.get_state(),
            "dtype": torch.float32,
            "generator": generator,
            "groups": [{"lr": 0.0}],
            "namespace": namespace,
            "args": live_args,
            "absent": torch.ones(2),
        }
        hooked = load._wrap_load(_stock_load)
        assert hooked(loaded, checkpoint_id=checkpoint_dir, planner=DefaultLoadPlanner(allow_partial_load=True)) is None

        assert loaded["model"]["module.weight"] is weight
        torch.testing.assert_close(weight.to_local(), torch.arange(6.0).reshape(2, 3))
        torch.testing.assert_close(loaded["model"]["step"], saved["model"]["step"])
        plain = ("iteration", "lr", "flag", "name", "blob", "betas", "params", "names", "matrix", "mode", "window", "random", "dtype")
        assert {key: loaded[key] for key in plain} == {key: saved[key] for key in plain}
        assert type(loaded["flag"]) is bool
        assert type(loaded["mode"]) is _Mode
        assert loaded["numpy"][0] == numpy_state[0]
        assert np.array_equal(loaded["numpy"][1], numpy_state[1])
        assert loaded["numpy"][2:] == numpy_state[2:]
        assert loaded["generator"] is generator
        assert torch.equal(generator.get_state(), saved["generator"].get_state())
        assert loaded["groups"] == [{"lr": 0.25}]
        assert loaded["namespace"] is namespace
        assert vars(namespace) == {"hidden": 8, "tokenizer": b"gpt2", "extra": 1}
        assert loaded["args"] == argparse.Namespace(lr=0.5)
        assert vars(live_args) == {"lr": 0.0}
        torch.testing.assert_close(loaded["absent"], torch.ones(2))
        partial = {"iteration": None}
        assert hooked(partial, checkpoint_id=checkpoint_dir, planner=DefaultLoadPlanner(allow_partial_load=True)) is None
        assert partial == {"iteration": 7}
        with pytest.raises(RuntimeError, match="missing checkpoint tensor 'absent'"):
            hooked({"absent": torch.ones(2)}, checkpoint_id=checkpoint_dir)
        (checkpoint_dir / "metadata.json").touch()
        assert hooked({"absent": torch.ones(2)}, checkpoint_id=checkpoint_dir) == "stock iter_1"
    finally:
        dist.destroy_process_group()
