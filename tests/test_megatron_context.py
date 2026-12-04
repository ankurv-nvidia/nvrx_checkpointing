# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# ruff: noqa: INP001, S101, SLF001
"""Writer initialization and process-group isolation."""

from __future__ import annotations

import importlib.util
import random
import sys
from datetime import timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from nvrx_checkpointing.peers import OrderedPeers
from torch import multiprocessing


def _load_context(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    path = Path(__file__).resolve().parent.parent / "megatron/context.py"
    spec = importlib.util.spec_from_file_location("nvrx_checkpointing.megatron._context_test", path)
    assert spec is not None
    assert spec.loader is not None
    context = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, context)
    spec.loader.exec_module(context)
    return context


class _Group:
    def __init__(self, rank: int = 0, size: int = 1) -> None:
        self._rank = rank
        self._size = size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


@pytest.mark.parametrize("arguments", [(), (None,)])
def test_initialization_requires_a_concrete_group(monkeypatch: pytest.MonkeyPatch, arguments: tuple) -> None:
    context = _load_context(monkeypatch)
    with pytest.raises(TypeError, match="process_group"):
        context.initialize_checkpoint_writer(*arguments, checkpoint_root="/checkpoints")
    assert context._writers == {}


def test_initialization_requires_distributed_communication(monkeypatch: pytest.MonkeyPatch) -> None:
    context = _load_context(monkeypatch)
    monkeypatch.setattr(context.dist, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="initialized distributed communication"):
        context.initialize_checkpoint_writer(_Group(), checkpoint_root="/checkpoints")
    assert context._writers == {}


def test_initialization_requires_a_checkpoint_root(monkeypatch: pytest.MonkeyPatch) -> None:
    context = _load_context(monkeypatch)
    with pytest.raises(TypeError, match="checkpoint_root"):
        context.initialize_checkpoint_writer(_Group())
    assert context._writers == {}


@pytest.mark.parametrize("rank", [0, 1])
def test_initialization_agrees_session_once_on_the_supplied_group(monkeypatch: pytest.MonkeyPatch, rank: int) -> None:
    context = _load_context(monkeypatch)
    group = _Group(rank, 2)
    topology = OrderedPeers(("node-a", "node-b"), 1)
    broadcasts, roots = [], []
    monkeypatch.setattr(context.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(context, "get_ordered_peers", lambda *_args: topology)
    monkeypatch.setattr(context, "detect_peers_from_process_group", lambda _group: pytest.fail("configured peers require no detection"))
    monkeypatch.setattr(context, "SystemRandom", lambda: SimpleNamespace(randrange=lambda *_args: 12345))
    monkeypatch.setattr(context.dist, "get_global_rank", lambda actual, index: 7 if actual is group and index == 0 else None)

    def broadcast(session: list, *, src: int, group: object) -> None:
        broadcasts.append((session[0], src, group))
        session[0] = 12345

    def create_root(*args: object, **kwargs: object) -> object:
        writer = SimpleNamespace(identity=args, topology=kwargs)
        roots.append(writer)
        return writer

    monkeypatch.setattr(context.dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(context.checkpoint, "model_state", SimpleNamespace(create_root=create_root))
    writer = context.initialize_checkpoint_writer(group, checkpoint_root=Path("/checkpoints"))
    assert context.initialize_checkpoint_writer(group, checkpoint_root="/checkpoints") is writer
    assert broadcasts == [(12345 if rank == 0 else None, 7, group)]
    assert roots == [writer]
    assert writer.identity == (12345, rank, 2)
    assert writer.topology == topology.checkpoint_args()


def test_single_rank_initialization_detects_peers_without_broadcast(monkeypatch: pytest.MonkeyPatch) -> None:
    context = _load_context(monkeypatch)
    group = _Group()
    detected = []
    monkeypatch.setattr(context.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(context, "get_ordered_peers", lambda *_args: None)

    def detect(actual: object) -> OrderedPeers:
        detected.append(actual)
        return OrderedPeers(("localhost",), 1)

    monkeypatch.setattr(context, "detect_peers_from_process_group", detect)
    monkeypatch.setattr(context.dist, "broadcast_object_list", lambda *_args, **_kwargs: pytest.fail("singleton initialization is local"))
    monkeypatch.setattr(context.checkpoint, "model_state", SimpleNamespace(create_root=lambda *_args, **_kwargs: object()))
    writer = context.initialize_checkpoint_writer(group, checkpoint_root="/checkpoints")
    assert context.initialize_checkpoint_writer(group, checkpoint_root="/checkpoints") is writer
    assert detected == [group]


def test_initialization_does_not_cache_a_failed_constructor(monkeypatch: pytest.MonkeyPatch) -> None:
    context = _load_context(monkeypatch)
    monkeypatch.setattr(context.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(context, "get_ordered_peers", lambda *_args: OrderedPeers(("localhost",), 1))

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("writer allocation failed")

    monkeypatch.setattr(context.checkpoint, "model_state", SimpleNamespace(create_root=fail))
    with pytest.raises(OSError, match="writer allocation failed"):
        context.initialize_checkpoint_writer(_Group(), checkpoint_root="/checkpoints")
    assert context._writers == {}


def test_initialization_preserves_application_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    context = _load_context(monkeypatch)
    monkeypatch.setattr(context.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(context, "get_ordered_peers", lambda *_args: OrderedPeers(("localhost",), 1))
    monkeypatch.setattr(context.checkpoint, "model_state", SimpleNamespace(create_root=lambda *_args, **_kwargs: object()))
    python_state, torch_state = random.getstate(), torch.get_rng_state()

    context.initialize_checkpoint_writer(_Group(), checkpoint_root="/checkpoints")

    assert random.getstate() == python_state
    assert torch.equal(torch.get_rng_state(), torch_state)


def _distributed_writer_probe(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=10))
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            context = _load_context(monkeypatch)
            sessions = iter((1001, 2002, 3003))
            monkeypatch.setattr(context, "SystemRandom", lambda: SimpleNamespace(randrange=lambda *_args: next(sessions)))
            monkeypatch.setattr(
                context.checkpoint,
                "model_state",
                SimpleNamespace(
                    create_root=lambda session, rank, size, **kwargs: SimpleNamespace(session=session, rank=rank, size=size, **kwargs),
                ),
            )
            world = dist.group.WORLD
            writer = context.initialize_checkpoint_writer(world, checkpoint_root="/checkpoints")
            component_writer = context.initialize_checkpoint_writer(world, checkpoint_root="/other-component")
            subgroup = dist.new_group([0, 1], backend="gloo")
            subgroup_writer = context.initialize_checkpoint_writer(subgroup, checkpoint_root="/checkpoints")
            assert (writer.session, component_writer.session, subgroup_writer.session) == (1001, 2002, 3003)
            assert (writer.rank, writer.size) == (rank, 2)
            assert writer.ranks_per_peer == writer.size
            assert len(writer.peers) == 1

            def unexpected_collective(*_args: object, **_kwargs: object) -> None:
                pytest.fail("cached writers must not perform another collective")

            monkeypatch.setattr(dist, "broadcast_object_list", unexpected_collective)
            monkeypatch.setattr(dist, "all_gather_object", unexpected_collective)
            assert context.initialize_checkpoint_writer(world, checkpoint_root="/checkpoints") is writer
            assert context.initialize_checkpoint_writer(world, checkpoint_root="/other-component") is component_writer
            assert context.initialize_checkpoint_writer(subgroup, checkpoint_root="/checkpoints") is subgroup_writer
            assert writer is not subgroup_writer
            assert writer is not component_writer
    finally:
        dist.destroy_process_group()


def test_distributed_initialization_agrees_sessions_and_caches_groups(tmp_path: Path) -> None:
    multiprocessing.spawn(_distributed_writer_probe, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2, join=True)
