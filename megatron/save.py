# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""Native checkpoint save integration for Megatron-LM."""

from __future__ import annotations

import inspect
import io
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from functools import wraps
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from megatron.core import mpu  # type: ignore[import-not-found]
from megatron.core.dist_checkpointing import validation as checkpoint_validation  # type: ignore[import-not-found]
from megatron.core.dist_checkpointing.dict_utils import nested_values  # type: ignore[import-not-found]
from megatron.core.dist_checkpointing.state_dict_utils import save_preprocess  # type: ignore[import-not-found]
from megatron.core.msc_utils import maybe_msc  # type: ignore[import-not-found]
from megatron.core.rerun_state_machine import get_rerun_state_machine  # type: ignore[import-not-found]
from megatron.core.utils import unwrap_model  # type: ignore[import-not-found]
from megatron.training import checkpointing as checkpointing_module  # type: ignore[import-not-found]
from megatron.training.checkpointing import (  # type: ignore[import-not-found]
    _build_sharded_state_dict_metadata,
    generate_state_dict,
    get_checkpoint_name,
    get_checkpoint_tracker_filename,
    get_rng_state,
    maybe_save_dataloader_state,
)
from megatron.training.global_vars import get_args  # type: ignore[import-not-found]
from megatron.training.utils import print_rank_0  # type: ignore[import-not-found]

from .. import checkpoint  # noqa: TID252
from ..ckpt_diag import diagnose_checkpoint_server_failure  # noqa: TID252
from ..quantized_snapshot import preserve_quantized_tensors  # noqa: TID252
from ..telemetry import assert_cuda_memory_unchanged, managed_span  # noqa: TID252
from .context import initialize_checkpoint_writer

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

_DCP_COMMON_STATE_KEY = "common_state/shard_0_1"
_CONTENT_METADATA_KEY = "content_metadata"
_RERUN_STATE_KEY = "rerun_state_machine"
_RNG_STATE_KEY = "rng_state"
_SERIALIZED_SHARDED_OBJECT_ATTR = "_nvrx_serialized_blob"
_COMMON_STATE_PADDING = 512
_COMMON_STATE_ALIGNMENT = 1024
_sharded_object_capacities: dict[object, dict[str, int]] = {}
_backend_contexts: dict[object, tuple] = {}


@dataclass
class SaveCheckpointArgs:
    """State passed from Megatron's save wrapper to the native provider."""

    iteration: int
    model: object
    optimizer: object | None
    opt_param_scheduler: object | None
    num_floating_point_operations_so_far: int
    writer: object
    train_data_iterator: object | None = None
    tp_group: object | None = None
    pp_group: object | None = None
    dp_cp_group: object | None = None
    dp_group: object | None = None
    dp_gtp_remat_group: object | None = None
    cp_group: object | None = None
    rng_state_key_prefix: str = ""


@dataclass
class _PendingSave:
    future: Future[None]
    finalize_fns: list[Callable[[], None]] = field(default_factory=list)

    def add_finalize_fn(self, callback: Callable[[], None]) -> None:
        self.finalize_fns.append(callback)


_pending: _PendingSave | None = None
_executor: ThreadPoolExecutor | None = None


def _wrap_load_checkpoint(load_checkpoint: Callable) -> Callable:
    """Preserve quantized state while Megatron builds its load templates."""

    @wraps(load_checkpoint)
    def wrapped(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        original = checkpointing_module.generate_state_dict

        @wraps(original)
        def generate_quantized_state_dict(*generate_args, **generate_kwargs):  # noqa: ANN002, ANN003, ANN202
            with preserve_quantized_tensors():
                return original(*generate_args, **generate_kwargs)

        checkpointing_module.generate_state_dict = generate_quantized_state_dict
        try:
            return load_checkpoint(*args, **kwargs)
        finally:
            checkpointing_module.generate_state_dict = original

    return wrapped


def _checkpoint_span(name: str, iteration: int) -> AbstractContextManager[object]:
    """Create a checkpoint span with the iteration and native snapshot ID."""
    return managed_span(
        "checkpoint",
        name,
        is_goodput_span=True,
        **{"megatron.iteration": iteration, "nvrx.snapshot_id": iteration},
    )


def _prepare_rng_sharded_object_blobs(value: object, capacities: dict[str, int]) -> None:
    """Serialize RNG objects using the writer's fixed blob capacities."""
    if isinstance(value, (dict, list, tuple)):
        for child in value.values() if isinstance(value, dict) else value:
            _prepare_rng_sharded_object_blobs(child, capacities)
        return
    if type(value).__name__ != "ShardedObject" or not hasattr(value, "data") or not hasattr(value, "unique_key"):
        return

    buffer = io.BytesIO()
    torch.save([value.data], buffer)
    serialized = buffer.getvalue()
    unique_key = str(value.unique_key)
    padded_size = len(serialized) + _COMMON_STATE_PADDING
    capacity = capacities.setdefault(
        unique_key,
        ((padded_size + _COMMON_STATE_ALIGNMENT - 1) // _COMMON_STATE_ALIGNMENT) * _COMMON_STATE_ALIGNMENT,
    )
    if len(serialized) > capacity:
        raise RuntimeError(
            f"sharded object '{unique_key}' serialized to {len(serialized)} bytes, exceeding its registered {capacity}-byte capacity",
        )
    setattr(value, _SERIALIZED_SHARDED_OBJECT_ATTR, serialized.ljust(capacity, b"\0"))


def save_state_dict_checkpoint(  # noqa: C901, PLR0913
    state_dict: dict,
    checkpoint_dir: str | Path,
    *,
    writer: object,
    async_save: bool = False,
    content_metadata: dict | None = None,
    verify_integrity: bool = False,
) -> _PendingSave | None:
    """Save complete state through an initialized writer with a fixed shard structure."""
    global _executor, _pending  # noqa: PLW0603
    if writer is None:
        raise TypeError("writer must be an initialized checkpoint writer")
    maybe_finalize_async_save(blocking=True)
    if content_metadata is not None:
        state_dict = {**state_dict, _CONTENT_METADATA_KEY: content_metadata}
    context = _backend_contexts.get(writer)
    snapshots = count(1) if context is None else context[2]
    snapshot_id = next(snapshots)
    with preserve_quantized_tensors():
        sharded_part, common = save_preprocess(state_dict, validate_access_integrity=False)
        capacities = _sharded_object_capacities.setdefault(writer, {})
        for key, value in sharded_part.items():
            if isinstance(key, str) and key.partition(".")[0] == _RNG_STATE_KEY:
                _prepare_rng_sharded_object_blobs(value, capacities)
        captured = dict(sharded_part)
        if writer.globalRank == 0:
            with _checkpoint_span("nvrx.checkpoint.register_state_dict.serialize_common_state", snapshot_id):
                buffer = io.BytesIO()
                torch.save([common], buffer)
                captured[_DCP_COMMON_STATE_KEY] = buffer.getvalue()
    schema = tuple(value.without_data() for value in nested_values(captured) if hasattr(value, "without_data"))
    if context is not None and schema != context[3]:
        raise RuntimeError("native checkpoint shard structure changed after its first complete save; initialize a new writer")
    writer.register_state_dict(captured)
    if context is None:
        writer.finalize_registry()
        writer.wait_for_async_completion()
        context = writer, writer.session_id, snapshots, schema
        _backend_contexts[writer] = context
    root, session_id, *_ = context
    root.startedAt = time.time_ns()
    root.save_async(snapshot_id, checkpoint_dir)
    root.wait_for_async_completion()
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="native-ckpt-finalize")
    future = _executor.submit(checkpoint.wait_for_ckpt_finalize, session_id, snapshot_id)
    _pending = request = _PendingSave(future)
    if verify_integrity and writer.globalRank == 0:
        request.add_finalize_fn(lambda: checkpoint_validation.save_integrity_manifest(checkpoint_dir))
    if async_save:
        return request
    maybe_finalize_async_save(blocking=True)
    return None


class NativeAsyncCallsQueue:
    """Progress the process's pending native checkpoint save."""

    def schedule_async_request(self, request: object) -> None:
        if not isinstance(request, _PendingSave):
            raise TypeError("NativeAsyncCallsQueue requires a native checkpoint request")

    def maybe_finalize_async_calls(self, blocking: bool = False, no_dist: bool = False) -> list:
        del no_dist
        maybe_finalize_async_save(blocking=blocking)
        return []

    def get_num_unfinalized_calls(self) -> int:
        return int(_pending is not None)

    def close(self, abort: bool = False) -> None:
        global _pending  # noqa: PLW0603
        if abort:
            _pending = None
        maybe_finalize_async_save(blocking=True, terminate=True)


def init_persistent_async_worker(rank: int, mp_mode: str = "spawn") -> None:
    """Satisfy Megatron's async-worker lifecycle hook; native owns no process worker."""
    del rank, mp_mode


def maybe_finalize_async_save(blocking: bool = False, terminate: bool = False) -> None:
    """Run local finalizers after Native reports global checkpoint durability."""
    global _executor, _pending  # noqa: PLW0603
    request = _pending
    if request is not None and (blocking or request.future.done()):
        try:
            request.future.result()
        except Exception as error:
            raise RuntimeError("native async checkpoint failed during background execution") from error
        _pending = None
        try:
            for callback in request.finalize_fns:
                callback()
        except Exception as error:
            raise RuntimeError("native async checkpoint failed during finalization") from error

    if terminate and _executor is not None:
        if _pending is not None:
            raise RuntimeError("cannot terminate native async worker with a pending request")
        _executor.shutdown(wait=True)
        _executor = None


def _timestamp() -> str:
    """Format checkpoint log timestamps like Megatron."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")


def save_checkpoint(save_args: SaveCheckpointArgs) -> None:  # noqa: C901, PLR0915
    """Build and save Megatron's current training state through native checkpointing."""
    with _checkpoint_span("nvrx.checkpoint.save", save_args.iteration) as span:
        try:
            with assert_cuda_memory_unchanged(span):
                iteration = save_args.iteration
                rank = save_args.writer.globalRank
                with _checkpoint_span("nvrx.checkpoint.prepare", iteration):
                    with _checkpoint_span("nvrx.checkpoint.wait_previous", iteration):
                        wait_started_at = None
                        if _pending is not None and not _pending.future.done():
                            wait_started_at = time.monotonic()
                            if rank == 0:
                                print(  # noqa: T201
                                    f"  [{_timestamp()}] WARNING: checkpoint save at iteration {iteration:7d} waiting for prev save ... ",
                                    end="",
                                    flush=True,
                                )
                        maybe_finalize_async_save(blocking=True)
                        if wait_started_at is not None:
                            wait_milliseconds = (time.monotonic() - wait_started_at) * 1000
                            print_rank_0(f"Took {wait_milliseconds:.3f} ms")

                    with _checkpoint_span("megatron.checkpoint.save.state_dict", iteration):
                        args = get_args()
                        metadata = _build_sharded_state_dict_metadata(args, dp_cp_group=save_args.dp_cp_group)
                        if args.use_distributed_optimizer:
                            print_rank_0(
                                f"Storing distributed optimizer sharded state of type {metadata['distrib_optim_sharding_type']}",
                            )
                        rng_state = get_rng_state(
                            "torch_dist",
                            save_args.tp_group or mpu.get_tensor_model_parallel_group(),
                            save_args.pp_group or mpu.get_pipeline_model_parallel_group(),
                            dp_cp_group=save_args.dp_cp_group,
                            dp_group=save_args.dp_group,
                            key_prefix=save_args.rng_state_key_prefix,
                        )
                        rerun_state = get_rerun_state_machine().state_dict(
                            data_iterator=save_args.train_data_iterator,
                            ckpt_format="torch_dist",
                        )
                        with preserve_quantized_tensors():
                            state_dict = generate_state_dict(
                                args,
                                unwrap_model(save_args.model),
                                save_args.optimizer,
                                save_args.opt_param_scheduler,
                                rng_state,
                                iteration=iteration,
                                optim_sd_kwargs={"metadata": metadata},
                                model_sd_kwargs={"metadata": metadata},
                                rerun_state=rerun_state,
                            )
                        state_dict["num_floating_point_operations_so_far"] = save_args.num_floating_point_operations_so_far
                        if rank == 0:
                            state_dict[_CONTENT_METADATA_KEY] = {key: value for key, value in metadata.items() if key != "dp_cp_group"}

                        # Native checkpoints always use the torch_dist format.
                        print_rank_0(
                            f"[{_timestamp()}] saving checkpoint at iteration {iteration:7d} to {args.save} in torch_dist format",
                        )
                        checkpoint_dir = Path(get_checkpoint_name(args.save, iteration, return_base_dir=True))

                with _checkpoint_span("megatron.checkpoint.save.io_write", iteration):
                    # Loader state lands before snapshot submission, so the tracker never names an iteration without it.
                    with _checkpoint_span("megatron.checkpoint.save.dataloader_state", iteration):
                        groups = {
                            "tp_group": save_args.tp_group,
                            "pp_group": save_args.pp_group,
                            "dp_group": save_args.dp_gtp_remat_group if save_args.dp_gtp_remat_group is not None else save_args.dp_group,
                            "cp_group": save_args.cp_group,
                        }
                        parameters = inspect.signature(maybe_save_dataloader_state).parameters
                        if not any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
                            groups = {name: group for name, group in groups.items() if name in parameters}
                        maybe_save_dataloader_state(
                            save_args.train_data_iterator,
                            save_args.iteration,
                            getattr(args, "dataloader_save", None),
                            **groups,
                        )

                    def finalize_fn() -> None:
                        with _checkpoint_span("nvrx.checkpoint.finalize", iteration):
                            if rank == 0:
                                tracker = get_checkpoint_tracker_filename(args.save)
                                retain_interval = getattr(args, "save_retain_interval", None)
                                previous_iteration = 0
                                if retain_interval is not None:
                                    try:
                                        with maybe_msc.open(tracker, "r") as tracker_file:
                                            previous_iteration = int(tracker_file.read().strip())
                                    except FileNotFoundError:
                                        pass
                                with maybe_msc.open(tracker, "w") as tracker_file:
                                    tracker_file.write(str(iteration))
                                if (
                                    retain_interval is not None
                                    and 0 < previous_iteration < iteration
                                    and previous_iteration % retain_interval != 0
                                ):
                                    previous_checkpoint = Path(
                                        get_checkpoint_name(args.save, iteration=previous_iteration, return_base_dir=True),
                                    )
                                    if previous_checkpoint.is_symlink():
                                        print_rank_0(
                                            f"  skipping deleting checkpoint from iteration {previous_iteration:7d} "
                                            f"at {args.save} since it is a symbolic link",
                                        )
                                    else:
                                        threading.Thread(
                                            target=checkpointing_module._async_delete_checkpoint_impl,  # noqa: SLF001
                                            args=(args.save, previous_iteration, getattr(args, "log_progress", False)),
                                            name="native-ckpt-retention",
                                            daemon=False,
                                        ).start()
                            print_rank_0(
                                f"  [{_timestamp()}] successfully saved checkpoint from iteration {iteration:7d} to {args.save}",
                            )

                    with _checkpoint_span("nvrx.checkpoint.save_state_dict", iteration):
                        needs_rng = _RNG_STATE_KEY not in state_dict and not getattr(args, "no_save_rng", False)
                        if needs_rng or _RERUN_STATE_KEY not in state_dict:
                            state_dict = dict(state_dict)
                        if _RERUN_STATE_KEY not in state_dict:
                            state_dict[_RERUN_STATE_KEY] = get_rerun_state_machine().state_dict(
                                data_iterator=None,
                                ckpt_format="torch_dist",
                                force=True,
                            )
                        if needs_rng:
                            state_dict[_RNG_STATE_KEY] = get_rng_state(
                                "torch_dist",
                                mpu.get_tensor_model_parallel_group(),
                                mpu.get_pipeline_model_parallel_group(),
                            )
                        request = save_state_dict_checkpoint(
                            state_dict,
                            checkpoint_dir,
                            async_save=getattr(args, "async_save", False),
                            writer=save_args.writer,
                        )
                    if request is None:
                        finalize_fn()
                    else:
                        request.add_finalize_fn(finalize_fn)
                        print_rank_0(
                            f"  [{_timestamp()}] scheduled an async checkpoint save at iteration {iteration:7d} to {args.save}",
                        )
        except Exception as error:
            diagnose_checkpoint_server_failure(error)
            print_rank_0(f"Error saving checkpoint at iteration {save_args.iteration}: {error}")
            raise


__all__ = [
    "NativeAsyncCallsQueue",
    "SaveCheckpointArgs",
    "init_persistent_async_worker",
    "initialize_checkpoint_writer",
    "maybe_finalize_async_save",
    "save_checkpoint",
    "save_state_dict_checkpoint",
]
