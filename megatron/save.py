# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""Native checkpoint save integration for Megatron-LM."""

from __future__ import annotations

import inspect
import io
import secrets
import threading
import time
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
from functools import wraps
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch
from megatron.core import mpu  # type: ignore[import-not-found]
from megatron.core.dist_checkpointing.state_dict_utils import save_preprocess  # type: ignore[import-not-found]
from megatron.core.msc_utils import maybe_msc  # type: ignore[import-not-found]
from megatron.core.rerun_state_machine import get_rerun_state_machine  # type: ignore[import-not-found]
from megatron.core.utils import unwrap_model  # type: ignore[import-not-found]
from megatron.training import checkpointing as checkpointing_module  # type: ignore[import-not-found]
from megatron.training import global_vars  # type: ignore[import-not-found]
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
from ..peers import OrderedPeers, detect_environment_peers  # noqa: TID252
from ..quantized_snapshot import preserve_quantized_tensors  # noqa: TID252
from ..telemetry import assert_cuda_memory_unchanged, managed_span  # noqa: TID252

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
_USES_CHECKPOINT_CONFIG = "ckpt_format" in inspect.signature(_build_sharded_state_dict_metadata).parameters
_root = None
_session_id: int | None = None
_sharded_object_capacities: dict[str, int] = {}


@dataclass
class SaveCheckpointArgs:
    """State passed from Megatron's save wrapper to the native provider."""

    iteration: int
    model: object
    optimizer: object | None
    opt_param_scheduler: object | None
    num_floating_point_operations_so_far: int
    train_data_iterator: object | None = None
    tp_group: object | None = None
    pp_group: object | None = None
    dp_cp_group: object | None = None
    dp_group: object | None = None
    dp_gtp_remat_group: object | None = None
    cp_group: object | None = None
    rng_state_key_prefix: str = ""
    output_directory: str | None = None
    verify_integrity: bool | None = None
    on_saved: Callable[[], None] | None = None


@dataclass
class _PendingSave:
    future: Future[None]
    finalize_fn: Callable[[], None]


_pending: _PendingSave | None = None
_executor: ThreadPoolExecutor | None = None
_LOAD_CONTEXT: dict[str, object] | None = None


class _SingletonProcessGroup:
    @staticmethod
    def rank() -> int:
        return 0

    @staticmethod
    def size() -> int:
        return 1


_SINGLETON_PROCESS_GROUP = _SingletonProcessGroup()


def _checkpoint_metadata(args: object, dp_cp_group: object | None) -> dict:
    if _USES_CHECKPOINT_CONFIG:
        return _build_sharded_state_dict_metadata(dp_cp_group=dp_cp_group, ckpt_format="torch_dist")
    return _build_sharded_state_dict_metadata(args, dp_cp_group=dp_cp_group)


def _wrap_load_checkpoint(load_checkpoint: Callable) -> Callable:
    """Expose Megatron's role-specific groups while its DCP load is running."""

    load_signature = inspect.signature(load_checkpoint)

    @wraps(load_checkpoint)
    def wrapped(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        global _LOAD_CONTEXT  # noqa: PLW0603
        previous = _LOAD_CONTEXT
        call = load_signature.bind(*args, **kwargs)
        call.apply_defaults()
        values = call.arguments
        training_args = get_args()
        original_generate_state_dict = checkpointing_module.generate_state_dict
        checkpoint_loaded = False
        cache_settings = []
        if _USES_CHECKPOINT_CONFIG:
            settings = global_vars.get_run_config().checkpoint
            cache_settings = [(obj, obj.ckpt_assume_constant_structure) for obj in (training_args, settings)]

        @wraps(original_generate_state_dict)
        def generate_quantized_state_dict(*generate_args, **generate_kwargs):  # noqa: ANN002, ANN003, ANN202
            nonlocal checkpoint_loaded
            checkpoint_loaded = True
            with preserve_quantized_tensors():
                return original_generate_state_dict(*generate_args, **generate_kwargs)

        _LOAD_CONTEXT = {name: values.get(name) for name in ("tp_group", "pp_group", "dp_cp_group", "dp_group", "rng_state_key_prefix")}
        try:
            try:
                for obj, _ in cache_settings:
                    obj.ckpt_assume_constant_structure = False
                checkpointing_module.generate_state_dict = generate_quantized_state_dict
                result = load_checkpoint(*args, **kwargs)
            finally:
                checkpointing_module.generate_state_dict = original_generate_state_dict
                for obj, value in cache_settings:
                    obj.ckpt_assume_constant_structure = value

            # Without a loaded checkpoint the optimizer has no state yet, so the first save registers the state dict.
            if not checkpoint_loaded:
                return result

            iteration, num_floating_point_operations_so_far = result
            metadata = _checkpoint_metadata(training_args, values.get("dp_cp_group"))
            with preserve_quantized_tensors():
                state_dict = generate_state_dict(
                    training_args,
                    unwrap_model(values["ddp_model"]),
                    values["optimizer"],
                    values["opt_param_scheduler"],
                    None,
                    iteration=iteration,
                    optim_sd_kwargs={"metadata": metadata},
                    model_sd_kwargs={"metadata": metadata},
                    rerun_state=None,
                )
            state_dict["num_floating_point_operations_so_far"] = num_floating_point_operations_so_far
            if torch.distributed.get_rank() == 0:
                state_dict[_CONTENT_METADATA_KEY] = {key: value for key, value in metadata.items() if key != "dp_cp_group"}

            root = register_state_dict(state_dict, 0)
            root.finalize_registry()
            return result
        finally:
            _LOAD_CONTEXT = previous

    return wrapped


def _checkpoint_span(name: str, iteration: int) -> AbstractContextManager[object]:
    """Create a checkpoint span with the iteration and native snapshot ID."""
    return managed_span(
        "checkpoint",
        name,
        is_goodput_span=True,
        **{"megatron.iteration": iteration, "nvrx.snapshot_id": iteration},
    )


def detect_peers(rank: int, world_size: int) -> OrderedPeers:
    """Resolve the ordered checkpoint peers without distributed communication."""
    ordered_peers = detect_environment_peers(rank, world_size)
    if ordered_peers is not None:
        return ordered_peers
    if world_size == 1:
        return OrderedPeers(("localhost",), 1)
    if torch.distributed.get_backend() == "nccl" and world_size <= torch.cuda.device_count():
        return OrderedPeers(("localhost",), world_size)
    raise RuntimeError("Unable to detect peers for distributed run")


def _snapshot_blob_capacity(serialized_size: int) -> int:
    padded_size = serialized_size + _COMMON_STATE_PADDING
    return ((padded_size + _COMMON_STATE_ALIGNMENT - 1) // _COMMON_STATE_ALIGNMENT) * _COMMON_STATE_ALIGNMENT


def _prepare_rng_sharded_object_blobs(value: object) -> None:
    """Serialize variable-size RNG ShardedObjects into a stable slot."""
    if isinstance(value, dict):
        for child in value.values():
            _prepare_rng_sharded_object_blobs(child)
        return
    if isinstance(value, (list, tuple)):
        for child in value:
            _prepare_rng_sharded_object_blobs(child)
        return
    if type(value).__name__ != "ShardedObject" or not hasattr(value, "data") or not hasattr(value, "unique_key"):
        return

    buffer = io.BytesIO()
    torch.save([value.data], buffer)
    serialized = buffer.getvalue()
    unique_key = str(value.unique_key)
    capacity = _sharded_object_capacities.setdefault(unique_key, _snapshot_blob_capacity(len(serialized)))
    if len(serialized) > capacity:
        raise RuntimeError(
            f"sharded object '{unique_key}' serialized to {len(serialized)} bytes, exceeding its registered {capacity}-byte capacity",
        )
    setattr(value, _SERIALIZED_SHARDED_OBJECT_ATTR, serialized.ljust(capacity, b"\0"))


def _prepare_registration_state_dict(state_dict: dict, iteration: int) -> dict:
    """Convert Megatron's generated state into the representation native saves."""
    args = state_dict.get("args")
    needs_rerun_state = _RERUN_STATE_KEY not in state_dict
    needs_rng_state = _RNG_STATE_KEY not in state_dict and args is not None and not getattr(args, "no_save_rng", False)
    if needs_rerun_state or needs_rng_state:
        state_dict = dict(state_dict)
    if needs_rerun_state:
        state_dict[_RERUN_STATE_KEY] = get_rerun_state_machine().state_dict(
            data_iterator=None,
            ckpt_format="torch_dist",
            force=True,
        )
    if needs_rng_state:
        if iteration == 0:
            if not getattr(args, "no_load_rng", False):
                warnings.warn(
                    "load registration omitted rng_state without no_load_rng; synthesizing placeholder state",
                    RuntimeWarning,
                    stacklevel=2,
                )
            context = _LOAD_CONTEXT or {}
            state_dict[_RNG_STATE_KEY] = get_rng_state(
                "torch_dist",
                context.get("tp_group"),
                context.get("pp_group"),
                dp_cp_group=context.get("dp_cp_group") or _SINGLETON_PROCESS_GROUP,
                dp_group=context.get("dp_group") or _SINGLETON_PROCESS_GROUP,
                key_prefix=str(context.get("rng_state_key_prefix") or ""),
            )
        else:
            state_dict[_RNG_STATE_KEY] = get_rng_state(
                "torch_dist",
                mpu.get_tensor_model_parallel_group(),
                mpu.get_pipeline_model_parallel_group(),
            )
    sharded_part, common = save_preprocess(state_dict, validate_access_integrity=False)
    _prepare_rng_sharded_object_blobs(sharded_part.get(_RNG_STATE_KEY))
    snapshot_state = {}
    if torch.distributed.get_rank() == 0:
        with _checkpoint_span("nvrx.checkpoint.register_state_dict.serialize_common_state", iteration):
            buffer = io.BytesIO()
            # TODO_BG_SERIALIZE: Measure and move this GIL-held archive creation.  # noqa: FIX002, TD002, TD003, TD004
            torch.save([common], buffer)
            snapshot_state[_DCP_COMMON_STATE_KEY] = buffer.getvalue()

    prepared_state = dict(sharded_part)
    prepared_state.update(snapshot_state)
    return prepared_state


def _get_executor() -> ThreadPoolExecutor:
    """Return the single worker that waits for native durability."""
    global _executor  # noqa: PLW0603
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="native-ckpt-finalize")
    return _executor


def init_persistent_async_worker(rank: int, mp_mode: str = "spawn") -> None:
    """Satisfy Megatron's async-worker lifecycle hook; native owns no process worker."""
    del rank, mp_mode


def maybe_finalize_async_save(blocking: bool = False, terminate: bool = False) -> None:
    """Finalize the completed native save or wait for it when requested."""
    global _executor, _pending  # noqa: PLW0603
    request = _pending
    if request is not None and (blocking or request.future.done()):
        error = request.future.exception()
        if error is not None:
            raise RuntimeError("native async checkpoint failed during background execution") from error
        _pending = None
        try:
            request.finalize_fn()
        except Exception as error:
            raise RuntimeError("native async checkpoint failed during finalization") from error

    if terminate and _executor is not None:
        if _pending is not None:
            raise RuntimeError("cannot terminate native async worker with a pending request")
        _executor.shutdown(wait=True)
        _executor = None


def _get_session_id() -> int:
    """Returns one launch session shared by all training ranks."""
    global _session_id  # noqa: PLW0603
    if _session_id is None:
        world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        session_ids = [secrets.randbelow((1 << 32) - 2) + 1 if world_size == 1 or torch.distributed.get_rank() == 0 else 0]
        if world_size > 1:
            torch.distributed.broadcast_object_list(session_ids, src=0)
        _session_id = session_ids[0]
    return _session_id


def register_state_dict(state_dict: dict, iteration: int) -> checkpoint.model_state:
    """Register the current state dictionary on the process-global state tree."""
    global _root  # noqa: PLW0603
    if _root is None:
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
        ordered_peers = detect_peers(rank, world_size)
        _root = checkpoint.model_state.create_root(_get_session_id(), rank, world_size, **ordered_peers.checkpoint_args())
    with preserve_quantized_tensors():
        _root.register_state_dict(_prepare_registration_state_dict(state_dict, iteration))
    return _root


def _timestamp() -> str:
    """Format checkpoint log timestamps like Megatron."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")


def _write_checkpoint_tracker(args, iteration: int) -> None:  # noqa: ANN001
    """Publish the completed checkpoint and schedule eligible previous-checkpoint deletion."""
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return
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
    if retain_interval is None or not 0 < previous_iteration < iteration or previous_iteration % retain_interval == 0:
        return
    previous_checkpoint = Path(get_checkpoint_name(args.save, iteration=previous_iteration, return_base_dir=True))
    if previous_checkpoint.is_symlink():
        print_rank_0(
            f"  skipping deleting checkpoint from iteration {previous_iteration:7d} at {args.save} since it is a symbolic link",
        )
        return
    threading.Thread(
        target=checkpointing_module._async_delete_checkpoint_impl,  # noqa: SLF001
        args=(args.save, previous_iteration, getattr(args, "log_progress", False)),
        name="native-ckpt-retention",
        daemon=False,
    ).start()


def _save_dataloader_state(save_args: SaveCheckpointArgs, args: object) -> None:
    """Save loader state with the process groups supported by Megatron."""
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


def _checkpoint_settings(args: object, save_args: SaveCheckpointArgs) -> object:
    if not _USES_CHECKPOINT_CONFIG:
        return args
    config = global_vars.get_run_config()
    settings = config.checkpoint
    verify_integrity = settings.verify_integrity if save_args.verify_integrity is None else save_args.verify_integrity
    if verify_integrity:
        raise NotImplementedError("native checkpointing does not write Megatron checkpoint file hashes")
    return SimpleNamespace(
        save=settings.save if save_args.output_directory is None else save_args.output_directory,
        async_save=settings.async_save,
        save_retain_interval=settings.save_retain_interval,
        log_progress=config.logger.log_progress,
    )


def _write_train_state(contents: dict, path: Path) -> None:
    """Publishes one complete TrainState file."""
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(contents, stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _capture_train_state(save_args: SaveCheckpointArgs) -> dict | None:
    if not _USES_CHECKPOINT_CONFIG or (state := global_vars.get_train_state()) is None:
        return None
    return replace(
        state,
        iteration=save_args.iteration,
        num_floating_point_operations_so_far=save_args.num_floating_point_operations_so_far,
        release=False,
    ).state_dict()


def _publish_checkpoint(
    save_args: SaveCheckpointArgs,
    settings: object,
    checkpoint_dir: Path,
    train_state: dict | None,
) -> None:
    if train_state is not None:
        state_filename = checkpointing_module.get_checkpoint_train_state_filename
        _write_train_state(train_state, Path(state_filename(str(checkpoint_dir))))
        _write_train_state(train_state, Path(state_filename(settings.save, prefix="latest")))
    _write_checkpoint_tracker(settings, save_args.iteration)
    print_rank_0(f"  [{_timestamp()}] successfully saved checkpoint from iteration {save_args.iteration:7d} to {settings.save}")
    if not settings.async_save and torch.distributed.is_initialized():
        torch.distributed.barrier()
    if save_args.on_saved is not None:
        save_args.on_saved()


def save_checkpoint(save_args: SaveCheckpointArgs) -> None:
    """Save through native checkpointing and diagnose server failures."""
    started_at_ns = time.time_ns()
    with _checkpoint_span("nvrx.checkpoint.save", save_args.iteration) as span:
        try:
            with assert_cuda_memory_unchanged(span):
                _save_checkpoint_impl(save_args, started_at_ns)
        except Exception as e:
            diagnose_checkpoint_server_failure(e)
            print_rank_0(f"Error saving checkpoint at iteration {save_args.iteration}: {e}")
            raise


def _save_checkpoint_impl(save_args: SaveCheckpointArgs, started_at_ns: int) -> None:  # noqa: PLR0915
    """Build the current Megatron state and submit one native checkpoint.

    The load path or first save creates the process-global state tree. Every save
    rescans the complete dictionary and refreshes the registered values and tensor pointers.

    Dataloader state is written as Megatron's per-iteration sidecar file. Retention
    follows publication of the durable checkpoint. Fault tolerance and ModelOpt
    state are outside this provider's state contract.
    """
    global _pending  # noqa: PLW0603
    iteration = save_args.iteration
    with _checkpoint_span("nvrx.checkpoint.prepare", iteration):
        with _checkpoint_span("nvrx.checkpoint.wait_previous", iteration):
            wait_started_at = None
            if _pending is not None and not _pending.future.done():
                wait_started_at = time.monotonic()
                if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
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
            settings = _checkpoint_settings(args, save_args)
            metadata = _checkpoint_metadata(args, save_args.dp_cp_group)
            if "distrib_optim_sharding_type" in metadata:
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
            save_policy = {"ckpt_format": "torch_dist", "save": settings.save, "verify_integrity": False} if _USES_CHECKPOINT_CONFIG else {}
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
                    **save_policy,
                )
            state_dict["num_floating_point_operations_so_far"] = save_args.num_floating_point_operations_so_far
            train_state_dict = None
            if torch.distributed.get_rank() == 0:
                state_dict[_CONTENT_METADATA_KEY] = {key: value for key, value in metadata.items() if key != "dp_cp_group"}
                train_state_dict = _capture_train_state(save_args)

            # Native checkpoints always use the torch_dist format.
            print_rank_0(
                f"[{_timestamp()}] saving checkpoint at iteration {iteration:7d} to {settings.save} in torch_dist format",
            )
            checkpoint_dir = Path(get_checkpoint_name(settings.save, iteration, return_base_dir=True))

    with _checkpoint_span("megatron.checkpoint.save.io_write", iteration):
        # Loader state lands before snapshot submission, so the tracker never names an iteration without it.
        with _checkpoint_span("megatron.checkpoint.save.dataloader_state", iteration):
            _save_dataloader_state(save_args, args)
        with _checkpoint_span("nvrx.checkpoint.cpp.save_async", iteration):
            with _checkpoint_span("nvrx.checkpoint.register_state_dict", iteration):
                initialize_registry = _root is None
                root = register_state_dict(state_dict, iteration)
                if initialize_registry:
                    root.finalize_registry()
            root.startedAt = started_at_ns
            root.save_async(iteration, checkpoint_dir)

        if not getattr(settings, "async_save", False):
            # A deferred client send must run before the blocking server wait.
            with _checkpoint_span("nvrx.checkpoint.cpp.wait_for_async_completion", iteration):
                root.wait_for_async_completion()
            with _checkpoint_span("nvrx.checkpoint.enqueue_finalize", iteration):
                checkpoint.wait_for_ckpt_finalize(_get_session_id(), iteration)
                _publish_checkpoint(save_args, settings, checkpoint_dir, train_state_dict)
        else:

            def finalize_fn() -> None:
                with _checkpoint_span("nvrx.checkpoint.finalize", iteration):
                    _publish_checkpoint(save_args, settings, checkpoint_dir, train_state_dict)

            with _checkpoint_span("nvrx.checkpoint.cpp.wait_for_async_completion", iteration):
                root.wait_for_async_completion()
            with _checkpoint_span("nvrx.checkpoint.enqueue_finalize", iteration):
                future = _get_executor().submit(checkpoint.wait_for_ckpt_finalize, _get_session_id(), iteration)
                _pending = _PendingSave(future, finalize_fn)
                print_rank_0(
                    f"  [{_timestamp()}] scheduled an async checkpoint save at iteration {iteration:7d} to {settings.save}",
                )


__all__ = [
    "SaveCheckpointArgs",
    "init_persistent_async_worker",
    "maybe_finalize_async_save",
    "register_state_dict",
    "save_checkpoint",
]
