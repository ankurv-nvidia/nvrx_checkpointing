# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# ruff: noqa: INP001, S101

from __future__ import annotations

import copy
import importlib.util
import inspect
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:  # noqa: C901
    calls = SimpleNamespace(saved=0, loaded=0)

    class Lion(torch.optim.Optimizer):
        def __init__(self, parameters: object) -> None:
            super().__init__(parameters, {"lr": 0.1})

        @torch.no_grad()
        def step(self) -> None:
            for group in self.param_groups:
                for parameter in group["params"]:
                    state = self.state[parameter]
                    if not state:
                        state["exp_avg"] = torch.zeros_like(parameter)
                        state["step"] = 0
                    state["step"] += 1
                    state["exp_avg"].add_(1)

    class DistributedOptimizer:
        def __init__(self, optimizer: torch.optim.Optimizer | None) -> None:
            self.optimizer = optimizer
            self.grad_scaler = None

        def state_dict(self) -> dict:
            calls.saved += 1
            inner = self.optimizer.state_dict()
            groups = [{key: value for key, value in group.items() if key != "params"} for group in inner["param_groups"]]
            return {"optimizer": {"param_groups": groups}}

        def load_state_dict(self, state_dict: dict) -> None:
            calls.loaded += 1
            if "optimizer" not in state_dict:
                self.optimizer.load_state_dict(state_dict)
                return
            groups = []
            state = {}
            index = 0
            for saved_group, current_group in zip(state_dict["optimizer"]["param_groups"], self.optimizer.param_groups, strict=True):
                indices = []
                for parameter in current_group["params"]:
                    state[index] = {"exp_avg": torch.zeros_like(parameter)}
                    indices.append(index)
                    index += 1
                groups.append({**saved_group, "params": indices})
            self.optimizer.load_state_dict({"state": state, "param_groups": groups})

    for name, attributes in (
        ("emerging_optimizers.scalar_optimizers", {"Lion": Lion}),
        ("megatron.core.optimizer.distrib_optimizer", {"DistributedOptimizer": DistributedOptimizer}),
    ):
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    module = _load_module("optimizer_compat_test", _ROOT / "megatron/optimizer_compat.py", monkeypatch)
    monkeypatch.setattr(module, "version", lambda _package: "0.5.0")
    return SimpleNamespace(module=module, lion=Lion, distributed=DistributedOptimizer, calls=calls)


def _optimizer(environment: SimpleNamespace, step: int | None = None) -> SimpleNamespace:
    parameter = torch.nn.Parameter(torch.ones(2))
    inner = environment.lion([parameter])
    if step is not None:
        inner.step()
        inner.state[parameter]["step"] = step
    return SimpleNamespace(parameter=parameter, inner=inner, wrapped=environment.distributed(inner))


def test_unadapted_distributed_lion_loses_the_counter(environment: SimpleNamespace) -> None:
    trained = _optimizer(environment, 100)
    saved = trained.wrapped.state_dict()
    resumed = _optimizer(environment)
    resumed.wrapped.load_state_dict(saved)

    with pytest.raises(KeyError, match="step"):
        resumed.inner.step()


def test_lion_counter_roundtrips_and_advances(environment: SimpleNamespace) -> None:
    environment.module.install()
    checkpoint_step = 100
    trained = _optimizer(environment, checkpoint_step)
    saved = trained.wrapped.state_dict()
    frozen = copy.deepcopy(saved)
    resumed = _optimizer(environment)
    resumed.wrapped.load_state_dict(saved)

    assert saved == frozen
    assert saved["optimizer"]["param_groups"][0]["step"] == checkpoint_step
    assert resumed.inner.state[resumed.parameter]["step"] == checkpoint_step
    resumed.inner.step()
    assert resumed.inner.state[resumed.parameter]["step"] == checkpoint_step + 1
    assert resumed.wrapped.state_dict()["optimizer"]["param_groups"][0]["step"] == checkpoint_step + 1


@pytest.mark.parametrize("legacy", [False, True])
def test_cold_and_legacy_counters_start_at_zero(environment: SimpleNamespace, legacy: bool) -> None:
    environment.module.install()
    saved = _optimizer(environment).wrapped.state_dict()
    assert saved["optimizer"]["param_groups"][0]["step"] == 0
    if legacy:
        del saved["optimizer"]["param_groups"][0]["step"]
    resumed = _optimizer(environment)
    resumed.wrapped.load_state_dict(saved)

    assert resumed.inner.state[resumed.parameter]["step"] == 0
    resumed.inner.step()
    assert resumed.inner.state[resumed.parameter]["step"] == 1


@pytest.mark.parametrize("checkpoint_step", [None, 100])
def test_raw_optimizer_state_delegates_unchanged(
    environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, checkpoint_step: int | None,
) -> None:
    received = []
    original = environment.distributed.load_state_dict

    def load_state_dict(self: object, state_dict: dict) -> None:
        received.append(state_dict)
        original(self, state_dict)

    monkeypatch.setattr(environment.distributed, "load_state_dict", load_state_dict)
    environment.module.install()
    raw_state = _optimizer(environment, checkpoint_step).inner.state_dict()
    resumed = _optimizer(environment)
    resumed.wrapped.load_state_dict(raw_state)

    assert received == [raw_state]
    assert received[0] is raw_state
    assert "step" not in resumed.inner.param_groups[0]
    if checkpoint_step is None:
        assert resumed.inner.state == {}
    else:
        assert resumed.inner.state[resumed.parameter]["step"] == checkpoint_step
    resumed.inner.step()
    assert resumed.inner.state[resumed.parameter]["step"] == (checkpoint_step or 0) + 1


def test_multiple_and_empty_groups_keep_the_shared_counter(environment: SimpleNamespace) -> None:
    environment.module.install()
    parameters = [torch.nn.Parameter(torch.ones(2)) for _ in range(2)]
    inner = environment.lion([{"params": [parameters[0]], "tag": "first"}, {"params": []}, {"params": [parameters[1]], "tag": "last"}])
    inner.step()
    for state in inner.state.values():
        state["step"] = 100
    saved = environment.distributed(inner).state_dict()
    resumed = environment.lion([{"params": [parameter]} for parameter in parameters[:1]] + [{"params": []}, {"params": parameters[1:]}])
    environment.distributed(resumed).load_state_dict(saved)

    assert [group["step"] for group in saved["optimizer"]["param_groups"]] == [100, 100, 100]
    assert [state["step"] for state in resumed.state.values()] == [100, 100]
    assert resumed.param_groups[0]["tag"] == "first"
    assert resumed.param_groups[2]["tag"] == "last"


def test_empty_lion_groups_remain_empty(environment: SimpleNamespace) -> None:
    environment.module.install()
    inner = environment.lion([{"params": []}])
    wrapped = environment.distributed(inner)
    saved = wrapped.state_dict()
    wrapped.load_state_dict(saved)

    assert saved["optimizer"]["param_groups"][0]["step"] == 0
    assert inner.state == {}


def test_conflicting_loaded_group_counters_are_rejected(environment: SimpleNamespace) -> None:
    environment.module.install()
    inner = environment.lion([{"params": [torch.nn.Parameter(torch.ones(2))]} for _ in range(2)])
    wrapped = environment.distributed(inner)
    saved = wrapped.state_dict()
    saved["optimizer"]["param_groups"][1]["step"] = 1

    with pytest.raises(AssertionError, match="steps"):
        wrapped.load_state_dict(saved)
    assert environment.calls.loaded == 0


def test_lion_save_preserves_extra_fields_and_scaler(environment: SimpleNamespace) -> None:
    environment.module.install()
    trained = _optimizer(environment, 100)
    original = trained.inner.state_dict
    trained.inner.state_dict = lambda: {**original(), "extra": {"enabled": True}}
    trained.wrapped.grad_scaler = SimpleNamespace(state_dict=lambda: {"scale": 8})

    saved = trained.wrapped.state_dict()

    assert saved["optimizer"]["extra"] == {"enabled": True}
    assert saved["grad_scaler"] == {"scale": 8}
    assert "params" in trained.inner.param_groups[0]
    assert "step" not in trained.inner.param_groups[0]


def test_inconsistent_counters_are_rejected(environment: SimpleNamespace) -> None:
    environment.module.install()
    parameters = [torch.nn.Parameter(torch.ones(2)) for _ in range(2)]
    inner = environment.lion(parameters)
    inner.step()
    inner.state[parameters[1]]["step"] = 2

    with pytest.raises(AssertionError, match="steps"):
        environment.distributed(inner).state_dict()


def test_adam_and_stub_optimizers_delegate_unchanged(environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = object()
    loaded = []
    monkeypatch.setattr(environment.distributed, "state_dict", lambda _self: expected)
    monkeypatch.setattr(environment.distributed, "load_state_dict", lambda _self, state_dict: loaded.append(state_dict))
    environment.module.install()
    adam = torch.optim.AdamW([torch.nn.Parameter(torch.ones(2))])
    for inner in (adam, None):
        wrapped = environment.distributed(inner)
        assert wrapped.state_dict() is expected
        wrapped.load_state_dict(expected)
    assert loaded == [expected, expected]


def test_install_is_idempotent_and_preserves_signatures(environment: SimpleNamespace) -> None:
    original_save = environment.distributed.state_dict
    original_load = environment.distributed.load_state_dict
    environment.module.install()
    installed_save = environment.distributed.state_dict
    installed_load = environment.distributed.load_state_dict
    environment.module.install()

    assert environment.distributed.state_dict is installed_save
    assert environment.distributed.load_state_dict is installed_load
    assert installed_save.__wrapped__ is original_save
    assert installed_load.__wrapped__ is original_load
    assert inspect.signature(installed_save) == inspect.signature(original_save)
    assert inspect.signature(installed_load) == inspect.signature(original_load)


@pytest.mark.parametrize("installed_version", [None, "0.4.0", "0.6.0"])
def test_unaffected_versions_skip_installation(
    environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, installed_version: str | None,
) -> None:
    original = environment.distributed.state_dict

    def version(_package: str) -> str:
        if installed_version is None:
            raise environment.module.PackageNotFoundError
        return installed_version

    monkeypatch.setattr(environment.module, "version", version)
    environment.module.install()

    assert environment.distributed.state_dict is original


@pytest.mark.parametrize("entrypoint", ["integration", "provider"])
def test_both_entrypoints_install_shared_compatibility(monkeypatch: pytest.MonkeyPatch, entrypoint: str) -> None:
    installed = []
    module_name = "nvrx_checkpointing.megatron.optimizer_compat"
    compat = ModuleType(module_name)
    compat.install = lambda: installed.append(True)
    monkeypatch.setitem(sys.modules, module_name, compat)
    entry = _load_module(f"nvrx_checkpointing.megatron.{entrypoint}", _ROOT / f"megatron/{entrypoint}.py", monkeypatch)
    if entrypoint == "integration":
        for name in ("_install_async_queue_bindings", "_install_load_registration", "_install_save_wrapper", "_install_save_timer_wrapper"):
            monkeypatch.setattr(entry, name, lambda: None)
        entry.install()
    else:
        entry.compose_extra_args_provider(None)

    assert installed == [True]


def test_reference_provider_installs_without_native_save(environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    save_module = sys.modules.get("nvrx_checkpointing.megatron.save")
    original = environment.distributed.state_dict
    monkeypatch.setitem(sys.modules, "nvrx_checkpointing.megatron.optimizer_compat", environment.module)
    provider = _load_module("nvrx_checkpointing.megatron.provider", _ROOT / "megatron/provider.py", monkeypatch)

    provider.compose_extra_args_provider(None)

    assert environment.distributed.state_dict is not original
    assert sys.modules.get("nvrx_checkpointing.megatron.save") is save_module
