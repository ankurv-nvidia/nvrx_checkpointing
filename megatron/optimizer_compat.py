# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# ruff: noqa: ANN401, PLC0415

"""Preserves distributed Lion counters with Emerging Optimizers 0.5."""

from __future__ import annotations

from functools import wraps
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

_LION_STEP_MARKER = "_nvrx_lion_step_compat_installed"


def _uniform_step(counters: Iterable[Any]) -> int | None:
    steps = {int(counter) for counter in counters}
    if len(steps) > 1:
        raise AssertionError(f"steps: {steps}")
    return next(iter(steps), None)


def _optimizer_step(optimizer: Any) -> int:
    step = _uniform_step(state["step"] for state in optimizer.state.values() if "step" in state)
    if step is None:
        step = _uniform_step(group["step"] for group in optimizer.param_groups if group.get("step") is not None)
    return 0 if step is None else step


def _restore_optimizer_step(optimizer: Any) -> None:
    step = _uniform_step(group["step"] for group in optimizer.param_groups if group.get("step") is not None)
    step = _optimizer_step(optimizer) if step is None else step
    for group in optimizer.param_groups:
        group["step"] = step
        for parameter in group["params"]:
            optimizer.state[parameter]["step"] = step


def install() -> None:
    """Installs counter preservation for distributed Lion with version 0.5."""
    try:
        installed_version = version("emerging-optimizers")
    except PackageNotFoundError:
        return
    if installed_version.split(".")[:2] != ["0", "5"]:
        return

    from emerging_optimizers.scalar_optimizers import Lion
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    if getattr(DistributedOptimizer, _LION_STEP_MARKER, False):
        return

    original_state_dict = DistributedOptimizer.state_dict
    original_load_state_dict = DistributedOptimizer.load_state_dict

    @wraps(original_state_dict)
    def state_dict(self: Any) -> Any:
        if not isinstance(self.optimizer, Lion):
            return original_state_dict(self)
        step = _optimizer_step(self.optimizer)
        inner_state = self.optimizer.state_dict()
        common_state = {key: value for key, value in inner_state.items() if key != "state"}
        common_state["param_groups"] = [
            {**{key: value for key, value in group.items() if key != "params"}, "step": step}
            for group in inner_state["param_groups"]
        ]
        result = {"optimizer": common_state}
        if self.grad_scaler:
            result["grad_scaler"] = self.grad_scaler.state_dict()
        return result

    @wraps(original_load_state_dict)
    def load_state_dict(self: Any, state_dict: Any) -> Any:
        if not isinstance(self.optimizer, Lion) or "optimizer" not in state_dict:
            return original_load_state_dict(self, state_dict)
        common_state = state_dict["optimizer"]
        step = _uniform_step(group["step"] for group in common_state["param_groups"] if group.get("step") is not None)
        step = 0 if step is None else step
        state_dict = {
            **state_dict,
            "optimizer": {**common_state, "param_groups": [{**group, "step": step} for group in common_state["param_groups"]]},
        }
        result = original_load_state_dict(self, state_dict)
        _restore_optimizer_step(self.optimizer)
        return result

    DistributedOptimizer.state_dict = state_dict
    DistributedOptimizer.load_state_dict = load_state_dict
    setattr(DistributedOptimizer, _LION_STEP_MARKER, True)


__all__ = ["install"]
