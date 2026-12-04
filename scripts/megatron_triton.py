# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# ruff: noqa: INP001
"""Install the selected Megatron revision's Triton compatibility shim."""

from __future__ import annotations

import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory

import triton.language as tl


def _install_shim(directory: Path, shim: Path) -> None:
    module = "_megatron_block_ptr_compat"
    initializer = directory / "__init__.py"
    source = initializer.read_text()
    load_shim = f"from . import {module}"
    with TemporaryDirectory(dir=directory) as scratch:
        staged_shim = Path(scratch) / f"{module}.py"
        shutil.copyfile(shim, staged_shim)
        staged_shim.replace(directory / staged_shim.name)
        if load_shim not in source.splitlines():
            staged_init = Path(scratch) / initializer.name
            staged_init.write_text(f"{source}\n{load_shim}\n")
            staged_init.replace(initializer)


def _link_entries(source: Path, destination: Path, skip: set[str]) -> None:
    for entry in source.iterdir():
        if entry.name not in skip:
            (destination / entry.name).symlink_to(entry)


def install(shim: Path) -> None:
    """Keep the Triton build and install the upstream lowering when needed."""
    if callable(getattr(tl, "advance", None)) and callable(getattr(tl, "make_block_ptr", None)):
        return

    language = Path(tl.__file__).parent.resolve()
    environment = Path(sys.prefix).resolve()
    if sys.prefix != sys.base_prefix and not language.is_relative_to(environment):
        site = Path(sysconfig.get_path("purelib"))
        with TemporaryDirectory(dir=site) as scratch:
            triton = Path(scratch) / "triton"
            overlay_language = triton / "language"
            overlay_language.mkdir(parents=True)
            _link_entries(language.parent, triton, {"language", "__pycache__"})
            _link_entries(language, overlay_language, {"__init__.py", "__pycache__", "_megatron_block_ptr_compat.py"})
            shutil.copyfile(language / "__init__.py", overlay_language / "__init__.py")
            _install_shim(overlay_language, shim)
            triton.rename(site / triton.name)
    else:
        _install_shim(language, shim)

    subprocess.run(
        [sys.executable, "-c", "import triton.language as tl; assert callable(tl.advance) and callable(tl.make_block_ptr)"],
        check=True,
    )


if __name__ == "__main__":
    install(Path(sys.argv[1]))
