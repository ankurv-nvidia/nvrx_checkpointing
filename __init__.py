# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
import importlib
import sys
from pathlib import Path

SHLIB_PATH = Path(importlib.util.find_spec("nvrx_checkpointing.checkpoint").origin)
SERVER_PATH = SHLIB_PATH.parent / "checkpoint_server"

# pytest also imports this file as the root package of a source checkout, named after the checkout directory.
if __name__ == "nvrx_checkpointing":
    # check if buildinline is available without try catch
    spec = importlib.util.find_spec("nvrx_checkpointing.buildinline")
    if spec is not None:
        from . import buildinline

        sys.path.insert(0, buildinline.get_path_dir().as_posix())

    from . import ckpt_diag

    ckpt_diag.enable_checkpoint_server_core_dumps(SERVER_PATH)
