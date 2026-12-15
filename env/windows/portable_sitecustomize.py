"""Register bundled Windows CUDA DLLs without modifying the system PATH."""

import os
import sys
from pathlib import Path

_dll_handles = []
if sys.platform == "win32":
    _site = Path(sys.executable).parent / "Lib" / "site-packages"
    _directories = [
        _site / "torch" / "lib",
        _site / "nvidia" / "cuda_runtime" / "bin",
        _site / "tensorrt_libs",
        _site / "tensorrt_cu12_libs",
    ]
    for _directory in _directories:
        if _directory.is_dir():
            _dll_handles.append(os.add_dll_directory(str(_directory)))
            os.environ["PATH"] = str(_directory) + os.pathsep + os.environ.get("PATH", "")
