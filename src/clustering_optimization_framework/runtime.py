"""Small helpers shared by the command-line scripts.

Import this module before numpy when calling :func:`limit_blas_threads`: BLAS reads the
thread settings only once, when it is first loaded.
"""

import os
import time


def limit_blas_threads(n: int = 1) -> None:
    """One BLAS thread per process, for scripts that parallelise over worker processes."""
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, str(n))


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def resolve_device(device: str = "auto") -> str:
    """Torch device name; "auto" picks CUDA when it is available, otherwise the CPU."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
