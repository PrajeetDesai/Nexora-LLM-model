"""Device and precision selection for training scripts: the NVIDIA GPU when PyTorch can see one, otherwise the CPU."""
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        # Let float32 matmuls use TF32 tensor cores (RTX 30xx and newer); a large speedup for training.
        torch.set_float32_matmul_precision("high")
        return torch.device("cuda")
    return torch.device("cpu")


def get_amp_dtype(device: torch.device) -> torch.dtype | None:
    """The dtype for mixed precision (torch.autocast): bfloat16 on GPUs with native support (compute capability
    8.0+, RTX 30xx and newer); float16 on older GPUs, which needs a GradScaler so small gradients don't round
    to zero; None (plain float32) on a CPU, since CPUs without native bfloat16, like this machine's, run it
    hundreds of times slower than float32."""
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def autocast(device: torch.device, amp_dtype: torch.dtype | None) -> AbstractContextManager[Any]:
    """A context for forward passes: mixed precision in amp_dtype, or plain float32 when amp_dtype is None."""
    return torch.autocast(device.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()
