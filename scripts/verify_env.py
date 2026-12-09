"""Check that the training packages import, and report whether PyTorch can use an NVIDIA GPU."""
import importlib
import importlib.metadata
import platform
import sys
import time

import torch

from device import get_device

print(f"{'python':<13} {platform.python_version()}  ({sys.executable})")
for name in ("torch", "transformers", "datasets", "tokenizers", "numpy", "matplotlib", "tqdm"):
    importlib.import_module(name)  # fails here if a package is missing or broken
    print(f"{name:<13} {importlib.metadata.version(name)}")
print()

cuda_build = torch.version.cuda
print(f"PyTorch CUDA build : {cuda_build or 'none (CPU-only build)'}")
print(f"CUDA available     : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        major, minor = torch.cuda.get_device_capability(i)
        total_memory = torch.cuda.mem_get_info(i)[1]
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}, {total_memory / 2**30:.1f} GiB, "
              f"compute capability {major}.{minor}")
    print(f"  bfloat16 support : {torch.cuda.is_bf16_supported()}")
elif cuda_build:
    print(f"  PyTorch was built for CUDA {cuda_build} but sees no GPU: run nvidia-smi, and check that "
          f"the driver supports CUDA {cuda_build}.")
else:
    print("  On a machine with an NVIDIA GPU, run setup_env.ps1 to install a CUDA build.")

device = get_device()
size = 2048
a = torch.randn(size, size, device=device)
b = torch.randn(size, size, device=device)
_ = a @ b  # warm-up
if device.type == "cuda":
    torch.cuda.synchronize()
start = time.perf_counter()
c = a @ b
if device.type == "cuda":
    torch.cuda.synchronize()
elapsed = time.perf_counter() - start
print(f"\nTraining device    : {device}")
print(f"{size}x{size} matmul    : {elapsed * 1000:.1f} ms ({2 * size**3 / elapsed / 1e9:.1f} GFLOP/s), "
      f"result finite: {bool(torch.isfinite(c).all())}")
