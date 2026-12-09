"""Build the GPT model, print a layer-by-layer summary and its parameter count, set up AdamW with mixed
precision, and check it with a few next-token-prediction training steps on Wikipedia batches.

The defaults are GPT-2 small's layout: 12 layers, 768 hidden size, 12 heads, 1,024-token context.
The checks use 4 sequences of 1,024 tokens on a GPU, and 2 sequences of 128 on a CPU.

    python scripts/model_summary.py
    python scripts/model_summary.py --batch-size 8                         # see GPU memory at a larger batch
    python scripts/model_summary.py --n-layer 4 --n-embd 256 --n-head 4    # a smaller model
"""
import argparse
import math
import sys
import time
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from data_loader import get_dataloaders
from device import autocast, get_amp_dtype, get_device
from model import GPT, GPTConfig

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--n-layer", type=int, default=12)
parser.add_argument("--n-head", type=int, default=12)
parser.add_argument("--n-embd", type=int, default=768)
parser.add_argument("--block-size", type=int, default=1024, help="longest context, in tokens")
parser.add_argument("--batch-size", type=int, help="sequences per batch in the checks (default 4 on GPU, 2 on CPU)")
parser.add_argument("--seq-len", type=int, help="tokens per sequence in the checks (default block size on GPU, 128 on CPU)")
parser.add_argument("--steps", type=int, default=8, help="training steps in the last check")
parser.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto",
                    help="auto: bf16 on GPUs that support it, fp16 on older GPUs, fp32 on CPU")
args = parser.parse_args()


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def gb(n_bytes: float) -> str:
    return f"{n_bytes / 2**30:.2f} GB"


def submodules(module: nn.Module) -> list[tuple[str, nn.Module]]:
    """(dotted name, module) for every module inside module, such as ("blocks.0.attn", <CausalSelfAttention>)."""
    # torch leaves named_modules() unannotated, hence the ignore.
    return [(name, m) for name, m in module.named_modules() if name]  # pyright: ignore[reportUnknownVariableType]


torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]  (torch leaves the seed parameter untyped)
device = get_device()
on_gpu = device.type == "cuda"
amp_dtype = {"auto": get_amp_dtype(device), "fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
batch_size = args.batch_size or (4 if on_gpu else 2)
seq_len = args.seq_len or (args.block_size if on_gpu else 128)

train_loader, _, meta = get_dataloaders(block_size=seq_len, batch_size=batch_size)
x, y = (t.to(device) for t in next(iter(train_loader)))

config = GPTConfig(vocab_size=meta["vocab_size"], block_size=args.block_size,
                   n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
model = GPT(config).to(device)
print(f"Device: {torch.cuda.get_device_name(device) if on_gpu else 'CPU'}")
print(f"Config: {config}\n")

# ---- Layer-by-layer summary, with output shapes from one forward pass over a full-length sequence ----
shapes: dict[str, tuple[int, ...]] = {}
ForwardHook = Callable[[nn.Module, tuple[Any, ...], Tensor], None]


def record_shape(name: str) -> ForwardHook:
    def hook(module: nn.Module, inputs: tuple[Any, ...], output: Tensor) -> None:
        # Must return None: a returned value would replace the module's output.
        shapes.setdefault(name, tuple(output.shape))
    return hook


hooks = [m.register_forward_hook(record_shape(name)) for name, m in submodules(model)]
model.eval()
with torch.no_grad():
    model(torch.zeros(1, config.block_size, dtype=torch.long, device=device))
model.train()
for h in hooks:
    h.remove()

rows: list[tuple[str, str, tuple[int, ...] | str, str]] = []
for name, m in submodules(model):
    if isinstance(m, (nn.Dropout, nn.ModuleList)):
        continue
    parts = name.split(".")
    if parts[0] == "blocks":
        if parts[1] != "0":
            continue  # every block has the same layout as block 0
        label = name if len(parts) == 2 else "  " * (len(parts) - 2) + parts[-1]
    else:
        label = name
    if name == "ln_f" and config.n_layer > 1:
        rows.append(("blocks.1" if config.n_layer == 2 else f"blocks.1-{config.n_layer - 1}",
                     f"{config.n_layer - 1} x Block", shapes["blocks.0"],
                     f"{(config.n_layer - 1) * count(model.blocks[0]):,}"))
    params = "tied to tok_emb" if m is model.lm_head else f"{count(m):,}"
    rows.append((label, type(m).__name__, shapes.get(name, ""), params))

print(f"{'Layer':<20}{'Type':<21}{'Output shape':<19}{'Params':>15}")
print("-" * 75)
for label, kind, shape, params in rows:
    print(f"{label:<20}{kind:<21}{str(shape):<19}{params:>15}")
print("-" * 75)

# ---- Parameter count ----
total = model.num_params()
tok, pos = model.tok_emb.weight.numel(), model.pos_emb.weight.numel()
per_block = count(model.blocks[0])
assert total == tok + pos + config.n_layer * per_block + count(model.ln_f)
print("\nParameters")
for label, n_params in [("token embedding (also the output layer)", tok), ("position embedding", pos),
                        (f"{config.n_layer} blocks x {per_block:,}", config.n_layer * per_block),
                        ("final LayerNorm", count(model.ln_f)), ("total", total),
                        ("total without embeddings", total - tok - pos)]:
    millions = f"  ({n_params / 1e6:.1f}M)" if label.startswith("total") else ""
    print(f"  {label:<40}{n_params:>14,}{millions}")
print(f"Training memory before activations: weights {gb(4 * total)} + gradients {gb(4 * total)} "
      f"+ AdamW moments {gb(8 * total)} = {gb(16 * total)} (all float32; mixed precision keeps float32 weights)")

# ---- Optimizer and precision ----
optimizer = model.configure_optimizer(lr=6e-4, weight_decay=0.1, betas=(0.9, 0.95), device_type=device.type)
scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
print("\nOptimizer: AdamW, lr 6e-4, betas (0.9, 0.95), eps 1e-8, fused" if on_gpu else
      "\nOptimizer: AdamW, lr 6e-4, betas (0.9, 0.95), eps 1e-8")
for group in optimizer.param_groups:
    print(f"  weight decay {group['weight_decay']}: {len(group['params'])} tensors, "
          f"{sum(p.numel() for p in group['params']):,} parameters")
print(f"Mixed precision: {'autocast to ' + str(amp_dtype).removeprefix('torch.') if amp_dtype else 'off (float32)'}"
      f"{', with GradScaler' if scaler.is_enabled() else ''}")
print(f"Gradient checkpointing: {'on' if config.gradient_checkpointing else 'off'}")
print(f"Objective: next-token prediction, cross-entropy of y = x shifted one token ahead; "
      f"check batch {batch_size} x {seq_len} tokens")

failures: list[str] = []


def check(ok: bool, message: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {message}")
    if not ok:
        failures.append(message)


print("\nChecks")
# Causal masking: changing a token must not change the predictions at earlier positions.
model.eval()
n = min(32, seq_len)
idx = x[:1, :n]
changed = idx.clone()
changed[0, n // 2] = (changed[0, n // 2] + 1) % config.vocab_size
with torch.no_grad():
    before, _ = model(idx)
    after, _ = model(changed)
model.train()
check(torch.allclose(before[:, :n // 2], after[:, :n // 2], atol=1e-4)
      and not torch.allclose(before[:, n // 2:], after[:, n // 2:], atol=1e-4),
      f"causal mask: changing token {n // 2} changes only the predictions at positions {n // 2} and later")


# Gradient checkpointing must give the same loss and gradients as storing every activation.
def loss_and_grads(checkpointing: bool) -> tuple[float, Tensor, int]:
    """The loss, every gradient flattened into one tensor, and the peak GPU memory in bytes (0 on a CPU)."""
    model.config.gradient_checkpointing = checkpointing
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    with autocast(device, amp_dtype):
        loss: Tensor = model(x, y)[1]
    loss.backward()  # pyright: ignore[reportUnknownMemberType]  (torch leaves backward()'s parameters untyped)
    peak = torch.cuda.max_memory_allocated() if on_gpu else 0
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    model.zero_grad(set_to_none=True)
    return loss.item(), grads, peak


loss_off, grads_off, peak_off = loss_and_grads(False)
loss_on, grads_on, peak_on = loss_and_grads(True)
model.config.gradient_checkpointing = config.gradient_checkpointing
rel_diff = ((grads_on - grads_off).abs().max() / grads_off.abs().max()).item()
del grads_on, grads_off
check(abs(loss_on - loss_off) < 1e-3 and rel_diff < 1e-3,
      f"gradient checkpointing: same loss ({loss_on:.4f} vs {loss_off:.4f}), "
      f"largest gradient difference {rel_diff:.1e} of the largest gradient")
if on_gpu:
    print(f"         peak GPU memory for one step: {gb(peak_on)} with checkpointing, {gb(peak_off)} without")

# Training steps on one fixed batch: the loss should start near random guessing and fall as the model fits it.
print(f"\nTraining {args.steps} steps on one batch ({x.numel():,} tokens):")
if on_gpu:
    torch.cuda.reset_peak_memory_stats()
losses: list[float] = []
for step in range(1, args.steps + 1):
    start = time.perf_counter()
    scale = scaler.get_scale()
    with autocast(device, amp_dtype):
        loss: Tensor = model(x, y)[1]
    scaler.scale(loss).backward()  # pyright: ignore[reportUnknownMemberType]  # with float16, scales the loss up so small gradients survive
    scaler.unscale_(optimizer)             # back to true gradients before clipping
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)                 # skipped if float16 gradients overflowed
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    losses.append(loss.item())
    elapsed = time.perf_counter() - start
    skipped = " (step skipped: float16 overflow, loss scale lowered)" if scaler.get_scale() < scale else ""
    print(f"  step {step}: loss {losses[-1]:.3f}, gradient norm {float(grad_norm):.2f}, "
          f"{elapsed:.2f} s, {x.numel() / elapsed:,.0f} tokens/s{skipped}")
if on_gpu:
    print(f"  peak GPU memory: {gb(torch.cuda.max_memory_allocated())}")

uniform = math.log(config.vocab_size)
check(abs(losses[0] - uniform) < 1.0,
      f"first loss {losses[0]:.2f} is near ln({config.vocab_size:,}) = {uniform:.2f}, the loss of guessing uniformly")
check(losses[-1] < losses[0] - 1.0, f"loss fell from {losses[0]:.2f} to {losses[-1]:.2f}")

if failures:
    sys.exit(f"\n{len(failures)} check(s) failed.")
print("\nAll checks passed.")
