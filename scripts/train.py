"""Train the GPT model on the tokenized Wikipedia data.

Each optimizer step averages gradients over --grad-accum micro-batches of --batch-size sequences of
--seq-len tokens: by default 16 x 4 x 1,024 = 65,536 tokens, about 2,000 steps per epoch. The learning
rate warms up linearly for --warmup-steps, then follows a cosine curve down to 10% of its peak at the end
of the last epoch.

Every --eval-interval steps, the validation loss is measured on a fixed sample of validation blocks spread
evenly over the file, and the loss curve in models/<run>/loss_curve.png is redrawn. Training stops early
once the validation loss has failed to improve by --min-delta for --patience evaluations in a row.
Every --ckpt-interval steps, the full training state is saved to models/<run>/last.pt (overwritten each
time; about 1.5 GB for the 124M model). The weights with the best validation loss are kept in best.pt.
Ctrl+C saves a checkpoint before exiting, and --resume continues from last.pt exactly where it stopped.

    python scripts/train.py                                  # 3 epochs of the 124M model
    python scripts/train.py --resume                         # continue an interrupted run
    python scripts/train.py --batch-size 8 --grad-accum 8    # larger micro-batches, if GPU memory allows
"""
import argparse
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypedDict

import matplotlib

matplotlib.use("Agg")  # draw to files; no window
import matplotlib.pyplot as plt
import torch
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_loader import DATA_DIR, Batch, TokenBlocks
from device import autocast, get_amp_dtype, get_device
from model import GPT, GPTConfig

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


class TrainRecord(TypedDict):
    step: int
    loss: float           # mean training loss since the previous record
    lr: float
    tokens_per_s: int


class ValRecord(TypedDict):
    step: int
    loss: float


class History(TypedDict):
    train: list[TrainRecord]
    val: list[ValRecord]


class TrainState(TypedDict):
    """Everything besides the model, optimizer and scaler that --resume needs; saved in last.pt."""
    step: int
    history: History
    best_val: float       # lowest validation loss so far: the one best.pt holds
    plateau_ref: float    # validation loss that later ones must beat by --min-delta to count as progress
    bad_evals: int        # validation runs in a row without such progress


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", default="gpt124m", help="results go to models/<run-name>/")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR, help="folder with train.bin, val.bin and meta.json")
    p.add_argument("--resume", action="store_true", help="continue from models/<run-name>/last.pt")
    g = p.add_argument_group("model")
    g.add_argument("--n-layer", type=int, default=12)
    g.add_argument("--n-head", type=int, default=12)
    g.add_argument("--n-embd", type=int, default=768)
    g.add_argument("--dropout", type=float, default=0.0)
    g.add_argument("--seq-len", type=int, default=1024, help="tokens per sequence, and the model's context length")
    g.add_argument("--no-grad-checkpointing", action="store_true",
                   help="about 30%% faster, but needs much more GPU memory (scripts/model_summary.py measures both)")
    g = p.add_argument_group("optimization")
    g.add_argument("--epochs", type=float, default=3, help="length of training and of the learning-rate schedule")
    g.add_argument("--max-steps", type=int, help="stop after this step; the learning-rate schedule still spans --epochs")
    g.add_argument("--batch-size", type=int, default=4, help="sequences per micro-batch; lower it if the GPU runs out of memory")
    g.add_argument("--grad-accum", type=int, default=16, help="micro-batches per optimizer step")
    g.add_argument("--lr", type=float, default=6e-4, help="peak learning rate")
    g.add_argument("--min-lr-ratio", type=float, default=0.1, help="final learning rate, as a fraction of the peak")
    g.add_argument("--warmup-steps", type=int, default=200)
    g.add_argument("--weight-decay", type=float, default=0.1)
    g.add_argument("--grad-clip", type=float, default=1.0, help="largest gradient norm")
    g.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto",
                   help="auto: bf16 on GPUs that support it, fp16 on older GPUs, fp32 on CPU")
    g = p.add_argument_group("evaluation and saving")
    g.add_argument("--eval-interval", type=int, default=250, help="steps between validation runs")
    g.add_argument("--eval-batches", type=int, default=50, help="micro-batches in each validation run")
    g.add_argument("--patience", type=int, default=4, help="validation runs without improvement before stopping")
    g.add_argument("--min-delta", type=float, default=0.01, help="smallest drop in validation loss that counts")
    g.add_argument("--ckpt-interval", type=int, default=500, help="steps between checkpoints")
    g.add_argument("--log-interval", type=int, default=10, help="steps between training-loss readings")
    g.add_argument("--num-workers", type=int, help="data loader processes (default 2 on GPU, 0 on CPU)")
    g.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def lr_at(step: int, total_steps: int, args: argparse.Namespace) -> float:
    """Linear warmup to args.lr, then cosine decay to args.lr * args.min_lr_ratio at total_steps."""
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    progress = min(1.0, (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
    min_lr = args.lr * args.min_lr_ratio
    return min_lr + 0.5 * (args.lr - min_lr) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model: GPT, loader: DataLoader[Batch], device: torch.device, amp_dtype: torch.dtype | None) -> float:
    model.eval()
    total = torch.zeros((), device=device)
    for x, y in tqdm(loader, desc="validation", leave=False, dynamic_ncols=True):
        with autocast(device, amp_dtype):
            loss: Tensor = model(x.to(device, non_blocking=True), y.to(device, non_blocking=True))[1]
        total += loss.float()
    model.train()
    return float(total / len(loader))


# Chart colors: categorical slots 1 and 2, text inks, gridline and axis of the reference palette.
BLUE, ORANGE, INK, INK_2, GRID, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def plot_history(history: History, steps_per_epoch: int, path: Path, title: str) -> None:
    fig, (ax, ax_lr) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for a in (ax, ax_lr):
        a.grid(True, color=GRID, linewidth=0.8)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["left", "bottom"]].set_color(AXIS)
        a.tick_params(colors=INK_2, labelsize=9)
    train, val = history["train"], history["val"]
    if train:
        steps = [r["step"] for r in train]
        ax.plot(steps, [r["loss"] for r in train], color=BLUE, linewidth=1.5, label="training loss")
        ax_lr.plot(steps, [r["lr"] for r in train], color=INK_2, linewidth=1.5)
    if val:
        ax.plot([r["step"] for r in val], [r["loss"] for r in val], color=ORANGE, linewidth=1.5,
                marker="o", markersize=5, label="validation loss")
        best = min(val, key=lambda r: r["loss"])
        ax.annotate(f"best {best['loss']:.3f}", (best["step"], best["loss"]), textcoords="offset points",
                    xytext=(0, -15), ha="center", color=INK, fontsize=9)
    last = max([r["step"] for r in train] + [r["step"] for r in val], default=0)
    for epoch in range(1, (last - 1) // steps_per_epoch + 1):  # boundaries inside the plotted range only
        for a in (ax, ax_lr):
            a.axvline(epoch * steps_per_epoch, color=AXIS, linestyle="--", linewidth=0.8)
        ax.text(epoch * steps_per_epoch, 0.98, f" epoch {epoch + 1}", transform=ax.get_xaxis_transform(),
                va="top", color=INK_2, fontsize=8)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_ylabel("loss (cross-entropy)", color=INK_2)
    ax_lr.set_ylabel("learning rate", color=INK_2)
    ax_lr.set_xlabel("optimizer step", color=INK_2)
    if train or val:
        ax.legend(frameon=False, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)  # pyright: ignore[reportUnknownMemberType]  (matplotlib leaves part of its signature untyped)
    plt.close(fig)


def save_atomically(obj: dict[str, Any], path: Path) -> None:
    """Write to a temporary file, then rename, so an interruption never leaves a half-written checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)  # pyright: ignore[reportUnknownMemberType]  (torch leaves the seed parameter untyped)
    device = get_device()
    on_gpu = device.type == "cuda"
    amp_dtype = {"auto": get_amp_dtype(device), "fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
    num_workers = args.num_workers if args.num_workers is not None else (2 if on_gpu else 0)
    run_dir = MODELS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- Data ----
    meta: dict[str, Any] = json.loads((args.data_dir / "meta.json").read_text())
    train_ds = TokenBlocks(args.data_dir / "train.bin", args.seq_len, meta["dtype"])
    val_ds = TokenBlocks(args.data_dir / "val.bin", args.seq_len, meta["dtype"])
    # The same validation blocks every time, spread evenly over the file, so evaluations are comparable.
    n_eval = min(len(val_ds), args.eval_batches * args.batch_size)
    eval_blocks: list[int] = torch.linspace(0, len(val_ds) - 1, n_eval).long().numpy().tolist()
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, sampler=eval_blocks, pin_memory=on_gpu)
    blocks_per_step = args.batch_size * args.grad_accum
    tokens_per_step = blocks_per_step * args.seq_len
    steps_per_epoch = len(train_ds) // blocks_per_step
    if steps_per_epoch == 0:
        raise SystemExit("Not enough training data for one step: lower --batch-size, --grad-accum or --seq-len.")
    total_steps = math.ceil(args.epochs * steps_per_epoch)
    last_step = min(total_steps, args.max_steps or total_steps)

    # ---- Model, optimizer, precision ----
    config = GPTConfig(vocab_size=meta["vocab_size"], block_size=args.seq_len, n_layer=args.n_layer,
                       n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
                       gradient_checkpointing=not args.no_grad_checkpointing)
    model = GPT(config).to(device)
    optimizer = model.configure_optimizer(lr=args.lr, weight_decay=args.weight_decay, device_type=device.type)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)

    state: TrainState = {"step": 0, "history": {"train": [], "val": []}, "best_val": math.inf,
                         "plateau_ref": math.inf, "bad_evals": 0}
    if args.resume:
        ckpt = torch.load(run_dir / "last.pt", map_location=device)
        if ckpt["config"] != asdict(config):
            raise SystemExit(f"The checkpoint's model settings differ from these: {ckpt['config']}")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        state = ckpt["state"]
        del ckpt
        print(f"Resumed from {run_dir / 'last.pt'} at step {state['step']:,}")

    def checkpoint() -> dict[str, Any]:
        return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "config": asdict(config), "tokenizer": meta["tokenizer"], "state": state,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}

    def save_progress() -> None:
        (run_dir / "history.json").write_text(json.dumps(state["history"], indent=1))
        plot_history(state["history"], steps_per_epoch, run_dir / "loss_curve.png",
                     f"{args.run_name}: {model.num_params() / 1e6:.1f}M parameters, "
                     f"{tokens_per_step:,} tokens per step")

    precision = str(amp_dtype).removeprefix("torch.") + " autocast" if amp_dtype else "float32"
    print(f"Model: {model.num_params() / 1e6:.1f}M parameters on {torch.cuda.get_device_name(device) if on_gpu else 'CPU'}, "
          f"{precision}{' + GradScaler' if scaler.is_enabled() else ''}, "
          f"gradient checkpointing {'on' if config.gradient_checkpointing else 'off'}")
    print(f"Data: {len(train_ds) * args.seq_len:,} training tokens; each step is {args.grad_accum} x {args.batch_size} "
          f"sequences x {args.seq_len} tokens = {tokens_per_step:,} tokens; {steps_per_epoch:,} steps per epoch")
    print(f"Plan: steps {state['step']:,} to {last_step:,} of {total_steps:,} ({args.epochs:g} epochs); validation on "
          f"{n_eval * args.seq_len:,} tokens every {args.eval_interval} steps; checkpoint every {args.ckpt_interval} steps; "
          f"output in {run_dir}")

    # ---- Training loop ----
    bar = tqdm(total=last_step, initial=state["step"], unit="step", dynamic_ncols=True)
    loss_sum = torch.zeros((), device=device)  # summed on the device; read back only every log interval
    interval_start, interval_steps = time.perf_counter(), 0
    stop_reason = None
    try:
        while state["step"] < last_step and stop_reason is None:
            epoch, done = divmod(state["step"], steps_per_epoch)
            # Each epoch visits every training block once, in an order fixed by the seed and the epoch number;
            # on resume the blocks already used this epoch are skipped, so training continues exactly.
            order = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(args.seed + epoch))
            sampler: list[int] = order[done * blocks_per_step:].numpy().tolist()
            loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=True,
                                num_workers=num_workers, pin_memory=on_gpu,
                                prefetch_factor=4 if num_workers else None)  # batches each worker keeps ready
            batches = iter(loader)
            bar.set_description(f"epoch {epoch + 1}/{math.ceil(args.epochs)}")

            for _ in range(done, steps_per_epoch):
                lr = lr_at(state["step"], total_steps, args)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                for _ in range(args.grad_accum):
                    x, y = next(batches)
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    with autocast(device, amp_dtype):
                        loss: Tensor = model(x, y)[1]
                    # Gradients add up over the micro-batches. (torch leaves backward()'s parameters untyped.)
                    scaler.scale(loss / args.grad_accum).backward()  # pyright: ignore[reportUnknownMemberType]
                    loss_sum += loss.detach()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                state["step"] += 1
                step = state["step"]
                interval_steps += 1
                bar.update(1)

                if step % args.log_interval == 0 or step == last_step:
                    train_loss = (loss_sum / (interval_steps * args.grad_accum)).item()
                    tokens_per_s = interval_steps * tokens_per_step / (time.perf_counter() - interval_start)
                    state["history"]["train"].append({"step": step, "loss": train_loss, "lr": lr,
                                                      "tokens_per_s": round(tokens_per_s)})
                    loss_sum.zero_()
                    interval_start, interval_steps = time.perf_counter(), 0
                    postfix = {"loss": f"{train_loss:.3f}", "lr": f"{lr:.1e}", "tok/s": f"{tokens_per_s:,.0f}"}
                    if state["history"]["val"]:
                        postfix["val"] = f"{state['history']['val'][-1]['loss']:.3f}"
                    if on_gpu:
                        postfix["mem"] = f"{torch.cuda.max_memory_allocated() / 2**30:.1f}GB"
                    bar.set_postfix_str(", ".join(f"{k}={v}" for k, v in postfix.items()))
                    if not math.isfinite(train_loss):  # stop without saving, so last.pt keeps the last good state
                        stop_reason = f"training loss became {train_loss} at step {step}; last.pt is from before it"
                        break

                paused = False
                if step % args.eval_interval == 0 or step == last_step:
                    paused = True
                    val_loss = evaluate(model, val_loader, device, amp_dtype)
                    state["history"]["val"].append({"step": step, "loss": val_loss})
                    note = ""
                    if val_loss < state["best_val"]:
                        state["best_val"] = val_loss
                        save_atomically({"model": model.state_dict(), "config": asdict(config), "tokenizer": meta["tokenizer"], "step": step,
                                         "val_loss": val_loss}, run_dir / "best.pt")
                        note = "best so far, saved best.pt"
                    if val_loss < state["plateau_ref"] - args.min_delta:
                        state["plateau_ref"], state["bad_evals"] = val_loss, 0
                    else:
                        state["bad_evals"] += 1
                        note += f"{'; ' if note else ''}no gain of {args.min_delta} for {state['bad_evals']}/{args.patience} runs"
                        if state["bad_evals"] >= args.patience and stop_reason is None:
                            stop_reason = f"validation loss stopped improving (best {state['best_val']:.4f})"
                    train_loss = state["history"]["train"][-1]["loss"] if state["history"]["train"] else math.nan
                    tqdm.write(f"step {step:>6,} | train loss {train_loss:.4f} | val loss {val_loss:.4f} "
                               f"(perplexity {math.exp(val_loss):,.1f}) | {note}")
                    save_progress()

                if step % args.ckpt_interval == 0 or step == last_step or stop_reason:
                    paused = True
                    save_atomically(checkpoint(), run_dir / "last.pt")
                    tqdm.write(f"step {step:>6,} | saved checkpoint last.pt")

                if paused:  # keep evaluation and saving out of the tokens/s figure
                    interval_start = time.perf_counter()
                if step >= last_step or stop_reason:
                    break
            del batches, loader
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        bar.close()
        print(f"\nInterrupted: saving step {state['step']:,} to last.pt; run again with --resume to continue.")
        save_atomically(checkpoint(), run_dir / "last.pt")
    bar.close()
    save_progress()

    print(f"\n{'Stopped: ' + stop_reason if stop_reason else 'Finished'} at step {state['step']:,} "
          f"({state['step'] / steps_per_epoch:.2f} epochs, {state['step'] * tokens_per_step:,} tokens).")
    if math.isfinite(state["best_val"]):
        print(f"Best validation loss {state['best_val']:.4f} (perplexity {math.exp(state['best_val']):,.1f}), "
              f"weights in {run_dir / 'best.pt'}")
    print(f"Loss curve: {run_dir / 'loss_curve.png'}")


if __name__ == "__main__":
    main()
