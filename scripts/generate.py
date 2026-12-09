"""Generate text with a trained GPT checkpoint, one token at a time.

For each new token the model scores every vocabulary entry; those scores are then reshaped, in this order:
  repetition penalty  makes tokens already in the text less likely (1.0 = off)
  temperature         divides the scores: below 1 sharpens the distribution, above 1 flattens it;
                      0 always takes the most likely token (greedy)
  top-k               keeps only the k most likely tokens (0 = off)
  top-p               keeps the fewest most-likely tokens whose probabilities add up to p (1.0 = off)
and the token is drawn from what remains. Keys and values of earlier tokens are cached, so each new token
costs one position's work; past the model's context length, the oldest tokens drop out of view.

    python scripts/generate.py --prompt "The history of Rome"
    python scripts/generate.py --checkpoint models/gpt124m/best.pt --temperature 0.7 --top-k 40
    python scripts/generate.py            # no --prompt: type prompts one after another
"""
import argparse
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]  (one parameter is untyped in huggingface_hub)
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from device import autocast, get_amp_dtype, get_device
from model import GPT, GPTConfig

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_TOKENIZER = "openai-community/gpt2"

Candidate = tuple[int, str, float, float]  # (token id, token text, model probability, probability after the settings)


@dataclass
class Settings:
    """Sampling settings. generate() reads them again before every token, so changes apply mid-generation."""
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.95
    repetition_penalty: float = 1.0
    max_new_tokens: int = 200
    stop_at_end_of_text: bool = True
    seed: int | None = None  # None: a fresh random seed each time, reported in Generation.seed


@dataclass
class Step:
    """One generated token."""
    token_id: int
    text: str            # text this token completes; "" while a multi-byte character is still incomplete
    probability: float   # its probability in the distribution it was drawn from
    candidates: list[Candidate]  # the likeliest tokens by model probability, plus the drawn token
    end_of_text: bool = False


@dataclass
class Generation:
    """Filled in while generate() runs: the seed used and why generation ended."""
    seed: int = 0
    end_reason: str = ""
    steps: list[Step] = field(default_factory=list[Step])


@dataclass
class LoadedModel:
    model: GPT
    tokenizer: Tokenizer
    device: torch.device
    amp_dtype: torch.dtype | None
    path: Path
    step: int | None
    val_loss: float | None

    @property
    def end_of_text(self) -> int:
        token = self.tokenizer.token_to_id("<|endoftext|>")
        assert token is not None, "the tokenizer has no <|endoftext|> token"
        return token

    def describe(self) -> str:
        parts = [f"{self.path.parent.name}/{self.path.name}", f"{self.model.num_params() / 1e6:.1f}M parameters",
                 f"context {self.model.config.block_size} tokens"]
        if self.step is not None:
            parts.append(f"trained {self.step:,} steps")
        if self.val_loss is not None:
            parts.append(f"validation loss {self.val_loss:.3f}")
        device = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"
        precision = str(self.amp_dtype).removeprefix("torch.") if self.amp_dtype else "float32"
        parts.append(f"{device}, {precision}")
        return " | ".join(parts)


def load_tokenizer(name: str) -> Tokenizer:
    """The tokenizer from the local Hugging Face cache, downloading it only if it isn't there yet."""
    try:
        return Tokenizer.from_file(hf_hub_download(name, "tokenizer.json", local_files_only=True))
    except Exception:
        return Tokenizer.from_pretrained(name)


def find_checkpoints(models_dir: Path = MODELS_DIR) -> list[Path]:
    """Checkpoints under models/, best.pt files first, newest first within each kind."""
    found = list(models_dir.glob("*/best.pt")) + list(models_dir.glob("*/last.pt"))
    return sorted(found, key=lambda p: (p.name != "best.pt", -p.stat().st_mtime))


def load_model(path: Path, device: torch.device | None = None) -> LoadedModel:
    """Load best.pt (weights only) or last.pt (full training state; only the weights are read)."""
    path = Path(path)
    device = device or get_device()
    # mmap: tensors are read from disk only when used, so last.pt's optimizer state is never loaded
    ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    config = GPTConfig(**ckpt["config"])
    config.dropout, config.gradient_checkpointing = 0.0, False
    model = GPT(config)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    state = ckpt.get("state", {})
    val_losses = [r["loss"] for r in state.get("history", {}).get("val", [])]
    return LoadedModel(
        model=model,
        tokenizer=load_tokenizer(ckpt.get("tokenizer", DEFAULT_TOKENIZER)),
        device=device,
        amp_dtype=get_amp_dtype(device),
        path=path,
        step=ckpt.get("step", state.get("step")),
        val_loss=ckpt.get("val_loss", val_losses[-1] if val_losses else None),
    )


def next_token_distribution(logits: torch.Tensor, context_ids: list[int], s: Settings,
                            ) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (model probabilities, probabilities after the repetition penalty, temperature, top-k and top-p)."""
    logits = logits.float()
    model_probs = torch.softmax(logits, dim=-1)
    if s.repetition_penalty != 1.0 and context_ids:
        logits = logits.clone()
        seen = torch.tensor(sorted(set(context_ids)), device=logits.device)
        scores = logits[seen]
        # Shrink positive scores and push negative ones further down, so the penalty always lowers them.
        logits[seen] = torch.where(scores > 0, scores / s.repetition_penalty, scores * s.repetition_penalty)
    if s.temperature <= 0:
        probs = torch.zeros_like(logits)
        probs[logits.argmax()] = 1.0
        return model_probs, probs
    logits = logits / s.temperature
    if 0 < s.top_k < logits.numel():
        kth_largest = torch.topk(logits, s.top_k).values[-1]
        logits = logits.masked_fill(logits < kth_largest, float("-inf"))
    if s.top_p < 1.0:
        sorted_logits, order = torch.sort(logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        # Drop a token once the more likely tokens before it already reach top_p; the likeliest always stays.
        drop = torch.cumsum(sorted_probs, dim=-1) - sorted_probs >= s.top_p
        logits = logits.scatter(0, order, sorted_logits.masked_fill(drop, float("-inf")))
    return model_probs, torch.softmax(logits, dim=-1)


@torch.no_grad()
def generate(lm: LoadedModel, prompt: str, settings: Settings, stop: threading.Event | None = None,
             record: Generation | None = None, n_candidates: int = 8) -> Iterator[Step]:
    """Yield a Step for each new token. stop: an optional threading.Event that ends generation early.
    record, if given, receives the seed and the reason generation ended."""
    record = record if record is not None else Generation()
    model, tokenizer, device = lm.model, lm.tokenizer, lm.device
    block_size = model.config.block_size
    generator = torch.Generator(device=device)
    record.seed = settings.seed if settings.seed is not None else generator.seed()
    generator.manual_seed(record.seed)

    # An empty prompt starts the way every training article did: right after <|endoftext|>.
    context = tokenizer.encode(prompt, add_special_tokens=False).ids or [lm.end_of_text]
    cache = model.new_cache()
    with autocast(device, lm.amp_dtype):
        logits, _ = model(torch.tensor([context[-block_size:]], device=device), cache=cache, last_only=True)
    cached = min(len(context), block_size)
    decoder = DecodeStream(skip_special_tokens=False)

    n_new = 0
    while True:
        if stop is not None and stop.is_set():
            record.end_reason = "stopped"
            return
        if n_new >= settings.max_new_tokens:
            record.end_reason = f"reached {settings.max_new_tokens} new tokens"
            return
        model_probs, probs = next_token_distribution(logits[0, -1], context[-block_size:], settings)
        token = int(torch.multinomial(probs, 1, generator=generator))
        top = [int(i) for i in torch.topk(model_probs, n_candidates).indices]
        if token not in top:
            top.append(token)
        step = Step(token_id=token, text="", probability=float(probs[token]),
                    candidates=[(i, tokenizer.decode([i], skip_special_tokens=False), float(model_probs[i]),
                                 float(probs[i])) for i in top],
                    end_of_text=token == lm.end_of_text)
        n_new += 1
        if step.end_of_text and settings.stop_at_end_of_text:
            record.end_reason = "the model ended the text (<|endoftext|>)"
            record.steps.append(step)
            yield step
            return
        step.text = decoder.step(tokenizer, token) or ""
        record.steps.append(step)
        yield step

        context.append(token)
        with autocast(device, lm.amp_dtype):
            if cached < block_size:  # room left: feed only the new token, reusing the cache
                logits, _ = model(torch.tensor([[token]], device=device), cache=cache, last_only=True)
                cached += 1
            else:  # context is full: slide the window and recompute over the last block_size tokens
                logits, _ = model(torch.tensor([context[-block_size:]], device=device), last_only=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, help="default: the newest best.pt under models/")
    p.add_argument("--prompt", help="text to continue; omit to type prompts interactively")
    defaults = Settings()
    p.add_argument("--temperature", type=float, default=defaults.temperature)
    p.add_argument("--top-k", type=int, default=defaults.top_k)
    p.add_argument("--top-p", type=float, default=defaults.top_p)
    p.add_argument("--repetition-penalty", type=float, default=defaults.repetition_penalty)
    p.add_argument("--max-new-tokens", type=int, default=defaults.max_new_tokens)
    p.add_argument("--seed", type=int)
    p.add_argument("--keep-going", action="store_true", help="don't stop when the model emits <|endoftext|>")
    args = p.parse_args()
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")  # the console may not be able to show every character

    path = args.checkpoint or next(iter(find_checkpoints()), None)
    if path is None:
        sys.exit("No checkpoint found under models/. Train one with scripts/train.py, or pass --checkpoint.")
    lm = load_model(path)
    print(f"Loaded {lm.describe()}")
    settings = Settings(args.temperature, args.top_k, args.top_p, args.repetition_penalty,
                        args.max_new_tokens, not args.keep_going, args.seed)

    prompts = [args.prompt] if args.prompt is not None else None
    while True:
        if prompts is None:
            try:
                prompt = input("\nPrompt (empty line to quit): ")
            except EOFError:
                break
            if not prompt:
                break
        elif prompts:
            prompt = prompts.pop()
        else:
            break
        print(f"\n{prompt}", end="", flush=True)
        record = Generation()
        start = time.perf_counter()
        for step in generate(lm, prompt, settings, record=record):
            print(step.text, end="", flush=True)
        elapsed = time.perf_counter() - start
        n = len(record.steps)
        print(f"\n\n[{n} tokens in {elapsed:.1f} s, {n / elapsed:.1f} tokens/s; seed {record.seed}; "
              f"{record.end_reason}]")


if __name__ == "__main__":
    main()
