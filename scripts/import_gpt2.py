"""Load OpenAI's trained GPT-2 small weights into this project's GPT model, and save them as a checkpoint.

GPT-2 small has exactly the layout of model.py's defaults: 12 layers, hidden size 768, 12 heads, a 1,024-token
context and the same 50,257-token vocabulary. Its weights therefore fit the model one to one; only the parameter
names differ, and GPT-2 stores the weight matrices of its linear layers transposed.

OpenAI trained these weights on about 40 GB of web text, with far more computing power than a CPU has. They
show what this project's model code produces once it is properly trained, and they confirm the code is right:
if any part of the model differed from GPT-2, these weights would give nonsense.

The result loads like any other checkpoint, in the playground (gui.py) and in generate.py:
    python scripts/import_gpt2.py            # writes models/gpt2-openai/best.pt (about 500 MB)
"""
import argparse
import os
from dataclasses import asdict
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]  (one parameter is untyped in huggingface_hub)
from safetensors.torch import load_file  # pyright: ignore[reportUnknownVariableType]  (one parameter is untyped in safetensors)
from torch import Tensor

from data_loader import DATA_DIR, TokenBlocks
from model import GPT, GPTConfig

REPO = "openai-community/gpt2"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# model.py's names -> GPT-2's, applied in order to each parameter name
RENAMES = [("tok_emb.", "wte."), ("pos_emb.", "wpe."), ("lm_head.", "wte."), ("blocks.", "h."),
           ("attn.qkv.", "attn.c_attn."), ("attn.out_proj.", "attn.c_proj."),
           ("ffn.fc_in.", "mlp.c_fc."), ("ffn.fc_out.", "mlp.c_proj.")]
# GPT-2 implements these layers as Conv1D, which stores the weight as (inputs, outputs): nn.Linear's transpose.
TRANSPOSED = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


def gpt2_name(name: str) -> str:
    for ours, theirs in RENAMES:
        name = name.replace(ours, theirs)
    return name


def convert(gpt2: dict[str, Tensor], model: GPT) -> dict[str, Tensor]:
    """GPT-2's weights, renamed and reshaped into model's state dict."""
    gpt2 = {name.removeprefix("transformer."): t for name, t in gpt2.items()}
    state: dict[str, Tensor] = {}
    for name in model.state_dict():
        t = gpt2[gpt2_name(name)]
        state[name] = t.t().contiguous() if gpt2_name(name).endswith(TRANSPOSED) else t
    # Everything in GPT-2's file should be used, apart from its stored attention masks (not weights).
    used = {gpt2_name(name) for name in state}
    unused = [name for name in gpt2 if name not in used and not name.endswith((".attn.bias", ".attn.masked_bias"))]
    assert not unused, f"GPT-2 weights with no place in the model: {unused}"
    return state


@torch.no_grad()
def validation_loss(model: GPT, data_dir: Path, n_blocks: int, block_size: int) -> float:
    """Mean next-token loss on n_blocks blocks spread evenly over the validation split."""
    model.eval()
    val = TokenBlocks(data_dir / "val.bin", block_size, "uint16")
    picks = torch.linspace(0, len(val) - 1, n_blocks).long()
    losses: list[float] = []
    for i in picks:
        x, y = val[int(i)]
        loss: Tensor = model(x[None], y[None])[1]
        losses.append(float(loss))
        print(f"  block {len(losses)}/{n_blocks}: loss {losses[-1]:.3f}", flush=True)
    return sum(losses) / len(losses)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=MODELS_DIR / "gpt2-openai", help="folder for best.pt")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR, help="folder with val.bin, for the validation loss")
    p.add_argument("--eval-blocks", type=int, default=8, help="1,024-token validation blocks to measure the loss on")
    args = p.parse_args()

    print(f"Reading GPT-2 small from the Hugging Face Hub ({REPO}); the first run downloads 548 MB.")
    weights = load_file(hf_hub_download(REPO, "model.safetensors"))
    config = GPTConfig(gradient_checkpointing=False)  # GPT-2 small's layout: model.py's defaults
    model = GPT(config)
    model.load_state_dict(convert(weights, model))
    print(f"Loaded {model.num_params():,} parameters into model.GPT.")

    val_loss = None
    if (args.data_dir / "val.bin").exists() and args.eval_blocks > 0:
        print(f"Validation loss on {args.eval_blocks} blocks of {config.block_size} tokens of this project's Wikipedia data:")
        val_loss = validation_loss(model, args.data_dir, args.eval_blocks, config.block_size)
        print(f"Validation loss {val_loss:.3f} (perplexity {torch.tensor(val_loss).exp().item():,.1f})")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "best.pt"
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "config": asdict(config), "tokenizer": REPO, "val_loss": val_loss,
                "source": f"OpenAI's GPT-2 small weights ({REPO}), imported by scripts/import_gpt2.py"}, tmp)
    os.replace(tmp, path)
    print(f"Saved {path} ({path.stat().st_size / 1e6:.0f} MB). Open it in the playground, or run:\n"
          f"  python scripts/generate.py --checkpoint {path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path}")


if __name__ == "__main__":
    main()
