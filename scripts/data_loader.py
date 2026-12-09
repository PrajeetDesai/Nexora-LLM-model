"""PyTorch data loaders over the token files that prepare_data.py writes.

Each split's tokens (articles joined by <|endoftext|>) are cut into non-overlapping blocks of
block_size + 1 tokens. A block gives the model input x (all but its last token) and the target y
(the same tokens one position ahead), so y[t] is the token that follows x[0..t]. Blocks can span the
end of one article and the start of the next, as in GPT-2's training. The token files are memory-mapped,
so neither split is loaded into RAM.

    from data_loader import get_dataloaders
    train_loader, val_loader, meta = get_dataloaders(block_size=256, batch_size=32)
    for x, y in train_loader: ...      # x, y: int64 tensors of shape (batch_size, block_size)

Run this file to print a sample batch and check it.
"""
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

Batch = tuple[Tensor, Tensor]  # (x, y): inputs and next-token targets


class TokenBlocks(Dataset[Batch]):
    """Item i is (x, y): tokens [i*T, i*T + T) and [i*T + 1, i*T + T + 1) of a token file, T = block_size."""

    def __init__(self, path: Path, block_size: int, dtype: str):
        self.path = path
        self.block_size = block_size
        self.dtype = np.dtype(dtype)
        n_tokens = path.stat().st_size // self.dtype.itemsize
        self.n_blocks = (n_tokens - 1) // block_size
        # Mapped on first use, so each DataLoader worker process maps the file itself.
        self.tokens: np.memmap[Any, np.dtype[Any]] | None = None

    def __getstate__(self) -> dict[str, Any]:
        # Sent to worker processes without the map: pickling a memmap would copy the whole file.
        return {**self.__dict__, "tokens": None}

    def __len__(self) -> int:
        return self.n_blocks

    def __getitem__(self, i: int) -> Batch:
        if self.tokens is None:
            self.tokens = np.memmap(self.path, dtype=self.dtype, mode="r")
        start = i * self.block_size
        block = torch.as_tensor(self.tokens[start:start + self.block_size + 1].astype(np.int64))
        return block[:-1], block[1:]


def get_dataloaders(block_size: int = 256, batch_size: int = 32, num_workers: int = 0, data_dir: Path = DATA_DIR,
                    ) -> tuple[DataLoader[Batch], DataLoader[Batch], dict[str, Any]]:
    """Return (train_loader, val_loader, meta). Train batches are reshuffled every epoch; val stays in order."""
    meta: dict[str, Any] = json.loads((data_dir / "meta.json").read_text())
    train = TokenBlocks(data_dir / "train.bin", block_size, meta["dtype"])
    val = TokenBlocks(data_dir / "val.bin", block_size, meta["dtype"])
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=num_workers,
                              pin_memory=pin, persistent_workers=num_workers > 0)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=pin, persistent_workers=num_workers > 0)
    return train_loader, val_loader, meta


def main() -> None:
    from tokenizers import Tokenizer

    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")  # article text can hold characters the console cannot show
    train_loader, val_loader, meta = get_dataloaders()
    tokenizer = Tokenizer.from_pretrained(meta["tokenizer"])
    eot: int = meta["eot_token"]

    for name, loader in (("train", train_loader), ("val", val_loader)):
        ds = loader.dataset
        assert isinstance(ds, TokenBlocks)
        print(f"{name:<5} {len(ds):>8,} blocks of {ds.block_size} tokens -> {len(loader):>6,} batches of {loader.batch_size}")

    x, y = next(iter(train_loader))
    print(f"\nOne training batch: x {tuple(x.shape)} {x.dtype}, y {tuple(y.shape)} {y.dtype}")
    assert torch.equal(x[:, 1:], y[:, :-1]), "y should be x shifted one token ahead"
    assert 0 <= int(x.min()) and int(x.max()) < meta["vocab_size"], "token id outside the vocabulary"
    print("Checks passed: y is x shifted one token ahead; every id is inside the vocabulary.")

    print("\nSample 0, first 12 positions (input token -> token the model must predict):")
    for t in range(12):
        xi, yi = int(x[0, t]), int(y[0, t])
        print(f"  {xi:>6} {tokenizer.decode([xi])!r:<16} -> {yi:>6} {tokenizer.decode([yi])!r}")

    print("\nSample 0 decoded back to text (first 500 characters):")
    print(tokenizer.decode([int(i) for i in x[0]], skip_special_tokens=False)[:500])

    boundaries = (x == eot).nonzero()
    print(f"\n{len(boundaries)} article boundaries (<|endoftext|>, id {eot}) in this batch.")
    if len(boundaries):
        row, col = int(boundaries[0, 0]), int(boundaries[0, 1])
        context = tokenizer.decode([int(i) for i in x[row, max(0, col - 25):col + 25]], skip_special_tokens=False)
        print(f"Text around the first one: {context!r}")

    start = time.perf_counter()
    n = 0
    for n, _ in enumerate(train_loader, 1):
        if n == 300:
            break
    elapsed = time.perf_counter() - start
    print(f"\nLoader speed: {n} batches in {elapsed:.2f} s, {n * x.numel() / elapsed / 1e6:.1f}M tokens/s")


if __name__ == "__main__":
    main()
