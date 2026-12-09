"""Tokenize the downloaded Wikipedia articles with GPT-2's tokenizer and split them 80/20 into train and val.

Each article is encoded with GPT-2's byte-level BPE (50,257 token ids) and followed by <|endoftext|>
(id 50256), which marks where one article ends once they are joined into one stream. A seeded shuffle
puts 80% of the articles in train and 20% in val; splitting whole articles, not a token stream, keeps
validation text out of training.

Writes to data/:
  train.bin, val.bin  the token ids in order, as uint16 (every GPT-2 id is below 65,536)
  meta.json           tokenizer, vocab size, dtype and counts; data_loader.py reads it
"""
import argparse
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TOKENIZER = "openai-community/gpt2"
DTYPE = np.uint16

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--val-fraction", type=float, default=0.2, help="share of articles for validation (default 0.2)")
parser.add_argument("--seed", type=int, default=1337, help="seed for the train/val shuffle")
parser.add_argument("--batch-size", type=int, default=1024, help="articles per tokenizer call")
args = parser.parse_args()
reconfigure = getattr(sys.stdout, "reconfigure", None)
if reconfigure is not None:
    reconfigure(errors="replace")  # article text can hold characters the console cannot show


def read_texts(path: Path, batch_size: int) -> Iterator[list[str]]:
    """The article texts in a parquet file, batch_size articles at a time."""
    # pyarrow-stubs leaves the type of the columns parameter open, hence the ignore.
    batches = pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=["text"])  # pyright: ignore[reportUnknownMemberType]
    for batch in batches:
        yield batch.to_pydict()["text"]


tokenizer = Tokenizer.from_pretrained(TOKENIZER)
eot = tokenizer.token_to_id("<|endoftext|>")
assert tokenizer.get_vocab_size() <= np.iinfo(DTYPE).max + 1

files = [p for p in sorted((DATA_DIR / "raw").rglob("*.parquet")) if ".cache" not in p.parts]
if not files:
    raise SystemExit("No parquet files in data/raw: run scripts/download_data.py first.")
n_docs = sum(pq.ParquetFile(f).metadata.num_rows for f in files)

# Show what tokenization does to the start of the first article.
first: dict[str, list[Any]] = pq.ParquetFile(files[0]).read_row_group(0, columns=["title", "text"]).to_pydict()  # pyright: ignore[reportUnknownMemberType]
title: str = first["title"][0]
sample: str = first["text"][0][:300]
ids = tokenizer.encode(sample, add_special_tokens=False).ids
print(f'Sample: first 300 characters of the article "{title}"\n')
print(sample)
print(f"\n-> {len(ids)} tokens, {len(sample) / len(ids):.1f} characters per token")
print(f"ids:    {ids[:20]}")
print(f"pieces: {[tokenizer.decode([i]) for i in ids[:20]]}")
print(f"decode(ids) == text: {tokenizer.decode(ids) == sample}\n")

rng = np.random.default_rng(args.seed)
is_val = rng.permutation(n_docs) < round(args.val_fraction * n_docs)

stats: dict[str, dict[str, int]] = {split: {"articles": 0, "tokens": 0, "text_bytes": 0} for split in ("train", "val")}
doc = 0
start = time.perf_counter()
with open(DATA_DIR / "train.bin", "wb") as train_out, open(DATA_DIR / "val.bin", "wb") as val_out, \
        tqdm(total=n_docs, unit="article", smoothing=0.05) as bar:
    out = {"train": train_out, "val": val_out}
    for path in files:
        for texts in read_texts(path, args.batch_size):
            encodings = tokenizer.encode_batch_fast(texts, add_special_tokens=False)
            if doc == 0:  # check on the first batch that decoding gives back the exact text
                decoded = tokenizer.decode_batch([e.ids for e in encodings])
                bad = sum(d != t for d, t in zip(decoded, texts))
                tqdm.write(f"Round trip on the first {len(texts)} articles: {len(texts) - bad} exact, {bad} differ")
            chunks: dict[str, list[np.ndarray[Any, np.dtype[np.uint16]]]] = {"train": [], "val": []}
            for k, encoding in enumerate(encodings):
                split = "val" if is_val[doc + k] else "train"
                tokens = np.array(encoding.ids + [eot], dtype=DTYPE)
                chunks[split].append(tokens)
                stats[split]["articles"] += 1
                stats[split]["tokens"] += len(tokens)
                stats[split]["text_bytes"] += len(texts[k].encode("utf-8"))
            for split, arrays in chunks.items():
                if arrays:
                    np.concatenate(arrays).tofile(out[split])
            doc += len(texts)
            bar.update(len(texts))
elapsed = time.perf_counter() - start

meta = {
    "tokenizer": TOKENIZER,
    "vocab_size": tokenizer.get_vocab_size(),
    "eot_token": eot,
    "dtype": np.dtype(DTYPE).name,
    "val_fraction": args.val_fraction,
    "seed": args.seed,
    "source": [f.relative_to(DATA_DIR).as_posix() for f in files],
    "splits": stats,
}
(DATA_DIR / "meta.json").write_text(json.dumps(meta, indent=2))

total_tokens = sum(s["tokens"] for s in stats.values())
total_bytes = sum(s["text_bytes"] for s in stats.values())
print(f"\nTokenized {n_docs:,} articles ({total_bytes / 1e6:.0f} MB of text) in {elapsed / 60:.1f} min, "
      f"{total_tokens / elapsed / 1e6:.2f}M tokens/s")
print(f"{'split':<6}{'articles':>10}{'tokens':>14}{'share':>8}{'text MB':>9}{'bytes/token':>13}  file")
for split, s in stats.items():
    print(f"{split:<6}{s['articles']:>10,}{s['tokens']:>14,}{s['tokens'] / total_tokens:>8.1%}"
          f"{s['text_bytes'] / 1e6:>9.0f}{s['text_bytes'] / s['tokens']:>13.2f}  data/{split}.bin "
          f"({(DATA_DIR / f'{split}.bin').stat().st_size / 1e6:.0f} MB)")
