"""Download English Wikipedia articles from the Hugging Face Hub into data/raw.

Source: wikimedia/wikipedia, 2023-11-01 English dump, stored as 41 parquet shards. Shard 0 is a
420 MB download holding 156,289 articles and about 700 MB of text; later shards hold 550-600 MB each.
Interrupted downloads resume where they stopped.
"""
import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]  (one parameter is untyped in huggingface_hub)

REPO = "wikimedia/wikipedia"
SHARD = "20231101.en/train-{:05d}-of-00041.parquet"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--shards", type=int, default=1, help="how many shards to download, from shard 0 (default 1)")
args = parser.parse_args()

for i in range(args.shards):
    path = Path(hf_hub_download(REPO, SHARD.format(i), repo_type="dataset", local_dir=RAW_DIR))
    print(f"{path}  ({path.stat().st_size / 1e6:.0f} MB)")
