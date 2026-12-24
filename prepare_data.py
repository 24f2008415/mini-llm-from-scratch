import argparse
import ssl
import urllib.request
from pathlib import Path
from typing import List

import numpy as np

from config import ModelConfig
from tokenizer_utils import train_bpe_tokenizer

# Tiny (~170 KB) public-domain book from Project Gutenberg for zero-bloat testing
SAMPLE_BOOK_URL = "https://www.gutenberg.org/cache/epub/11/pg11.txt"


def collect_text_files(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        files = sorted(
            [p for p in input_path.rglob("*") if p.suffix in {".txt", ".md"}]
        )
        if not files:
            raise FileNotFoundError(f"No .txt or .md files found in {input_path}")
        return files
    raise FileNotFoundError(f"Input path not found: {input_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train BPE tokenizer and pack text into compact uint16 binary shards."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw.txt",
        help="Path to a .txt/.md file or directory of text files.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data",
        help="Output directory for tokenizer.json, train.bin, and val.bin.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=ModelConfig.vocab_size,
        help="BPE vocabulary size (default: 4096).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Fraction of tokens reserved for validation.",
    )
    parser.add_argument(
        "--download-sample",
        action="store_true",
        help="Download a tiny (~170 KB) public-domain sample text to data/raw.txt.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    input_path = Path(args.input)

    if args.download_sample and not input_path.exists():
        print(f"Downloading tiny sample text (~170 KB) to {input_path}...")
        input_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import truststore

            ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        except ImportError:
            ctx = ssl.create_default_context()
        with urllib.request.urlopen(SAMPLE_BOOK_URL, context=ctx, timeout=30) as resp:
            input_path.write_bytes(resp.read())

    files = collect_text_files(input_path)
    print(f"Found {len(files)} text file(s).")

    tok_path = out_dir / "tokenizer.json"
    print(f"Training BPE tokenizer (vocab_size={args.vocab_size})...")
    tokenizer = train_bpe_tokenizer(
        [str(f) for f in files], str(tok_path), vocab_size=args.vocab_size
    )
    eos_id = tokenizer.token_to_id("<|eos|>")

    all_ids: List[int] = []
    for f in files:
        text = f.read_text(encoding="utf-8", errors="ignore")
        ids = tokenizer.encode(text).ids
        all_ids.extend(ids)
        if eos_id is not None:
            all_ids.append(eos_id)

    arr = np.array(all_ids, dtype=np.uint16)
    split_idx = int(len(arr) * (1.0 - args.val_ratio))
    train_arr = arr[:split_idx]
    val_arr = arr[split_idx:]

    (out_dir / "train.bin").write_bytes(train_arr.tobytes())
    (out_dir / "val.bin").write_bytes(val_arr.tobytes())

    print(
        f"Saved tokenizer -> {tok_path} ({tok_path.stat().st_size / 1024:.1f} KB)\n"
        f"Saved train.bin -> {len(train_arr):,} tokens ({train_arr.nbytes / 1024:.1f} KB)\n"
        f"Saved val.bin   -> {len(val_arr):,} tokens ({val_arr.nbytes / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
