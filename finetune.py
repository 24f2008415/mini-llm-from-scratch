import argparse
import json
import random
from pathlib import Path
from typing import List, Tuple

import torch

from config import ModelConfig
from model import MiniLLM
from tokenizer_utils import load_tokenizer
from train import configure_optimizer


def build_sft_examples(
    jsonl_path: Path, tokenizer, block_size: int
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Format {"user": ..., "assistant": ...} pairs and mask loss on user tokens (-100)."""
    user_tok = tokenizer.token_to_id("<|user|>")
    asst_tok = tokenizer.token_to_id("<|assistant|>")
    eos_tok = tokenizer.token_to_id("<|eos|>")

    examples: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt_ids = [user_tok] + tokenizer.encode(row["user"].strip()).ids + [asst_tok]
        answer_ids = tokenizer.encode(row["assistant"].strip()).ids + [eos_tok]

        full_ids = (prompt_ids + answer_ids)[: block_size + 1]
        if len(full_ids) < 2:
            continue

        x = torch.tensor(full_ids[:-1], dtype=torch.long)
        y = torch.tensor(full_ids[1:], dtype=torch.long)

        # Mask user prompt tokens so the model only learns to predict the assistant reply
        prompt_mask_len = max(0, len(prompt_ids) - 1)
        y[:prompt_mask_len] = -100
        examples.append((x, y))

    if not examples:
        raise ValueError(f"No valid SFT examples found in {jsonl_path}")
    return examples


def collate_batch(
    batch: List[Tuple[torch.Tensor, torch.Tensor]], pad_id: int, device: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    max_len = max(x.size(0) for x, _ in batch)
    xs = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    ys = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        xs[i, : x.size(0)] = x
        ys[i, : y.size(0)] = y
    return xs.to(device), ys.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Fine-tune pretrained MiniLLM (SFT).")
    parser.add_argument("--ckpt", type=str, default="checkpoints/pretrained.pt")
    parser.add_argument("--sft-data", type=str, default="data/sft_sample.jsonl")
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer.json")
    parser.add_argument("--out", type=str, default="checkpoints/finetuned.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    mcfg = ModelConfig(**ckpt["model_config"])
    model = MiniLLM(mcfg).to(device)
    model.load_state_dict(ckpt["model_state"])

    tokenizer = load_tokenizer(args.tokenizer)
    pad_id = tokenizer.token_to_id("<|pad|>") or 0
    examples = build_sft_examples(Path(args.sft_data), tokenizer, mcfg.block_size)
    print(f"Loaded {len(examples)} SFT examples. Fine-tuning on {device}...")

    optimizer = configure_optimizer(model, lr=args.lr, weight_decay=0.01)
    model.train()

    for epoch in range(1, args.epochs + 1):
        random.shuffle(examples)
        total_loss = 0.0
        steps = 0
        for i in range(0, len(examples), args.batch_size):
            batch = examples[i : i + args.batch_size]
            x, y = collate_batch(batch, pad_id, device)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            steps += 1
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:3d}/{args.epochs} | sft loss {total_loss / steps:.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": mcfg.__dict__,
        },
        args.out,
    )
    print(f"Fine-tuned checkpoint saved -> {args.out}")


if __name__ == "__main__":
    main()
