import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from config import ModelConfig, TrainConfig
from model import MiniLLM
from tokenizer_utils import load_tokenizer


def get_batch(
    data: np.memmap, batch_size: int, block_size: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack(
        [torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [
            torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64))
            for i in ix
        ]
    )
    return x.to(device), y.to(device)


def get_lr(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_iters:
        return cfg.learning_rate * (step + 1) / cfg.warmup_iters
    if step >= cfg.max_iters:
        return cfg.min_lr
    progress = (step - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


@torch.no_grad()
def estimate_loss(
    model: MiniLLM,
    train_data: np.memmap,
    val_data: np.memmap,
    batch_size: int,
    block_size: int,
    eval_iters: int,
    device: str,
) -> dict[str, float]:
    model.eval()
    out = {}
    for split, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def configure_optimizer(model: MiniLLM, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: Pretrain MiniLLM from scratch.")
    parser.add_argument("--max-iters", type=int, default=TrainConfig.max_iters)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--lr", type=float, default=TrainConfig.learning_rate)
    args = parser.parse_args()

    tcfg = TrainConfig(max_iters=args.max_iters, batch_size=args.batch_size, learning_rate=args.lr)
    torch.manual_seed(tcfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data_dir = Path(tcfg.data_dir)
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")

    tokenizer = load_tokenizer(tcfg.tokenizer_path)
    mcfg = ModelConfig(vocab_size=tokenizer.get_vocab_size())

    model = MiniLLM(mcfg).to(device)
    print(f"Device: {device} | Parameters: {model.count_parameters():,}")

    optimizer = configure_optimizer(model, tcfg.learning_rate, tcfg.weight_decay)
    ckpt_dir = Path(tcfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    t0 = time.time()
    for step in range(tcfg.max_iters):
        lr = get_lr(step, tcfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if step % tcfg.eval_interval == 0 or step == tcfg.max_iters - 1:
            losses = estimate_loss(
                model, train_data, val_data, tcfg.batch_size, mcfg.block_size, tcfg.eval_iters, device
            )
            dt = time.time() - t0
            print(
                f"step {step:4d}/{tcfg.max_iters} | "
                f"train {losses['train']:.4f} | val {losses['val']:.4f} | "
                f"lr {lr:.2e} | {dt:.1f}s"
            )
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "model_config": mcfg.__dict__,
                        "step": step,
                        "val_loss": best_val_loss,
                    },
                    ckpt_dir / "pretrained.pt",
                )
            t0 = time.time()

        optimizer.zero_grad(set_to_none=True)
        for _ in range(tcfg.grad_accum_steps):
            x, y = get_batch(train_data, tcfg.batch_size, mcfg.block_size, device)
            _, loss = model(x, y)
            (loss / tcfg.grad_accum_steps).backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        optimizer.step()

    print(f"Pretraining complete. Best val loss: {best_val_loss:.4f} -> checkpoints/pretrained.pt")


if __name__ == "__main__":
    main()
