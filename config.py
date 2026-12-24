from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int = 2  # Grouped-Query Attention (must divide n_head)
    n_embd: int = 192
    dropout: float = 0.05
    rope_theta: float = 10000.0
    tie_weights: bool = True  # Share input embedding & output head weights


@dataclass
class TrainConfig:
    data_dir: str = "data"
    tokenizer_path: str = "data/tokenizer.json"
    checkpoint_dir: str = "checkpoints"
    batch_size: int = 16
    grad_accum_steps: int = 2
    max_iters: int = 1500
    eval_interval: int = 150
    eval_iters: int = 20
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_iters: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 42
