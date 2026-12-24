# MiniLLM — Modern From-Scratch LLM + Fine-Tuning

A lightweight, low-bandwidth, low-disk-space LLM project (~3.15M parameters, ~12.6 MB checkpoint) using modern architecture upgrades:

- **Byte-Level BPE Tokenizer** (`tokenizers`)
- **RoPE** (Rotary Position Embeddings)
- **RMSNorm** & **SwiGLU** MLP
- **Grouped-Query Attention (GQA)** with PyTorch `scaled_dot_product_attention`
- **Weight Tying**
- **2-Stage Pipeline:** Phase 1 Pretraining (`train.py`) -> Phase 2 Supervised Fine-Tuning (`finetune.py`)

## Usage

```powershell
cd mini-llm
.\.venv\Scripts\Activate.ps1

# 1. Prepare data (use your own .txt/.md or --download-sample for ~170 KB)
python prepare_data.py --download-sample

# 2. Phase 1: Pretrain from scratch
python train.py --max-iters 1500
python generate.py --ckpt checkpoints/pretrained.pt --prompt "Alice was beginning"

# 3. Phase 2: Fine-tune the same model (Chat / Instructions)
python finetune.py --ckpt checkpoints/pretrained.pt --sft-data data/sft_sample.jsonl
python generate.py --ckpt checkpoints/finetuned.pt --chat
```


In a typical company app, a REST API (FastAPI, Flask, Django, etc.) is the serving layer—it exposes HTTP endpoints like POST /chat that receive requests from a frontend and pass them to a model.



Difference between Chatgpt and my model?

The core engine is the same family (both are decoder-only Transformers that tokenize text with BPE, predict the next token, and go through Pretraining + SFT). The differences are scale, post-training, and serving: