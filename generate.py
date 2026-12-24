import argparse
import torch

from config import ModelConfig
from model import MiniLLM
from tokenizer_utils import load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text or chat with MiniLLM.")
    parser.add_argument("--ckpt", type=str, default="checkpoints/pretrained.pt")
    parser.add_argument("--tokenizer", type=str, default="data/tokenizer.json")
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--max-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--chat", action="store_true", help="Use <|user|>/<|assistant|> chat mode.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    mcfg = ModelConfig(**ckpt["model_config"])
    model = MiniLLM(mcfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    tokenizer = load_tokenizer(args.tokenizer)
    eos_id = tokenizer.token_to_id("<|eos|>")
    user_id = tokenizer.token_to_id("<|user|>")
    asst_id = tokenizer.token_to_id("<|assistant|>")

    if args.prompt:
        if args.chat:
            ids = [user_id] + tokenizer.encode(args.prompt).ids + [asst_id]
        else:
            ids = tokenizer.encode(args.prompt).ids
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(idx, args.max_tokens, args.temperature, args.top_k, eos_id)
        gen_ids = out[0, len(ids) :].tolist() if args.chat else out[0].tolist()
        print(tokenizer.decode(gen_ids, skip_special_tokens=True))
        return

    print("Interactive mode (type 'exit' to quit):")
    while True:
        text = input("\nYou> ").strip()
        if text.lower() in {"exit", "quit"}:
            break
        if not text:
            continue
        if args.chat:
            ids = [user_id] + tokenizer.encode(text).ids + [asst_id]
        else:
            ids = tokenizer.encode(text).ids
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(idx, args.max_tokens, args.temperature, args.top_k, eos_id)
        gen_ids = out[0, len(ids) :].tolist() if args.chat else out[0].tolist()
        print(f"LLM> {tokenizer.decode(gen_ids, skip_special_tokens=True)}")


if __name__ == "__main__":
    main()
