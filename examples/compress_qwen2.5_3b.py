"""Example: compress Qwen2.5-3B-Instruct (6.2 GB -> 1.03 GB) and test it.

Usage (from the repository folder):
    python examples/compress_qwen2.5_3b.py compress          # add --cpu to compress without a graphics card
    python examples/compress_qwen2.5_3b.py chat              # needs an NVIDIA card; writes q5_3b_result.txt
Download the model once first (it works offline after that):
    python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-3B-Instruct')"
"""
import os
import sys
import time
from pathlib import Path

# the model was downloaded beforehand: never wait on the internet
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

HERE = Path(__file__).resolve().parent.parent          # the repository folder
sys.path.insert(0, str(HERE))

MODEL = "Qwen/Qwen2.5-3B-Instruct"
OUT = HERE / "models" / "Qwen2.5-3B-Instruct"
PROMPTS = ["اكتب قصة قصيرة عن ولد يعيش قرب النيل.",
           "What is the capital of Sudan, and what river runs through it?",
           "اشرح باختصار لماذا تكون السماء زرقاء."]


def compress():
    from q5.cli import main
    dev = "cuda" if "--cpu" not in sys.argv else "cpu"
    return main(["compress", MODEL, str(OUT), "--device", dev])


def chat_test():
    import torch
    from q5 import gpu_cupy, hf
    lines = [f"CuPy reader: {gpu_cupy.available()}"]
    t = time.time()
    model, tok = hf.load_hf(str(OUT), "cuda")
    lines.append(f"loaded in {time.time() - t:.0f} s, GPU memory {torch.cuda.memory_allocated() / 2**30:.2f} GB")
    for p in PROMPTS:
        msgs = [{"role": "user", "content": p}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        if not torch.is_tensor(ids):                                   # newer transformers return a dict here
            ids = ids["input_ids"]
        ids = ids.to("cuda")
        torch.cuda.synchronize()
        t = time.time()
        out = model.generate(ids, max_new_tokens=120, do_sample=False)
        torch.cuda.synchronize()
        n = out.shape[1] - ids.shape[1]
        dt = time.time() - t
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        lines += [f"\n### {p}", f"[{n} tokens in {dt:.1f} s = {n / dt:.1f} tokens/s]", text]
    lines.append(f"\npeak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    (HERE / "q5_3b_result.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    {"compress": compress, "chat": chat_test}[sys.argv[1]]()
