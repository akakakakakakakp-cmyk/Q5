"""How fast is the reader on this computer, compared with ordinary PyTorch?

One layer at a time, the way a chat model uses it: one input at a time (writing
an answer) and 32 at a time (reading a question)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, List

import torch
import torch.nn.functional as F

from . import codec, layers, rotation
from .engine import Packed

LAYERS = [(896, 896, "صغير 0.5B"), (4864, 896, "صغير 0.5B"), (4096, 4096, "كبير 7B"), (11008, 4096, "كبير 7B")]


def _best(f: Callable, cuda: bool, seconds: float = 0.4) -> float:
    f()
    best, t0 = 1e9, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        if cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        if cuda:
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return best


def packed_layer(n: int, k: int, rates=(2, 3, 4)) -> layers.QLinear:
    """A layer with random bytes: the speed does not depend on the values."""
    kr = rotation.factor(k)[0]
    v = torch.tensor(rates, dtype=torch.uint8).repeat_interleave(-(-n // len(rates) // 64) * 64)[:n]
    parts = [(r, torch.randint(0, 256, (int((v == r).sum()), -(-kr // r)), dtype=torch.uint8)) for r in sorted(set(v.tolist()))]
    return layers.QLinear(k, n).fill(Packed(codec.Encoded(parts, torch.ones(n), v), rotation.random_signs(k, 0), None, 0.0))


def run_bench(out: str = "", log=print) -> List[Dict]:
    from .hf import best_dtype
    cuda = torch.cuda.is_available()
    dev = "cuda" if cuda else "cpu"
    dtype = best_dtype(dev)
    log(f"الجهاز: {torch.cuda.get_device_name(0) if cuda else 'المعالج'}   ·   الأصلي بصيغة {str(dtype).split('.')[-1]}")
    log(f"{'الطبقة':<16}{'مدخلات':>8}{'الأصلي':>14}{'Q5':>14}{'أسرع':>10}{'أصغر':>8}")
    rows = []
    for n, k, name in LAYERS:
        w = torch.randn(n, k, dtype=dtype, device=dev)
        q = packed_layer(n, k).to(dev)
        for m in (1, 32):
            x = torch.randn(m, k, dtype=dtype, device=dev)
            a, b = _best(lambda: F.linear(x, w), cuda), _best(lambda: q(x), cuda)
            small = n * k * 2 / q.nbytes()
            rows.append({"rows": n, "columns": k, "inputs": m, "original_ms": a * 1e3, "q5_ms": b * 1e3, "smaller": small})
            log(f"{f'{n}x{k}':<16}{m:>8}{a * 1e3:>11.3f} ms{b * 1e3:>11.3f} ms{a / b:>9.2f}x{small:>7.1f}x")
    log("(أسرع: أكبر من 1 يعني القارئ أسرع من الأصلي)")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps({"device": dev, "rows": rows}, indent=2), encoding="utf-8")
    return rows
