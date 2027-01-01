"""A packed chat model running completely inside the C reader (CPU).

Python is called once per word instead of a few hundred times, which matters
for small models: most of the time of the usual path is spent between the
layers, not in them. Used for Llama-style models (Llama, Mistral, Qwen2, Qwen3);
everything else goes through the ordinary PyTorch path.
"""
from __future__ import annotations

import ctypes
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch

from . import layers

KINDS = ("llama", "mistral", "qwen2", "qwen3")


class _CChat(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int64) for n in ("d", "heads", "kv", "hd", "layers", "cap")] + \
               [("eps", ctypes.c_float), ("rope_gain", ctypes.c_float)] + \
               [(n, ctypes.c_void_p) for n in ("L", "table", "head", "where", "norms", "qk", "last", "freq", "K", "V")]


def why_not(model) -> Optional[str]:
    """None when the C path can run this model, else the reason."""
    c = model.config
    if layers.reader() is None:
        return "no C compiler"
    if getattr(c, "model_type", "") not in KINDS:
        return f"model type {getattr(c, 'model_type', '?')}"
    if getattr(c, "hidden_act", "silu") not in ("silu", "swish"):
        return "activation"
    if getattr(c, "use_sliding_window", False) or (c.model_type == "mistral" and getattr(c, "sliding_window", None)):
        return "sliding window"
    base = model.model
    if next(iter(base.norm.parameters())).device.type != "cpu":
        return "not on the CPU"
    for b in base.layers:
        for m in _seven(b):
            if type(m) is not layers.QLinear:
                return "some layers are not packed"
    if not isinstance(base.embed_tokens, layers.QEmbedding) or base.embed_tokens.gain != 1:
        return "word table is not packed"
    if not isinstance(model.lm_head, (layers.TiedHead, layers.QLinear)):
        return "output layer is not packed"
    kind = getattr(base.rotary_emb, "rope_type", "default")
    if kind in ("dynamic", "longrope"):
        return f"rope type {kind}"
    return None


def _seven(b):
    a, m = b.self_attn, b.mlp
    return a.q_proj, a.k_proj, a.v_proj, a.o_proj, m.gate_proj, m.up_proj, m.down_proj


class FastChat:
    def __init__(self, model):
        reason = why_not(model)
        if reason:
            raise ValueError(reason)
        c, base = model.config, model.model
        self.model, self.lib = model, layers.reader()
        L = [m for b in base.layers for m in _seven(b)]
        arr = (layers._CLayer * len(L))()
        for i, m in enumerate(L):
            m._handle()
            ctypes.pointer(arr[i])[0] = m._c[0]
        flat = lambda ts: np.ascontiguousarray(np.stack([t.detach().float().numpy() for t in ts]))
        norms = flat([n.weight for b in base.layers for n in (b.input_layernorm, b.post_attention_layernorm)])
        qk = None
        if hasattr(base.layers[0].self_attn, "q_norm"):
            qk = flat([n.weight for b in base.layers for n in (b.self_attn.q_norm, b.self_attn.k_norm)])
        last = base.norm.weight.detach().float().numpy().copy()
        rope = base.rotary_emb
        freq = rope.inv_freq.float().numpy().copy()
        self.heads, self.kv = c.num_attention_heads, c.num_key_value_heads
        self.hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        table, head = base.embed_tokens, model.lm_head
        head = head._table if isinstance(head, layers.TiedHead) else head
        table._handle(), head._handle()
        where = table.places().to(torch.int32).numpy().copy()
        self.vocab = head.n
        eps = getattr(base.norm, "variance_epsilon", getattr(base.norm, "eps", c.rms_norm_eps))
        self.c = _CChat(c.hidden_size, self.heads, self.kv, self.hd, len(base.layers), 0, eps,
                        float(getattr(rope, "attention_scaling", 1.0)), ctypes.addressof(arr),
                        ctypes.addressof(table._c[0]), ctypes.addressof(head._c[0]), where.ctypes.data, norms.ctypes.data,
                        None if qk is None else qk.ctypes.data, last.ctypes.data, freq.ctypes.data)
        self._keep = (arr, norms, qk, last, freq, table, head, L, where)
        self.lib.q5_chat.restype = ctypes.c_int
        self.lib.q5_chat.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
                                     ctypes.c_void_p]
        self.K = self.V = None
        self.pos = 0

    def reset(self) -> None:
        self.pos = 0

    def _room(self, n: int) -> None:
        cap = self.c.cap
        if self.pos + n <= cap:
            return
        new = max(256, 2 * cap, self.pos + n)
        shape = (self.c.layers, new, self.kv * self.hd)
        K, V = np.empty(shape, np.float32), np.empty(shape, np.float32)
        if self.pos:
            K[:, :self.pos], V[:, :self.pos] = self.K[:, :self.pos], self.V[:, :self.pos]
        self.K, self.V = K, V
        self.c.cap, self.c.K, self.c.V = new, K.ctypes.data, V.ctypes.data

    def feed(self, ids: Sequence[int], every: bool = False) -> np.ndarray:
        """Read words; returns the scores of the next word (or after every word)."""
        x = np.ascontiguousarray(np.asarray(ids, np.int64))
        if x.size == 0 or x.min() < 0 or x.max() >= self.c_table_rows():
            raise ValueError("word numbers outside the table")
        self._room(x.size)
        out = np.empty((x.size, self.vocab) if every else self.vocab, np.float32)
        r = self.lib.q5_chat(ctypes.addressof(self.c), x.ctypes.data, x.size, self.pos, int(every), out.ctypes.data)
        if r:
            raise MemoryError("Q5 reader ran out of memory")
        self.pos += x.size
        return out

    def c_table_rows(self) -> int:
        return self._keep[5].n

    @torch.no_grad()
    def difference(self, ids: Sequence[int]) -> float:
        """Self-check: how far these answers are from those of the ordinary PyTorch path (KL divergence per word:
        about 0.01 from rounding alone, more than 1 when something is really wrong)."""
        keep, self.pos = self.pos, 0
        a = torch.from_numpy(self.feed(ids, every=True)).log_softmax(-1)
        self.pos = keep
        b = self.model(torch.tensor([list(ids)]), use_cache=False).logits[0].float().log_softmax(-1)
        d = float((b.exp() * (b - a)).sum(-1)[1:].mean())              # nothing is known before the first word
        return d if d == d else float("inf")

    def generate(self, ids: Sequence[int], max_new: int = 256, stop: Sequence[int] = (), temperature: float = 0.0,
                 top_p: float = 0.9, top_k: int = 40, repetition: float = 1.0, seed: Optional[int] = None,
                 on_word: Optional[Callable[[int], None]] = None, history: Sequence[int] = ()) -> List[int]:
        """history: words it has read before (only used to discourage repetition)."""
        rng = np.random.default_rng(seed)
        out: List[int] = []
        seen = list(history) + list(ids)
        scores = self.feed(ids)
        for _ in range(max_new):
            w = pick(scores, temperature, top_p, top_k, repetition, seen, rng)
            if w in stop:
                break
            out.append(w)
            seen.append(w)
            if on_word:
                on_word(w)
            if len(out) < max_new:
                scores = self.feed([w])
        return out


def pick(scores: np.ndarray, temperature: float, top_p: float, top_k: int, repetition: float, seen: Sequence[int],
         rng) -> int:
    """Choose the next word."""
    if repetition != 1.0 and len(seen):
        s = np.unique(np.asarray(seen[-512:]))
        v = scores[s]
        scores[s] = np.where(v > 0, v / repetition, v * repetition)
    if temperature <= 0:
        return int(scores.argmax())
    k = min(max(1, top_k), scores.size)
    top = np.argpartition(scores, -k)[-k:]
    top = top[np.argsort(-scores[top])]
    p = np.exp((scores[top] - scores[top[0]]).astype(np.float64) / temperature)
    p /= p.sum()
    keep = np.cumsum(p) - p < top_p
    p = p * keep
    return int(top[rng.choice(k, p=p / p.sum())])
