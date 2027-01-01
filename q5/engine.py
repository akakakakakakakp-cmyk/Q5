"""How one layer is compressed, whatever model it comes from.

1. Statistics. The original model and the already-compressed model read the
   same data. For every layer we collect what it receives in both:
       H = cov(x_q, x_q)      D = cov(x_f - x_q, x_q)      and the means
2. Healing. Layers before this one were compressed, so x_q is a little wrong.
   Before compressing W we replace it by the weight that gives the *original*
   output from the wrong input (ridge regression, closed form, no training):
       W~ = W + W D (H + lambda I)^-1
   Its strength is judged on examples it was not computed from (see repair).
3. Rotation, then beam-search encoding in the metric H (see codec.py).
4. The bias absorbs the average error that is left.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import torch

from . import codec, rotation


@dataclass
class Settings:
    bits: float = 8 / 3          # average bits per weight over the whole model
    v: Optional[int] = None      # the same rate everywhere (weights per byte) instead of the smart distribution
    beams: int = 16              # search effort
    damp: float = 0.01           # grows by itself when there are few examples (see compress_matrix)
    floor: float = 0.05          # importance every row gets for free: the examples never show everything
    heal: bool = True
    heal_damp: float = 0.03
    bias: bool = True            # correct the constant part of the error
    new_bias: bool = False       # ... also in layers that had no bias of their own
    seed: int = 0
    lesson: int = 0              # steps of imitation learning at the end (see tune.py)
    lesson_rate: float = 1e-3
    probe: int = 24              # examples used to measure which neurons matter


class Stats:
    """Statistics of the inputs of one layer, for both streams. Kept in two halves (different example
    batches), so that every repair learned on one half can be checked on the other."""

    def __init__(self, k: int, device, paired: bool = True, halves: int = 2):
        z = lambda *s: [torch.zeros(*s, device=device, dtype=torch.float32) for _ in range(halves)]
        self.k, self.paired, self.turn, self.device = k, paired, 0, device
        self.count = [0] * halves
        self.qq, self.mq = z(k, k), z(k)
        self.dq, self.md = (z(k, k), z(k)) if paired else (None, None)

    @property
    def n(self) -> int:
        return sum(self.count)

    @torch.no_grad()
    def add(self, xq: torch.Tensor, xf: Optional[torch.Tensor] = None) -> None:
        """xq: input in the compressed model, xf: input in the original one (same data)."""
        i, self.turn = self.turn, (self.turn + 1) % len(self.count)
        q = xq.reshape(-1, self.k).to(self.device).float()
        fast = _fast_dtype(q)                # the rounding errors of many batches average out
        r = q.to(fast)
        self.count[i] += q.shape[0]
        self.qq[i] += (r.t() @ r).float()
        self.mq[i] += q.sum(0)
        if self.paired and xf is not None:
            d = xf.reshape(-1, self.k).to(self.device).float() - q
            self.md[i] += d.sum(0)
            self.dq[i] += (d.to(fast).t() @ r).float()

    def finish(self, center: bool, half: Optional[int] = None):
        """H = cov(x_q), D = cov(x_f - x_q, x_q), mean of x_q, mean of x_f - x_q  (of one half or of everything)"""
        pick = (lambda x: x[0] + x[1]) if half is None and len(self.count) == 2 else (lambda x: x[half or 0])
        n = max(1, pick(self.count))
        H, mq = pick(self.qq) / n, pick(self.mq) / n
        if len(self.count) == 2:                                       # (one half only: memory is scarce)
            H = (H + H.t()) / 2
        D = md = None
        if self.paired:
            D, md = pick(self.dq) / n, pick(self.md) / n
        if center:
            H = H - torch.outer(mq, mq)
            if D is not None:
                D = D - torch.outer(md, mq)
        return H, D, mq, md


def _fast_dtype(x: torch.Tensor) -> torch.dtype:
    if x.device.type == "cpu":
        return torch.bfloat16 if cpu_flag("amx_bf16") else torch.float32
    return torch.float32


@lru_cache(maxsize=None)
def cpu_flag(name: str) -> bool:
    """Does this processor have a certain instruction set? (Linux; False where it cannot be asked)"""
    try:
        return name in Path("/proc/cpuinfo").read_text().split()
    except OSError:
        return False


def careful(s: Settings) -> Settings:
    """For examples that only look a little like the real thing: believe them less."""
    return replace(s, damp=0.4, floor=0.5)


@dataclass
class Packed:
    code: codec.Encoded
    signs: torch.Tensor          # int8 [K]
    bias: Optional[torch.Tensor]
    error: float                 # relative change of the layer's output on the calibration data
    gain: float = 1.0            # share of a random error that is left after the encoder's error feedback

    @property
    def n(self) -> int:
        return self.code.v.numel()

    @property
    def bits(self) -> float:
        """Average bits per weight."""
        return sum(c.numel() for _, c in self.code.parts) * 8 / (self.n * self.signs.numel())

    def weight(self, dtype=torch.float32) -> torch.Tensor:
        """The dense weight this layer now stands for, in the original basis."""
        k = self.signs.shape[0]
        kr = rotation.factor(k)[0]
        out = torch.empty(self.n, k, dtype=dtype, device=self.signs.device)
        order, a = self.code.order, 0
        for v, c in self.code.parts:
            for i in range(0, c.shape[0], 8192):
                q = c[i:i + 8192]
                idx = order[a:a + q.shape[0]]
                w = codec.decode(q, self.code.scale[idx], v)[:, :kr]
                out[idx] = rotation.unrotate(w, self.signs).to(dtype)
                a += q.shape[0]
        return out


def free_memory(device="cpu") -> float:
    """Free memory in bytes (a careful guess when it cannot be found out)."""
    if torch.device(device).type == "cuda":
        held = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        return float(torch.cuda.mem_get_info(device)[0] + held)
    try:
        with open("/proc/meminfo") as f:
            return 1024.0 * next(int(line.split()[1]) for line in f if line.startswith("MemAvailable"))
    except (OSError, StopIteration, ValueError):
        pass
    if sys.platform == "win32":
        import ctypes
        state = (ctypes.c_uint64 * 8)()                                # MEMORYSTATUSEX: length, load, total, available ...
        ctypes.cast(state, ctypes.POINTER(ctypes.c_uint32))[0] = 64
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            return float(state[2])
    return 4e9


def stats_for(k: int, device, paired: bool, many: int = 1) -> Optional[Stats]:
    """As good as the memory allows. The pictures of a layer with k inputs have k x k numbers, which is a lot for the
    widest layers of large models: both streams in two halves; else one picture of the inputs without repairs; else
    the same outside of the graphics card; else nothing (the layer is compressed without looking at data).
    many: so many of them are needed at the same time."""
    one = 4.0 * k * k
    here = free_memory(device)
    if (4 * many + 9) * one < here:
        return Stats(k, device, paired)
    if (many + 5) * one < here:
        return Stats(k, device, False, halves=1)
    if torch.device(device).type == "cuda" and (many + 5) * one < 0.7 * free_memory():
        return Stats(k, "cpu", False, halves=1)
    return None


@torch.no_grad()
def compress_matrix(W: torch.Tensor, bias: Optional[torch.Tensor], stats: Optional[Stats], s: Settings,
                    H: Optional[torch.Tensor] = None, allow_bias: bool = True,
                    rates: Optional[Callable[[float], torch.Tensor]] = None) -> Packed:
    """W [N, K] -> Packed.
    stats (or a plain H): what the layer receives; None treats all inputs alike.
    rates: gain -> weights per byte for every row (see budget.py)."""
    W0, k = W, W.shape[1]
    use_bias = s.bias and allow_bias and (s.new_bias or bias is not None) and stats is not None
    D = mq = md = None
    few = 0.0                                                          # inputs per example row: how little the data says
    if stats is not None:
        H, D, mq, md = stats.finish(center=use_bias)
        mq, md = mq.to(W.device), None if md is None else md.to(W.device)
        few = min(0.5, k / max(1, stats.n))
        if not all(bool(x.isfinite().all()) for x in (mq, md, D) if x is not None):       # a network that overflows
            H = D = stats = None
            use_bias, few = False, 0.0
    if s.heal and D is not None:
        W0 = W = W.float()
        W = W + repair(W, H, D, stats, use_bias, s.heal_damp)
    signs = rotation.random_signs(k, s.seed).to(W.device)
    Wr = rotation.rotate_rows(W, signs)
    U, gain = None, 1.0
    if H is not None:
        power = sum(q.diagonal().sum() for q in stats.qq) / stats.n if stats is not None else H.diagonal().sum()
        H = rotation.rotate_stat(H, signs.to(H.device))
        U = codec.upper_factor(H, s.damp + min(0.3, few))
    if U is not None:
        U = U.to(W.device)
        gain = float(U.diagonal().pow(2).sum() / power.clamp_min(1e-30))
        gain /= (1 - few) ** 2                                         # on data the encoder has not seen it works less well
    v = s.v if s.v or rates is None else rates(gain)
    enc = codec.encode(Wr, None, max(1, round(8 / s.bits)) if v is None else v, beams=s.beams, U=U)
    out = Packed(enc, signs, bias, codec.relative_error(Wr, enc, U), gain)
    if use_bias:
        W0 = W0.float()
        shift = (W0 - out.weight()) @ mq + (W0 @ md if md is not None else 0)
        out.bias = shift if bias is None else bias.float() + shift
    return out


def repair(W: torch.Tensor, H: torch.Tensor, D: torch.Tensor, stats: Stats, center: bool, damp: float) -> torch.Tensor:
    """What to add to W so that the damaged input gives the original output: W D (H + lambda I)^-1, times alpha.
    lambda and alpha are chosen by cross-validation: learned on one half of the examples, judged on the
    other half. A repair that does not work on unseen data is not made."""
    G = W @ D
    if min(stats.count) == 0:
        return 0.5 * _ridge(G, H, max(damp, 0.3))
    half = [stats.finish(center, i)[:2] for i in (0, 1)]
    half = [(h, W @ d) for h, d in half]
    best, choice = 0.0, None
    for lam in (damp, 4 * damp, 16 * damp, 64 * damp):
        a = b = 0.0
        for (h1, g1), (h2, g2) in ((half[0], half[1]), (half[1], half[0])):
            step = _ridge(g1, h1, lam)
            a += float((step * g2).sum())
            b += float(((step @ h2) * step).sum())
        if a > 0 and b > 0 and a * a / b > best:                       # error removed on the unseen half
            best, choice = a * a / b, (lam, min(1.0, a / b))
        elif choice is not None:
            break                                                      # already past the best strength
    if choice is None:
        return torch.zeros_like(W)
    return choice[1] * _ridge(G, H, choice[0])


def _ridge(G: torch.Tensor, H: torch.Tensor, damp: float) -> torch.Tensor:
    """G (H + damp * mean(diag H) * I)^-1"""
    m = H.diagonal().mean().clamp_min(1e-12)
    for k in range(6):
        h = H.clone()
        h.diagonal().add_(m * damp * 10 ** k)
        L, bad = torch.linalg.cholesky_ex(h)
        if int(bad) == 0:
            return torch.cholesky_solve(G.t(), L).t()
    return torch.zeros_like(G)
