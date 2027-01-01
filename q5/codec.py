"""The Q5 codec: one byte describes V consecutive weights.

    V        1     2     3     4     5     6
    bits     8     4    2.67   2    1.6   1.33     per weight

Old idea (Q5 v1): three weights, 5 values each = 125 combinations, although a
byte has 256. New idea: use all 256 combinations, and let every byte also
influence the *next* group of weights:

    w[t] = scale * ( S0[ byte[t] ] + S1[ byte[t-1] ] )

S0 and S1 are small codebooks trained once on bell-shaped numbers (rotation
makes every model's weights bell-shaped). Each is a sum of two 16-entry tables
(low and high half of the byte), which is what makes the CPU reader fast.
The overlap costs nothing when reading: it is folded into the lookup tables.

The encoder looks for the best bytes with a beam search that takes into
account what the layer really receives as input (H = X^T X).
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from . import native

RATES = (1, 2, 3, 4, 5, 6)          # weights per byte
_DEV = {}


def bits(v: int) -> float:
    return 8.0 / v


@lru_cache(maxsize=None)
def nibble_tables(v: int) -> np.ndarray:
    """[2 lags, 2 halves (low, high), 16, V]"""
    with np.load(Path(__file__).resolve().parent / "tables.npz") as z:
        return z[f"V{v}"].astype(np.float32)


@lru_cache(maxsize=None)
def byte_tables(v: int) -> Tuple[np.ndarray, np.ndarray]:
    """S0, S1 [256, V]"""
    t = nibble_tables(v)
    b = np.arange(256)
    s = t[:, 0][:, b & 15] + t[:, 1][:, b >> 4]
    return np.ascontiguousarray(s[0]), np.ascontiguousarray(s[1])


def torch_tables(v: int, device, dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (v, str(device), dtype)
    if key not in _DEV:
        _DEV[key] = tuple(torch.from_numpy(s).to(device=device, dtype=dtype) for s in byte_tables(v))
    return _DEV[key]


def decode(codes: torch.Tensor, scale: Optional[torch.Tensor], v: int, dtype=torch.float32) -> torch.Tensor:
    """codes uint8 [N, T] -> weights [N, T*V] (still rotated)."""
    s0, s1 = torch_tables(v, codes.device, dtype)
    c = codes.long()
    w = s0[c]
    w[:, 1:] += s1[c[:, :-1]]
    w = w.reshape(codes.shape[0], -1)
    return w if scale is None else w * scale.to(dtype)[:, None]


def upper_factor(H: torch.Tensor, damp: float) -> Optional[torch.Tensor]:
    """U upper triangular with U U^T = H + damp * mean(diag H) * I. None when H says nothing: a layer that always
    receives the same input (only rounding noise is left), or numbers that are broken."""
    n = H.shape[0]
    if not bool(H.isfinite().all()):
        return None
    h = H.to(torch.float32 if n > 10000 or H.device.type == "mps" else torch.float64).flip(0, 1)    # (a copy)
    d = h.diagonal().mean().clamp_min(1e-12)
    now = 0.0
    for k in range(8):
        h.diagonal().add_(d * damp * 10 ** k - now)
        now = d * damp * 10 ** k
        L, info = torch.linalg.cholesky_ex(h)
        if int(info) == 0:
            return L.flip(0, 1).float()
    return None


# mean squared error of a unit-variance weight at each rate (measured with the encoder of csrc/encoder.c)
DISTORTION = {1: 2.0e-4, 2: 5.1e-3, 3: 3.13e-2, 4: 7.77e-2, 5: 0.134, 6: 0.194}


@dataclass
class Encoded:
    """Rows are stored sorted by rate, then by index: v[n] alone is enough to rebuild the order."""
    parts: List[Tuple[int, torch.Tensor]]   # (V, bytes uint8 [rows, T]), V increasing
    scale: torch.Tensor                     # float32 [N], in the original order
    v: torch.Tensor                         # uint8 [N]: rate of every row, in the original order

    @property
    def order(self) -> torch.Tensor:
        """Original index of every stored row."""
        return row_order(self.v)

    def decode(self, dtype=torch.float32) -> torch.Tensor:
        """Dense rotated weights [N, K'] in the original order (K' may differ by a few columns of padding)."""
        order, a = self.order, 0
        k = min(v * c.shape[1] for v, c in self.parts)
        out = torch.empty(self.v.numel(), k, dtype=dtype, device=self.scale.device)
        for v, c in self.parts:
            idx = order[a:a + c.shape[0]]
            out[idx] = decode(c, self.scale[idx], v, dtype)[:, :k]
            a += c.shape[0]
        return out


def row_order(v: torch.Tensor) -> torch.Tensor:
    return torch.argsort(v.long(), stable=True)


def _fp(a: Optional[np.ndarray]):
    return None if a is None else a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class Encoder:
    """Everything that is shared by the rows of one matrix: the metric U and the codebooks seen through it."""

    def __init__(self, U: Optional[torch.Tensor], k: int, v: int, beams: int, device="cpu"):
        self.v, self.beams, self.k = v, beams, k
        self.kp = -(-k // v) * v
        self.T = self.kp // v
        if U is not None and self.kp != k:                            # padded inputs are always 0
            P = torch.zeros(self.kp, self.kp, device=U.device)
            P[:k, :k] = U
            P.diagonal()[k:] = U.diagonal().mean() * 1e-3
            U = P
        self.U = U
        self.lib = native.load("encoder") if str(device) == "cpu" else None
        if self.lib is not None:
            self._prepare()

    def _prepare(self) -> None:
        v, T = self.v, self.T
        nt, (s0, s1) = nibble_tables(v), byte_tables(v)
        q = np.concatenate([nt[0, 0], nt[0, 1]])                      # [32, V]
        if self.U is None:
            self.u = self.ut = None
            self.qn = np.broadcast_to(q.T[None], (T, v, 32)).copy()
            self.q2 = np.broadcast_to((s0 ** 2).sum(1)[None], (T, 256)).copy()
        else:
            self.u = self.U.contiguous().numpy()
            self.ut = self.U.t().contiguous().numpy()
            idx = np.arange(T)[:, None] * v + np.arange(v)[None]
            blocks = self.u[idx[:, :, None], idx[:, None, :]]          # [T, V, V] upper triangular
            self.qn = np.ascontiguousarray(np.einsum("bi,tij->tjb", q, blocks)).astype(np.float32)
            self.q2 = np.ascontiguousarray((np.einsum("bi,tij->tbj", s0, blocks) ** 2).sum(-1)).astype(np.float32)
        self.s0, self.s1 = s0, s1
        self.lib.q5_encode.restype = ctypes.c_int

    def __call__(self, W: torch.Tensor) -> torch.Tensor:
        """W [n, k], rows normalised to unit variance -> bytes [n, T]"""
        if self.kp != W.shape[1]:
            W = torch.nn.functional.pad(W, (0, self.kp - W.shape[1]))
        if self.lib is None or W.device.type != "cpu":
            from .encode_torch import encode_torch
            return encode_torch(W, self.U, self.v, self.beams)
        n = W.shape[0]
        w = W.contiguous().numpy()
        out = np.empty((n, self.T), np.uint8)

        def work(a: int, b: int) -> None:
            r = self.lib.q5_encode(_fp(w[a:b]), _fp(self.u), _fp(self.ut), _fp(self.qn), _fp(self.q2), _fp(self.s0),
                                   _fp(self.s1), ctypes.c_int64(b - a), ctypes.c_int64(self.T), ctypes.c_int32(self.v),
                                   ctypes.c_int32(self.beams),
                                   out[a:b].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), None)
            if r != 0:
                raise MemoryError("encoder ran out of memory")

        per = -(-n // native.n_threads())
        native.parallel_rows(work, n, max(1, min(per, 64)))
        return torch.from_numpy(out)


@torch.no_grad()
def encode(W: torch.Tensor, H: Optional[torch.Tensor], v: Union[int, torch.Tensor], beams: int = 16, damp: float = 0.01,
           U: Optional[torch.Tensor] = None) -> Encoded:
    """Best bytes for W [N, K] (already rotated).
    v: weights per byte, for all rows or one value per row.
    U (or H = U U^T): what the layer receives, in the same basis."""
    n, k = W.shape
    if U is None and H is not None:
        U = upper_factor(H, damp)
    vs = torch.full((n,), v, dtype=torch.uint8, device=W.device) if isinstance(v, int) else v.to(W.device, torch.uint8)
    scale = torch.empty(n, device=W.device)
    parts = []
    for r in sorted(set(vs.tolist())):
        enc = Encoder(U, k, r, beams, W.device)
        found = []
        for i in (vs == r).nonzero()[:, 0].split(STEP):
            w = W[i].float()
            s = w.pow(2).mean(1).sqrt().clamp_min(1e-12)
            c = enc(w / s[:, None])
            scale[i] = refit_scale(w, c, r, enc.U, s)
            found.append(c)
        parts.append((r, torch.cat(found)))
    return Encoded(parts, scale, vs)


STEP = 16384                             # rows that are worked on at a time (a word table has very many)


def refit_scale(W: torch.Tensor, codes: torch.Tensor, v: int, U: Optional[torch.Tensor],
                fallback: torch.Tensor) -> torch.Tensor:
    """Best scale of every row for the chosen bytes (least squares, in the metric of H)."""
    out = torch.empty_like(fallback)
    for a in range(0, W.shape[0], 4096):
        q = decode(codes[a:a + 4096], None, v)
        w = W[a:a + 4096]
        if q.shape[1] != w.shape[1]:
            w = torch.nn.functional.pad(w, (0, q.shape[1] - w.shape[1]))
        if U is not None:
            q, w = q @ U, w @ U
        num, den = (q * w).sum(1), (q * q).sum(1)
        out[a:a + 4096] = torch.where(den > 0, num / den.clamp_min(1e-20), fallback[a:a + 4096])
    return out


@torch.no_grad()
def relative_error(W: torch.Tensor, enc: Encoded, U: Optional[torch.Tensor] = None) -> float:
    """||(W - W^) U|| / ||W U||: how much the output of the layer changes."""
    order, a, lost, total = enc.order, 0, 0.0, 0.0
    for v, c in enc.parts:
        for q in c.split(STEP):
            i = order[a:a + q.shape[0]]
            a += q.shape[0]
            w, d = W[i].float(), decode(q, enc.scale[i], v)
            k = min(w.shape[1], d.shape[1])
            d, w = w[:, :k] - d[:, :k], w[:, :k]
            if U is not None:
                d, w = d @ U[:k, :k], w @ U[:k, :k]
            lost, total = lost + d.pow(2).sum().item(), total + w.pow(2).sum().item()
    return (lost / max(total, 1e-30)) ** 0.5


# ---------------------------------------------------------------------------
# who gets how many bits
# ---------------------------------------------------------------------------
GROUP = 64                               # rows that share one rate (the reader works on 64 rows at a time)


def pick_rates(cost: torch.Tensor, k: Union[int, torch.Tensor], price: float, rates: Sequence[int]) -> torch.Tensor:
    """For every group: the rate with the smallest  damage + price * bytes."""
    r = torch.tensor(sorted(rates), device=cost.device)
    d = torch.tensor([DISTORTION[int(x)] for x in r], device=cost.device, dtype=torch.float64)
    size = GROUP * torch.as_tensor(k, device=cost.device, dtype=torch.float64).reshape(-1, 1) / r
    return r[(cost.double()[:, None] * d + price * size).argmin(1)]


def solve_price(cost: torch.Tensor, k: torch.Tensor, target: float, rates: Sequence[int]) -> float:
    """The price of a byte at which all groups together use `target` bytes."""
    lo, hi = 1e-30, 1e10
    kk = torch.as_tensor(k, dtype=torch.float64, device=cost.device)
    for _ in range(140):
        mid = (lo * hi) ** 0.5
        size = (GROUP * kk / pick_rates(cost, kk, mid, rates)).sum().item()
        lo, hi = (mid, hi) if size > target else (lo, mid)
    return hi
