"""Full rotation of the input space (random signs, then an orthogonal mixing).

    x' = x R      W' = W R      x' W'^T = x R R^T W^T = x W^T   (exactly the same result)

After it, every weight and every input value is an average over *all* the
original ones: no outliers are left. That helps twice: weights become
bell-shaped (what the codebooks are made for), and inputs fit in 8-bit lookup
tables (what the fast CPU reader needs).

R = diag(signs) * (Q_p (x) H_A (x) H_B): K = p * A * B, H = Hadamard, Q_p = DCT.
Applying it costs K * (p + A + B) operations instead of K * K.
If K has a large odd factor it is padded with a few zeros first.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Tuple

import torch

MAX_ODD = 63


def factor(k: int) -> Tuple[int, int, int, int]:
    """(padded K, p, A, B) with padded K = p * A * B, p odd-ish <= 63, A and B powers of two."""
    kp = max(k, 1)
    while True:
        odd, two = kp, 1
        while odd % 2 == 0:
            odd //= 2
            two *= 2
        if odd <= MAX_ODD:
            break
        kp += 1
    q = int(math.log2(two))
    a = 2 ** (q // 2)
    return kp, odd, a, two // a


@lru_cache(maxsize=64)
def _hadamard64(n: int) -> torch.Tensor:
    m = torch.ones(1, 1, dtype=torch.float64)
    while m.shape[0] < n:
        m = torch.cat((torch.cat((m, m), 1), torch.cat((m, -m), 1)), 0)
    return m / math.sqrt(n)


@lru_cache(maxsize=64)
def _dct64(n: int) -> torch.Tensor:
    i = torch.arange(n, dtype=torch.float64)
    m = torch.cos(math.pi / n * (i[None, :] + 0.5) * i[:, None]) * math.sqrt(2.0 / n)
    m[0] /= math.sqrt(2.0)
    return m


_DEV_CACHE = {}


def _mats(p: int, a: int, b: int, device, dtype):
    key = (p, a, b, str(device), dtype)
    if key not in _DEV_CACHE:
        _DEV_CACHE[key] = tuple(m.to(device=device, dtype=dtype) for m in (_dct64(p), _hadamard64(a), _hadamard64(b)))
    return _DEV_CACHE[key]


def random_signs(k: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 2, (k,), generator=g) * 2 - 1).to(torch.int8)


def rotate(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """x [..., K] -> x R  [..., K_padded]."""
    k = x.shape[-1]
    kp, p, a, b = factor(k)
    q, ha, hb = _mats(p, a, b, x.device, x.dtype)
    y = x * signs.to(x.dtype)
    if kp != k:
        y = torch.nn.functional.pad(y, (0, kp - k))
    y = y.reshape(-1, p, a, b) @ hb
    y = ha @ y                                              # Hadamard matrices are symmetric
    if p > 1:
        y = (q.t() @ y.reshape(-1, p, a * b))
    return y.reshape(*x.shape[:-1], kp)


def rotate_rows(W: torch.Tensor, signs: torch.Tensor, step: int = 8192) -> torch.Tensor:
    """rotate() for a matrix with very many rows (a word table), in any type of numbers: no large copies on the way."""
    if W.shape[0] <= step:
        return rotate(W.float(), signs)
    out = torch.empty(W.shape[0], factor(W.shape[1])[0], device=W.device)
    for a in range(0, W.shape[0], step):
        out[a:a + step] = rotate(W[a:a + step].float(), signs)
    return out


def unrotate(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """x [..., K_padded] -> x R^T  [..., K]   (inverse of rotate)."""
    k = signs.shape[0]
    kp, p, a, b = factor(k)
    q, ha, hb = _mats(p, a, b, x.device, x.dtype)
    y = x
    if p > 1:
        y = q @ y.reshape(-1, p, a * b)
    y = ha @ (y.reshape(-1, p, a, b) @ hb)
    return y.reshape(*x.shape[:-1], kp)[..., :k] * signs.to(x.dtype)


def rotate_stat(H: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """R^T H R for a symmetric K x K matrix."""
    return rotate(rotate(H, signs).t().contiguous(), signs).t().contiguous()
