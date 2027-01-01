"""The encoder of csrc/encoder.c written with PyTorch operations: used on a GPU
(thousands of rows at once) and wherever no C compiler is available.
Same algorithm, same result; see encoder.c for the explanation."""
from __future__ import annotations

from typing import Optional

import torch

from . import codec

BLK = 16


@torch.no_grad()
def encode_torch(W: torch.Tensor, U: Optional[torch.Tensor], v: int, beams: int,
                 rows: Optional[int] = None) -> torch.Tensor:
    """W [N, T*V] normalised rows, U upper triangular (H = U U^T) or None -> uint8 [N, T]"""
    n, k = W.shape
    if rows is None:
        rows = 4096 if W.device.type != "cpu" else 512
    if U is None:
        U = torch.eye(k, device=W.device)
    return torch.cat([_encode(W[a:a + rows], U, v, min(beams, 256)) for a in range(0, n, rows)])


def _encode(W: torch.Tensor, U: torch.Tensor, V: int, M: int) -> torch.Tensor:
    n, K = W.shape
    T, dev = K // V, W.device
    s0, s1 = codec.torch_tables(V, dev, torch.float32)
    inf = float("inf")
    J = torch.full((n, M), inf, device=dev)
    J[:, 0] = 0
    C = torch.zeros(n, M, V, device=dev)
    E = torch.zeros(n, M, 2 * BLK * V, device=dev)
    R = torch.zeros(n, K, device=dev)
    anc = torch.zeros(n, M, dtype=torch.long, device=dev)
    sym = torch.empty(T, n, M, dtype=torch.uint8, device=dev)
    par = torch.empty(T, n, M, dtype=torch.uint8, device=dev)
    ws = 0
    for t in range(T):
        j0, j1, wj = t * V, (t + 1) * V, ws * V
        hl = j0 - wj
        d = W[:, None, j0:j1] - C
        Ut = U[j0:j1, j0:j1]
        g = R[:, None, j0:j1] + d @ Ut
        if hl:
            g = g + E[:, :, :hl] @ U[wj:j0, j0:j1]
        Q = s0 @ Ut                                                   # [256, V]
        cost = (J + g.pow(2).sum(-1))[:, :, None] + Q.pow(2).sum(1) - 2 * (g @ Q.t())
        best, bi = cost.min(1)                                        # best parent of every byte
        J, a = best.topk(M, dim=1, largest=False)
        p = bi.gather(1, a)
        sym[t], par[t] = a.to(torch.uint8), p.to(torch.uint8)
        anc = anc.gather(1, p)
        pv = p[:, :, None].expand(-1, -1, V)
        if hl:
            E[:, :, :hl] = E[:, :, :hl].gather(1, p[:, :, None].expand(-1, -1, hl))
        E[:, :, hl:hl + V] = d.gather(1, pv) - s0[a]
        C = s1[a]
        if (t + 1) % BLK == 0 and t + 1 < T:
            k = J.argmin(1, keepdim=True)
            low = J.gather(1, k)
            if ws + BLK <= t:                                         # the older block is decided: commit it
                root = anc.gather(1, k)
                e = E.gather(1, k[:, :, None].expand(-1, -1, BLK * V))[:, 0]
                R[:, j1:] += e @ U[wj:wj + BLK * V, j1:]
                J = torch.where(anc == root, J, inf)
                E[:, :, :BLK * V] = E[:, :, BLK * V:].clone()
                ws += BLK
            J = J - low
            anc = torch.arange(M, device=dev).expand(n, -1).clone()
    k = J.argmin(1, keepdim=True)
    out = torch.empty(n, T, dtype=torch.uint8, device=dev)
    for t in range(T - 1, -1, -1):
        out[:, t] = sym[t].gather(1, k)[:, 0]
        k = par[t].gather(1, k).long()
    return out
