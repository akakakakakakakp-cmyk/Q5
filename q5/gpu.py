"""The GPU reader (NVIDIA, through Triton): the same idea as the CPU reader.

Text generation (one or a few input rows): a small table of partial products
is computed for the current input; every packed byte then costs two table
reads and two additions. The packed weights are read from GPU memory once,
in order; nothing is ever expanded to full precision.

Long prompts / big batches: rows are decoded in slices and multiplied with
the ordinary (tensor core) matrix multiplication; see QWeight._matmul_decode.

`TRITON_INTERPRET=1` runs the same kernel on the CPU (slow): the self-test.
"""
from __future__ import annotations

import os

import torch

from . import codec, rotation

try:
    import triton
    import triton.language as tl
    _HAVE = True
except Exception:
    triton = tl = None
    _HAVE = False

MAX_ROWS = 8


def interpret() -> bool:
    return _HAVE and os.environ.get("TRITON_INTERPRET") == "1"


def available() -> bool:
    return _HAVE and not os.environ.get("Q5_NO_TRITON") and (interpret() or torch.cuda.is_available())


if _HAVE:

    @triton.jit
    def _lookup_kernel(codes_ptr, tab_ptr, scale_ptr, off_ptr, y_ptr, T, ROWS, N, BT: tl.constexpr, BR: tl.constexpr):
        # one program: input row m, BR blocks of 64 packed rows of one segment
        m = tl.program_id(0)
        blk = tl.program_id(1) * BR
        r = tl.arange(0, 64)
        j = tl.arange(0, BT)
        for bi in range(0, BR):
            b = blk + bi
            if b * 64 < ROWS:
                acc = tl.zeros((64,), dtype=tl.float32)
                for t0 in range(0, T, BT):
                    t = t0 + j
                    mask = t < T
                    c = tl.load(codes_ptr + (b * T + t)[:, None] * 64 + r[None, :], mask=mask[:, None],
                                other=0).to(tl.int32)
                    row = (m * T + t)[:, None] * 32
                    lo = tl.load(tab_ptr + row + (c & 15), mask=mask[:, None], other=0.0)
                    hi = tl.load(tab_ptr + row + 16 + (c >> 4), mask=mask[:, None], other=0.0)
                    acc += tl.sum(lo.to(tl.float32) + hi.to(tl.float32), axis=0)
                n = b * 64 + r // 2 + (r % 2) * 32                    # packed row a byte belongs to
                ok = n < ROWS
                out = acc * tl.load(scale_ptr + n, mask=ok, other=0.0) + tl.load(off_ptr + n, mask=ok, other=0.0)
                tl.store(y_ptr + m * N + n, out.to(y_ptr.dtype.element_ty), mask=ok)


def partial_products(xr: torch.Tensor, v: int, t: int) -> torch.Tensor:
    """xr [M, kr] rotated input -> [M, T, 32]: what each half byte contributes at every position."""
    xr = torch.nn.functional.pad(xr, (0, (t + 1) * v - xr.shape[1]))
    win = xr.unfold(1, 2 * v, v)                                       # [M, T, 2V]: this group and the next
    nt = torch.from_numpy(codec.nibble_tables(v)).to(xr.device)        # [2 lags, 2 halves, 16, V]
    tab = torch.cat((nt[0], nt[1]), -1).reshape(32, 2 * v)             # [low 16 | high 16, 2V]
    return win @ tab.t()


def matmul(layer, x: torch.Tensor) -> torch.Tensor:
    m = x.shape[0]
    if m > MAX_ROWS and not interpret():
        return layer._matmul_decode(x)
    xr = rotation.rotate(x.float(), layer.signs)
    y = torch.empty(m, layer.n, dtype=x.dtype, device=x.device)
    off = layer.shift if layer.shift is not None else torch.zeros(layer.n, device=x.device)
    for v, first, rows, codes in layer.pieces():
        tab = partial_products(xr, v, codes.shape[1])
        tab = (tab if x.dtype == torch.float32 else tab.to(torch.float16)).contiguous()
        br = 1 if codes.shape[0] <= 1024 else 4
        _lookup_kernel[(m, triton.cdiv(codes.shape[0], br))](codes, tab, layer.scale[first:], off[first:], y[:, first:],
                                                             codes.shape[1], rows, layer.n, BT=16, BR=br)
    if layer.order is None:
        return y
    return torch.empty_like(y).index_copy_(1, layer.order.long(), y)
