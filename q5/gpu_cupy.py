"""The GPU reader for cards Triton does not support (older NVIDIA, e.g. Maxwell sm_50) and for Windows.

Same work as the Triton kernel in gpu.py: one thread per packed row lane, it walks the positions T,
reads one byte, adds two entries of the partial-product table, then applies scale and shift.
The CUDA code is compiled at run time by NVRTC (through CuPy): no Visual Studio, no nvcc.
"""
from __future__ import annotations

import os

import torch

from . import rotation

try:
    import cupy as cp
    _HAVE = True
except Exception:
    cp = None
    _HAVE = False

MAX_ROWS = 8

_SRC = r"""
extern "C" __global__
void q5_lookup(const unsigned char* __restrict__ codes, const float* __restrict__ tab,
               const float* __restrict__ scale, const float* __restrict__ off,
               float* __restrict__ y, int T, int ROWS)
{
    const int r = threadIdx.x;          // lane 0..63 inside a block of 64 packed rows
    const int b = blockIdx.x;           // block of 64 packed rows
    const int m = blockIdx.y;           // input row
    if (b * 64 >= ROWS) return;
    const unsigned char* c = codes + (size_t)b * T * 64 + r;
    const float* tb = tab + (size_t)m * T * 32;
    float acc = 0.f;
    for (int t = 0; t < T; ++t) {
        const int v = c[(size_t)t * 64];
        acc += tb[t * 32 + (v & 15)] + tb[t * 32 + 16 + (v >> 4)];
    }
    const int n = b * 64 + r / 2 + (r % 2) * 32;   // packed row this lane belongs to
    if (n < ROWS) y[(size_t)m * ROWS + n] = acc * scale[n] + off[n];
}

// v2: the partial-product table is copied once per tile into shared memory (fast, on-chip) and shared
// by WPB blocks of 64 packed rows; every byte then costs two on-chip reads instead of two memory trips.
#define TILE 256
extern "C" __global__
void q5_lookup_v2(const unsigned char* __restrict__ codes, const float* __restrict__ tab,
                  const float* __restrict__ scale, const float* __restrict__ off,
                  float* __restrict__ y, int T, int ROWS, int NB)
{
    __shared__ float st[TILE * 32];
    const int lane = threadIdx.x & 63;
    const int b = blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6);
    const int m = blockIdx.y;
    const bool active = b < NB;
    const float* tb = tab + (size_t)m * T * 32;
    const unsigned char* c = codes + (size_t)(active ? b : 0) * T * 64 + lane;
    float acc = 0.f;
    for (int t0 = 0; t0 < T; t0 += TILE) {
        const int tn = min(TILE, T - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < tn * 32; i += blockDim.x) st[i] = tb[(size_t)t0 * 32 + i];
        __syncthreads();
        if (active) {
            const unsigned char* cc = c + (size_t)t0 * 64;
            #pragma unroll 4
            for (int t = 0; t < tn; ++t) {
                const int v = cc[(size_t)t * 64];
                acc += st[t * 32 + (v & 15)] + st[t * 32 + 16 + (v >> 4)];
            }
        }
    }
    if (!active) return;
    const int n = b * 64 + lane / 2 + (lane % 2) * 32;
    if (n < ROWS) y[(size_t)m * ROWS + n] = acc * scale[n] + off[n];
}
"""

WPB = 4                      # blocks of 64 packed rows per CUDA block in v2 (256 threads)
VERSION = int(os.environ.get("Q5_CUPY_VERSION", "2"))
_module = None


def _get_kernel(version=None):
    global _module
    if _module is None:
        _module = cp.RawModule(code=_SRC)
    return _module.get_function("q5_lookup_v2" if (version or VERSION) == 2 else "q5_lookup")


def available() -> bool:
    if not _HAVE or os.environ.get("Q5_NO_CUPY") or not torch.cuda.is_available():
        return False
    try:
        _get_kernel(1), _get_kernel(2)
        return True
    except Exception:
        return False


def matmul(layer, x: torch.Tensor, version=None) -> torch.Tensor:
    from .gpu import partial_products          # pure torch, does not need Triton
    m = x.shape[0]
    if m > MAX_ROWS:
        return layer._matmul_decode(x)
    version = version or VERSION
    xr = rotation.rotate(x.float(), layer.signs)
    y = torch.empty(m, layer.n, dtype=x.dtype, device=x.device)
    off = layer.shift if layer.shift is not None else torch.zeros(layer.n, device=x.device)
    k = _get_kernel(version)
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        for v, first, rows, codes in layer.pieces():
            t = codes.shape[1]
            tab = partial_products(xr, v, t).float().contiguous()
            codes_c = codes.contiguous()
            sc = layer.scale[first:first + rows].float().contiguous()
            of = off[first:first + rows].float().contiguous()
            out = torch.empty(m, rows, dtype=torch.float32, device=x.device)
            nb = codes_c.shape[0]
            args = [cp.asarray(codes_c), cp.asarray(tab), cp.asarray(sc), cp.asarray(of), cp.asarray(out),
                    cp.int32(t), cp.int32(rows)]
            if version == 2:
                k(((nb + WPB - 1) // WPB, m), (64 * WPB,), tuple(args + [cp.int32(nb)]))
            else:
                k((nb, m), (64,), tuple(args))
            y[:, first:first + rows] = out.to(y.dtype)
    if layer.order is None:
        return y
    return torch.empty_like(y).index_copy_(1, layer.order.long(), y)
