"""Drop-in replacements that keep their weights packed:

    QLinear      for nn.Linear and GPT-2 style Conv1D
    QConv        for nn.Conv1d / Conv2d / Conv3d (with groups)
    QEmbedding   for nn.Embedding (word table); can share its data with the output layer

They pick the fastest way to compute that is available:
CPU -> C reader (lookup tables), GPU -> Triton reader or on-the-fly decoding.
"""
from __future__ import annotations

import ctypes
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import codec, native, rotation

_CUPY = None


def _cupy_ok() -> bool:
    """CuPy reader (old cards / Windows, where Triton cannot run); checked once."""
    global _CUPY
    if _CUPY is None:
        from . import gpu_cupy
        _CUPY = gpu_cupy.available()
    return _CUPY
from .engine import Packed

ROWS = 64
_ORDER = torch.arange(ROWS) // 2 + (torch.arange(ROWS) % 2) * 32     # row stored at byte p of a block
_POS = torch.argsort(_ORDER)                                          # byte position of row r
MAXSEG = 6


class _CSeg(ctypes.Structure):
    _fields_ = [("rows", ctypes.c_int64), ("first", ctypes.c_int64), ("t", ctypes.c_int64), ("v", ctypes.c_int64),
                ("codes", ctypes.c_void_p), ("tab", ctypes.c_void_p)]


class _CLayer(ctypes.Structure):
    _fields_ = [("n", ctypes.c_int64), ("k", ctypes.c_int64), ("kr", ctypes.c_int64), ("p", ctypes.c_int32),
                ("h", ctypes.c_int32), ("nseg", ctypes.c_int32), ("pad", ctypes.c_int32), ("order", ctypes.c_void_p),
                ("scale", ctypes.c_void_p), ("bias", ctypes.c_void_p), ("signs", ctypes.c_void_p),
                ("dct", ctypes.c_void_p), ("seg", _CSeg * MAXSEG)]


def reader():
    """The compiled CPU reader, or None."""
    lib = native.load("reader")
    if lib is not None and not getattr(lib, "_q5_ready", False):
        lib.q5_matmul.restype = ctypes.c_int
        lib.q5_matmul.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
        lib.q5_decode.restype = None
        lib.q5_decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
        lib.q5_threads(ctypes.c_int(native.n_threads()))
        lib._q5_ready = True
    return lib


def pack_blocks(codes: torch.Tensor) -> torch.Tensor:
    """[rows, T] -> [ceil(rows / 64), T, 64] in the order the reader walks through memory."""
    n, t = codes.shape
    nb = -(-n // ROWS)
    c = codes.new_zeros(nb * ROWS, t)
    c[:n] = codes
    return c.reshape(nb, ROWS, t)[:, _ORDER.to(codes.device)].transpose(1, 2).contiguous()


def unpack_blocks(blocks: torch.Tensor, n: int) -> torch.Tensor:
    c = blocks.transpose(1, 2)[:, _POS.to(blocks.device)]
    return c.reshape(-1, blocks.shape[1])[:n]


class QWeight(nn.Module):
    """Packed matrix [n, k]. Rows are stored sorted by precision, in segments of equal precision.

    segs: [(weights per byte, rows), ...]; None = everything at 3."""

    def __init__(self, n: int, k: int, segs: Optional[Sequence[Tuple[int, int]]] = None, bias: bool = False, device=None):
        super().__init__()
        self.n, self.k = n, k
        self.kr, self.p, a, b = rotation.factor(k)
        self.h = a * b
        self.segs: List[Tuple[int, int]] = [tuple(s) for s in (segs or [(3, n)])]
        if sum(r for _, r in self.segs) != n or len(self.segs) > MAXSEG:
            raise ValueError("bad segments")
        size = sum(-(-r // ROWS) * self.width(v) * ROWS for v, r in self.segs)
        self.register_buffer("codes", torch.zeros(size, dtype=torch.uint8, device=device))
        self.register_buffer("scale", torch.ones(n, dtype=torch.float32, device=device))
        self.register_buffer("signs", torch.ones(k, dtype=torch.int8, device=device))
        self.register_buffer("shift", torch.zeros(n, dtype=torch.float32, device=device) if bias else None)   # the bias
        self.register_buffer("order", torch.arange(n, dtype=torch.int32, device=device) if len(self.segs) > 1 else None)
        self._c = None
        self.origin: dict = {}

    def width(self, v: int) -> int:
        """Bytes per row."""
        return -(-self.kr // v)

    def pieces(self):
        """(V, first packed row, rows, bytes [blocks, T, 64]) of every segment."""
        a = first = 0
        for v, r in self.segs:
            t, nb = self.width(v), -(-r // ROWS)
            yield v, first, r, self.codes[a:a + nb * t * ROWS].view(nb, t, ROWS)
            a += nb * t * ROWS
            first += r

    def fill(self, pk: Packed) -> "QWeight":
        e = pk.code
        self.segs = [(v, c.shape[0]) for v, c in e.parts]
        self.codes = torch.cat([pack_blocks(c).reshape(-1) for _, c in e.parts])
        o = e.order
        self.order = o.to(torch.int32) if len(self.segs) > 1 else None
        self.scale = e.scale.float()[o].clone()
        self.signs = pk.signs.clone()
        self.shift = None if pk.bias is None else pk.bias.float()[o].clone()
        self._c = None
        return self

    def rates(self) -> torch.Tensor:
        """Weights per byte of every row, in the original order."""
        v = torch.cat([torch.full((r,), v, dtype=torch.uint8) for v, r in self.segs]).to(self.codes.device)
        if self.order is None:
            return v
        out = torch.empty_like(v)
        out[self.order.long()] = v
        return out

    # the C reader holds raw pointers: forget them whenever tensors are replaced
    def _apply(self, fn, *a, **kw):
        self._c = None
        keep = {n: getattr(self, n) for n in ("scale", "shift") + (("signs",) if self.signs.is_floating_point() else ())}
        super()._apply(fn, *a, **kw)
        for n, t in keep.items():                     # .half() / .bfloat16() must not degrade these
            new = getattr(self, n)
            if new is not None and new.dtype != torch.float32:
                setattr(self, n, t.to(new.device))
        return self

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_c"] = None
        return d

    def _handle(self):
        """Description of this layer for the C reader."""
        if self._c is None:
            sg = self.signs.float().numpy().copy()
            dct = rotation._dct64(self.p).float().numpy().copy() if self.p > 1 else None
            ptr = lambda a: None if a is None else (a.data_ptr() if torch.is_tensor(a) else a.ctypes.data)
            tabs = []
            segs = (_CSeg * MAXSEG)()
            for i, (v, first, r, c) in enumerate(self.pieces()):
                nt = codec.nibble_tables(v)                           # [2 lags, 2 halves, 16, V]
                tabs.append(np.ascontiguousarray(np.concatenate([nt[0], nt[1]], -1).transpose(0, 2, 1)))   # [2][2V][16]
                segs[i] = _CSeg(r, first, self.width(v), v, c.data_ptr(), tabs[-1].ctypes.data)
            c = _CLayer(self.n, self.k, self.kr, self.p, self.h, len(self.segs), 0, ptr(self.order), ptr(self.scale),
                        ptr(self.shift), ptr(sg), ptr(dct), segs)
            self._c = (c, ctypes.addressof(c), tabs, sg, dct)          # keep the arrays alive
        return self._c[1]

    def matmul(self, x: torch.Tensor) -> torch.Tensor:
        """x [M, k] -> [M, n], bias included."""
        if x.device.type == "cpu":
            lib = reader()
            if lib is not None:
                xf = x.contiguous() if x.dtype == torch.float32 else x.float().contiguous()
                y = torch.empty(xf.shape[0], self.n)
                if lib.q5_matmul(self._handle(), xf.data_ptr(), xf.shape[0], y.data_ptr()) != 0:
                    raise MemoryError("Q5 reader ran out of memory")
                return y if x.dtype == torch.float32 else y.to(x.dtype)
        elif x.is_cuda:
            from . import gpu, gpu_cupy
            if gpu.available():
                return gpu.matmul(self, x)
            if _cupy_ok():
                return gpu_cupy.matmul(self, x)
        return self._matmul_decode(x)

    def _unsort(self, y: torch.Tensor) -> torch.Tensor:
        """[M, n] in packed order -> original order (bias added)."""
        if self.shift is not None:
            y = y + self.shift.to(y.dtype)
        if self.order is None:
            return y
        return torch.empty_like(y).index_copy_(1, self.order.long(), y)

    def _matmul_decode(self, x: torch.Tensor, rows: int = 4096) -> torch.Tensor:
        """Works everywhere: decode a slice of rows, multiply, repeat (little extra memory)."""
        dt = x.dtype if x.device.type != "cpu" else torch.float32
        xr = rotation.rotate(x.to(dt), self.signs)
        out = []
        for v, first, r, c in self.pieces():
            for a in range(0, r, rows):
                m = min(rows, r - a)
                w = codec.decode(unpack_blocks(c[a // ROWS:-(-(a + m) // ROWS)], m), self.scale[first + a:first + a + m], v,
                                 dt)[:, :self.kr]
                out.append(xr @ w.t())
        return self._unsort(torch.cat(out, 1)).to(x.dtype)

    def dense(self, dtype=torch.float32, rows: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Ordinary weights [n, k] (or only the given rows)."""
        dev = self.codes.device
        at = None if rows is None else self.places()[rows.reshape(-1).long()]       # packed row numbers
        if dev.type == "cpu" and reader() is not None:
            m = self.n if at is None else at.numel()
            out = torch.empty(m, self.k)
            at = None if at is None else at.to(torch.int32).contiguous()
            reader().q5_decode(self._handle(), None if at is None else at.data_ptr(), m, out.data_ptr())
            return out.to(dtype)
        if at is None:
            out = torch.empty(self.n, self.k, dtype=dtype, device=dev)
            for v, first, r, c in self.pieces():
                w = codec.decode(unpack_blocks(c, r), self.scale[first:first + r], v)[:, :self.kr]
                w = rotation.unrotate(w, self.signs).to(dtype)
                if self.order is None:
                    out[first:first + r] = w
                else:
                    out[self.order[first:first + r].long()] = w
            return out
        out = torch.empty(at.numel(), self.k, dtype=dtype, device=dev)
        for v, first, r, c in self.pieces():
            i = ((at >= first) & (at < first + r)).nonzero()[:, 0]
            if i.numel():
                q = at[i] - first
                w = codec.decode(c[q // ROWS, :, _POS.to(dev)[q % ROWS]], self.scale[at[i]], v)[:, :self.kr]
                out[i] = rotation.unrotate(w, self.signs).to(dtype)
        return out

    def places(self) -> torch.Tensor:
        """Original row number -> packed row number."""
        if self.order is None:
            return torch.arange(self.n, device=self.codes.device)
        w = self.__dict__.get("_where")
        if w is None or w.device != self.order.device or w.numel() != self.n:
            w = torch.empty(self.n, dtype=torch.long, device=self.order.device)
            w[self.order.long()] = torch.arange(self.n, device=self.order.device)
            self.__dict__["_where"] = w
        return w

    def nbytes(self) -> int:
        """Size on disk: bytes + 16-bit scales and biases + rates (4 bits per row) + one bit per sign."""
        body = sum(self.width(v) * r for v, r in self.segs)
        extra = -(-self.k // 8) + (2 * self.k if self.has_gains else 0) + (self.n // 2 if self.order is not None else 0)
        return body + 2 * self.n * (1 if self.shift is None else 2) + extra

    @property
    def has_gains(self) -> bool:
        """After a lesson every input has a gain of its own, multiplied into the signs."""
        return self.signs.is_floating_point() and bool((self.signs.abs() != 1).any())

    @property
    def bits(self) -> float:
        return 8 * sum(self.width(v) * r for v, r in self.segs) / (self.n * self.k)

    @property
    def bias(self) -> Optional[torch.Tensor]:
        """In the original order, for code that reads .bias directly (inside, `shift` is in stored order)."""
        return None if self.shift is None else self._unsort(torch.zeros(1, self.n, device=self.shift.device))[0]


class QLinear(QWeight):
    def __init__(self, in_features: int, out_features: int, segs=None, bias: bool = True, device=None):
        super().__init__(out_features, in_features, segs, bias, device)
        self.in_features, self.out_features = in_features, out_features

    def forward(self, input: torch.Tensor) -> torch.Tensor:           # the names torch uses: some models pass by name
        return self.matmul(input.reshape(-1, self.k)).reshape(*input.shape[:-1], self.n)

    @property
    def weight(self) -> torch.Tensor:
        """For code that reads .weight directly (decoded on every access)."""
        return self.dense()

    def extra_repr(self) -> str:
        return f"in={self.k}, out={self.n}, bias={self.shift is not None}, {self.bits:.2f} bit/weight"


class QConv(QWeight):
    """Convolution. The weights of image models are small compared to their feature maps, so by default they
    are decoded once and kept (full speed); keep=False decodes for every call (least memory)."""
    keep = True

    def __init__(self, conv: nn.modules.conv._ConvNd, segs=None, bias: bool = False):
        n = conv.weight.shape[0]
        super().__init__(n, conv.weight[0].numel(), segs, bias, conv.weight.device)
        self.shape = tuple(conv.weight.shape)
        self.stride, self.padding, self.dilation, self.groups = conv.stride, conv.padding, conv.dilation, conv.groups
        self.padding_mode = conv.padding_mode
        self._rev = list(conv._reversed_padding_repeated_twice)
        self.in_channels, self.out_channels, self.kernel_size = conv.in_channels, conv.out_channels, conv.kernel_size
        self._full = None

    def _apply(self, fn, *a, **kw):
        self._full = None
        return super()._apply(fn, *a, **kw)

    def fill(self, pk: Packed) -> "QConv":
        self._full = None
        return super().fill(pk)

    def _weights(self, dtype) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self._full is not None and self._full[0].dtype == dtype:
            return self._full
        w = self.dense(dtype).reshape(self.shape)
        b = None if self.shift is None else self.bias.to(dtype)
        if self.keep:
            self._full = (w, b)
        return w, b

    @property
    def weight(self) -> torch.Tensor:
        return self._weights(torch.float32)[0]

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = input
        w, b = self._weights(x.dtype)
        pad = self.padding
        if self.padding_mode != "zeros":
            x, pad = F.pad(x, self._rev, mode=self.padding_mode), 0
        f = {3: F.conv1d, 4: F.conv2d, 5: F.conv3d}[len(self.shape)]
        return f(x, w, b, self.stride, pad, self.dilation, self.groups)

    def extra_repr(self) -> str:
        return f"{self.shape}, groups={self.groups}, {self.bits:.2f} bit/weight"


class QEmbedding(QWeight):
    """gain: some models (Gemma) multiply what they read from the word table by a constant."""

    def __init__(self, num: int, dim: int, segs=None, padding_idx: Optional[int] = None, device=None,
                 out_dtype=torch.float32, gain: float = 1.0):
        super().__init__(num, dim, segs, False, device)
        self.num_embeddings, self.embedding_dim, self.padding_idx = num, dim, padding_idx
        self.out_dtype, self.gain = out_dtype, gain

    def _apply(self, fn, *a, **kw):
        self.out_dtype = fn(torch.empty(0, dtype=self.out_dtype, device=self.scale.device)).dtype    # model.half(), .float()
        return super()._apply(fn, *a, **kw)

    @property
    def weight(self) -> torch.Tensor:
        return self.dense(self.out_dtype)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = self.dense(self.out_dtype, rows=input).reshape(*input.shape, self.k)
        return x if self.gain == 1 else x * self.gain

    def extra_repr(self) -> str:
        return f"{self.n}, {self.k}, {self.bits:.2f} bit/weight"


class TiedHead(nn.Module):
    """Output layer that reads the same packed table as the word embedding."""

    def __init__(self, table: QEmbedding):
        super().__init__()
        object.__setattr__(self, "_table", table)                     # not registered: saved once, with the table
        self.in_features, self.out_features = table.k, table.n

    @property
    def weight(self) -> torch.Tensor:
        return self._table.weight

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        t = self._table
        return t.matmul(input.reshape(-1, t.k)).reshape(*input.shape[:-1], t.n)


def no_shortcuts(model: nn.Module) -> None:
    """torch's own transformer layers have a shortcut that reads .weight and .bias of the layers inside directly.
    Switch it off: packed layers (and the hooks that watch them) must be called the normal way."""
    for m in model.modules():
        if isinstance(m, nn.TransformerEncoderLayer):
            m.activation_relu_or_gelu = 0
        elif isinstance(m, nn.TransformerEncoder):
            m.use_nested_tensor = False
