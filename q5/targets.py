"""Which layers of a model can be compressed, and how each kind looks to the engine.

Every kind is turned into the same picture: a matrix W [N outputs, K inputs]
and a stream of input rows [M, K] that get multiplied with it.

Two levels:
    find       linear layers and convolutions: replaced by a packed layer that computes by itself
    leftovers  every other large weight of any module (LSTM, GRU, attention of torch, transposed convolutions,
               word tables ...): packed in the file, turned back into ordinary numbers when it is loaded
"""
from __future__ import annotations

import collections
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import layers

MIN_K = 16                 # shorter rows are not worth it (depthwise convolutions, gates)
MIN_WEIGHTS = 4096         # tiny layers stay as they are


def is_hf_conv1d(m: nn.Module) -> bool:
    """GPT-2 stores its linear layers transposed, in a class called Conv1D."""
    return type(m).__name__ == "Conv1D" and hasattr(m, "nf") and getattr(m, "weight", torch.empty(0)).dim() == 2


def is_effective_conv(m: nn.Module) -> bool:
    """A convolution that computes its real weight from a parameter (FAN's strict mode)."""
    return callable(getattr(m, "normalized_weight", None)) and hasattr(m, "padding") \
        and getattr(m, "weight", torch.empty(0)).dim() == 4


class Target:
    """One layer that will be packed."""

    def __init__(self, name: str, module: nn.Module):
        self.name, self.module = name, module
        if is_effective_conv(module):
            w = module.normalized_weight().detach()
            conv = nn.Conv2d(w.shape[1], w.shape[0], tuple(w.shape[2:]), padding=module.padding, bias=False,
                             device=w.device, dtype=w.dtype)
            conv.weight.data = w.clone()
            self.module = module = conv
        self.is_conv = isinstance(module, nn.modules.conv._ConvNd)
        self.groups = module.groups if self.is_conv else 1
        w = module.weight.data
        self.dtype = w.dtype
        self.n = w.shape[1] if is_hf_conv1d(module) else w.shape[0]
        self.k = w.numel() // self.n

        self.transposed = is_hf_conv1d(module)
        self.group = 4 if self.is_conv else 64                         # rows that share one precision
        words = [x for x in name.split(".") if not x.isdigit()] or [name]
        self.kind = f"{type(module).__name__}{tuple(module.kernel_size)}" if self.is_conv else words[-1]

    @property
    def param(self) -> nn.Parameter:
        return self.module.weight

    # -- the weights --------------------------------------------------------
    def weight(self) -> torch.Tensor:
        w = self.module.weight.data
        return w.t() if is_hf_conv1d(self.module) else w.reshape(self.n, -1)

    def bias(self) -> Optional[torch.Tensor]:
        b = getattr(self.module, "bias", None)
        return None if b is None else b.data

    # -- the data -----------------------------------------------------------
    def rows(self, x: torch.Tensor, limit: int = 0, seed: int = 0) -> torch.Tensor:
        """Input of the layer -> [M, K]. `limit`: at most this many rows, chosen by `seed`."""
        if not self.is_conv:
            return _pick(x.reshape(-1, self.k), limit, seed)
        m = self.module
        nd = len(m.kernel_size)
        if x.dim() == nd + 1:
            x = x[None]
        if any(m._reversed_padding_repeated_twice):
            mode = "constant" if m.padding_mode == "zeros" else m.padding_mode
            x = F.pad(x, list(m._reversed_padding_repeated_twice), mode=mode)
        for i, (k, s, d) in enumerate(zip(m.kernel_size, m.stride, m.dilation)):
            x = x.unfold(2 + i, (k - 1) * d + 1, s)[..., ::d]
        x = x.movedim(1, 1 + nd)                                   # [B, positions.., C, kernel..]
        x = x.reshape(-1, *x.shape[1 + nd:]) if limit <= 0 else _pick_view(x, 1 + nd, limit, seed)
        return x.reshape(x.shape[0] * self.groups, self.k)

    # -- the packed replacement ----------------------------------------------
    def build(self, pk) -> nn.Module:
        if self.is_conv:
            q = layers.QConv(self.module)
        else:
            q = layers.QLinear(self.k, self.n)
        q.fill(pk)
        q.origin = self.describe()
        return q

    def describe(self) -> dict:
        """What is needed to rebuild the empty packed layer when a file is loaded."""
        m = self.module
        if not self.is_conv:
            return {"kind": "linear", "n": self.n, "k": self.k, **({"turned": True} if self.transposed else {})}
        return {"kind": f"conv{len(m.kernel_size)}d", "in": m.in_channels, "out": m.out_channels,
                "kernel": list(m.kernel_size), "stride": list(m.stride), "dilation": list(m.dilation),
                "padding": m.padding if isinstance(m.padding, str) else list(m.padding), "groups": m.groups,
                "padding_mode": m.padding_mode}


def rebuild(d: dict, segs, bias: bool) -> nn.Module:
    """The empty packed layer for a `describe()` record."""
    if d["kind"] == "linear":
        return layers.QLinear(d["k"], d["n"], segs, bias)
    cls = {"conv1d": nn.Conv1d, "conv2d": nn.Conv2d, "conv3d": nn.Conv3d}[d["kind"]]
    pad = d["padding"] if isinstance(d["padding"], str) else tuple(d["padding"])
    conv = cls(d["in"], d["out"], tuple(d["kernel"]), stride=tuple(d["stride"]), padding=pad,
               dilation=tuple(d["dilation"]), groups=d["groups"], bias=bias, padding_mode=d["padding_mode"], device="meta")
    q = layers.QConv(conv, segs, bias)
    return q.to_empty(device="cpu")


def _pick(x: torch.Tensor, limit: int, seed: int) -> torch.Tensor:
    if limit <= 0 or x.shape[0] <= limit:
        return x
    g = torch.Generator().manual_seed(seed)
    return x[torch.randint(0, x.shape[0], (limit,), generator=g).to(x.device)]


def _pick_view(x: torch.Tensor, lead: int, limit: int, seed: int) -> torch.Tensor:
    """Random positions of the first `lead` dimensions of a (strided) view, without materialising the rest."""
    total = 1
    for s in x.shape[:lead]:
        total *= s
    if total <= limit:
        return x.reshape(total, *x.shape[lead:])
    i = torch.randint(0, total, (limit,), generator=torch.Generator().manual_seed(seed)).to(x.device)
    idx: List[torch.Tensor] = []
    for s in reversed(x.shape[:lead]):
        idx.append(i % s)
        i = i // s
    return x[tuple(reversed(idx))]


def does_the_usual(m: nn.Module) -> bool:
    """Is this layer's answer really input x weight + bias? Some classes change the weight or the input first
    (weight standardisation, other kinds of padding ...); they must keep their own way of computing."""
    if is_hf_conv1d(m) or is_effective_conv(m):
        return True
    usual = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)
    if "forward" not in m.__dict__ and any(type(m).forward is c.forward for c in usual) \
            and (isinstance(m, nn.Linear) or type(m)._conv_forward in (c._conv_forward for c in usual[1:])):
        return True
    w = m.weight
    if w.is_meta:
        return False
    try:
        with torch.no_grad():
            if isinstance(m, nn.Linear):
                x = torch.randn(3, w.shape[1], device=w.device, dtype=w.dtype)
                want = F.linear(x, w, m.bias)
            else:
                size = [2 * (k - 1) * d + 3 + s for k, d, s in zip(m.kernel_size, m.dilation, m.stride)]
                x = torch.randn(1, m.in_channels, *size, device=w.device, dtype=w.dtype)
                want = m._conv_forward(x, w, m.bias)
            got = m(x)
            return torch.is_tensor(got) and got.shape == want.shape and bool((got - want).norm() <= 1e-3 * want.norm())
    except Exception:
        return False


def packable(m: nn.Module) -> bool:
    if isinstance(m, layers.QWeight):
        return False
    if is_hf_conv1d(m) or is_effective_conv(m):
        w = m.weight
        return w.numel() >= MIN_WEIGHTS and (w.shape[0] if w.dim() == 2 else w[0].numel()) >= MIN_K
    if isinstance(m, nn.Linear) or (isinstance(m, nn.modules.conv._ConvNd) and not m.transposed):
        if not isinstance(getattr(m, "weight", None), nn.Parameter):           # weight_norm, parametrizations
            return False
        return m.weight.numel() >= MIN_WEIGHTS and m.weight[0].numel() >= MIN_K and does_the_usual(m)
    return False


def _skipped(name: str, skip: Tuple[str, ...]) -> bool:
    """skip: parts of names, or "=" and a complete name."""
    return any(name == s[1:] if s.startswith("=") else s and s in name for s in skip)


def find(model: nn.Module, skip: Tuple[str, ...] = ()) -> Dict[str, nn.Module]:
    """Name -> layer, for every layer worth packing. A layer used in several places is listed once."""
    # torch's own attention reads .weight of its output layer directly: leave its inside alone
    inside = [n for n, m in model.named_modules() if isinstance(m, nn.MultiheadAttention)]
    uses = collections.Counter(id(p) for m in model.modules() for p in m._parameters.values() if p is not None)
    out = {}
    for name, m in model.named_modules():
        if packable(m) and not _skipped(name, skip) and not any(name.startswith(i + ".") for i in inside) \
                and uses[id(m.weight)] == 1:                           # one matrix in two layers stays one: see leftovers
            out[name] = m
    return out


def leftovers(model: nn.Module, found: Dict[str, nn.Module], skip: Tuple[str, ...] = ()) -> Dict[str, nn.Parameter]:
    """Name -> weight, for the large weights that do not belong to a layer of `find` (each one once)."""
    done = {id(m) for m in found.values()}
    out, seen = {}, set()
    for name, m in model.named_modules():
        if id(m) in done or isinstance(m, layers.QWeight) or _skipped(name, skip):
            continue
        for leaf, p in m._parameters.items():
            if p is not None and p.dim() >= 2 and p.is_floating_point() and p.numel() >= MIN_WEIGHTS \
                    and p.numel() // n_rows(p) >= MIN_K and id(p) not in seen:
                seen.add(id(p))
                out[f"{name}.{leaf}" if name else leaf] = p
    return out


def n_rows(p: torch.Tensor) -> int:
    """How a leftover weight is cut into rows: along its first dimension that is not 1."""
    return next((s for s in p.shape[:-1] if s > 1), 1)


def given(args: tuple, kw: dict) -> torch.Tensor:
    """What a layer is called with, also when it was passed by name."""
    return args[0] if args else next(x for x in kw.values() if torch.is_tensor(x))


def users(model: nn.Module, p: nn.Parameter) -> List[Tuple[nn.Module, str]]:
    """Every module that uses this weight, and what it calls it."""
    return [(m, leaf) for m in model.modules() for leaf, q in m._parameters.items() if q is p]


def input_of(m: nn.Module, leaf: str, args: tuple) -> Optional[torch.Tensor]:
    """What a leftover weight is multiplied with, when that is the input of its module."""
    if isinstance(m, nn.Linear):                                       # a matrix that it shares with another layer
        return args[0] if args else None
    if isinstance(m, nn.MultiheadAttention) and leaf == "in_proj_weight":
        return args[0] if len(args) > 2 and args[0] is args[1] and args[1] is args[2] else None
    if isinstance(m, nn.RNNBase) and leaf in ("weight_ih_l0", "weight_ih_l0_reverse") and args and torch.is_tensor(args[0]):
        return args[0]
    return None


def parent(model: nn.Module, name: str) -> Tuple[nn.Module, str]:
    head, _, leaf = name.rpartition(".")
    return (model.get_submodule(head) if head else model), leaf


def replace(model: nn.Module, name: str, new: nn.Module) -> None:
    """Swap a layer everywhere it is used (the same object may be registered twice)."""
    old = model.get_submodule(name)
    for m in list(model.modules()):
        for leaf, child in list(m._modules.items()):
            if child is old:
                m._modules[leaf] = new

