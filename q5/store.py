"""The .q5 file: one safetensors file (no pickle, safe to share).

Packed layers are stored as their bytes + one 16-bit scale per row + one bit per
sign; everything that was not packed is stored unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import torch
import torch.nn as nn

from . import codec, experts, layers, targets

FORMAT = 2


def _half(x: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """float32 -> float16 without losing small values: x = half * peak"""
    peak = float(x.abs().max()) or 1.0
    return (x / peak).to(torch.float16), peak


def _pack_signs(s: torch.Tensor) -> torch.Tensor:
    b = (s < 0).to(torch.uint8)
    b = nn.functional.pad(b, (0, -b.numel() % 8)).reshape(-1, 8)
    return (b << torch.arange(8, dtype=torch.uint8, device=b.device)).sum(1).to(torch.uint8)


def _pack_nibbles(v: torch.Tensor) -> torch.Tensor:
    v = nn.functional.pad(v, (0, v.numel() % 2))
    return (v[::2] | (v[1::2] << 4)).contiguous()


def _unpack_nibbles(b: torch.Tensor, n: int) -> torch.Tensor:
    return torch.stack((b & 15, b >> 4), 1).reshape(-1)[:n].contiguous()


def _unpack_signs(b: torch.Tensor, k: int) -> torch.Tensor:
    bits = (b[:, None] >> torch.arange(8, dtype=torch.uint8)) & 1
    return (1 - 2 * bits.to(torch.int8)).reshape(-1)[:k].contiguous()


def _safetensors():
    """The small library behind the file (a computer that never ran a ready-made model does not have it yet)."""
    from .bootstrap import ensure_extra
    if not ensure_extra(["safetensors"], ["safetensors"]):
        raise RuntimeError("تعذّر تثبيت مكتبة safetensors. تأكد من الإنترنت ثم أعد المحاولة.")
    import safetensors.torch
    return safetensors


def save(model: nn.Module, path, info: Optional[dict] = None) -> int:
    """Write the compressed model. Returns the size of the file in bytes."""
    save_file = _safetensors().torch.save_file
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    meta = {"format": FORMAT, "layers": {}, "tied": {}, "same": {}, "experts": experts.stacks(model), "info": info or {}}
    names = {id(m): n for n, m in model.named_modules()}
    values = model.__dict__.get("_q5_values", {})                      # packed only here, ordinary in memory
    for name, q in values.items():
        p = targets.parent(model, name)
        q.origin = {"kind": "values", "shape": list(p[0]._parameters[p[1]].shape), "n": q.n, "k": q.k,
                    "type": str(p[0]._parameters[p[1]].dtype).split(".")[-1]}
    for name, m in list(model.named_modules()) + list(values.items()):
        if isinstance(m, layers.TiedHead):
            meta["tied"][name] = names[id(m._table)]
        if not isinstance(m, layers.QWeight):
            continue
        d = dict(m.origin, segs=m.segs, bias=m.shift is not None)
        tensors[f"{name}.codes"] = torch.cat([layers.unpack_blocks(c, r).reshape(-1) for _, _, r, c in m.pieces()]).cpu()
        if m.order is not None:                                        # rates of the rows: the order follows from them
            tensors[f"{name}.rates"] = _pack_nibbles(m.rates().cpu())
        tensors[f"{name}.scale"], d["scale_peak"] = _half(m.scale.cpu())
        tensors[f"{name}.signs"] = _pack_signs(m.signs.cpu())
        if m.has_gains:                                                # learned in the lesson (tune.py)
            tensors[f"{name}.gains"], d["gain_peak"] = _half(m.signs.abs().float().cpu())
        if m.shift is not None:
            tensors[f"{name}.bias"], d["bias_peak"] = _half(m.shift.cpu())
        if isinstance(m, layers.QEmbedding):
            d["dtype"] = str(m.out_dtype).split(".")[-1]
        meta["layers"][name] = d
    if not meta["layers"]:
        raise ValueError("النموذج غير مضغوط: استعمل compress أولاً")
    packed = tuple(n + "." for n in meta["layers"])
    seen: Dict[tuple, str] = {}
    for k, t in model.state_dict().items():
        if k.startswith(packed):
            continue
        key = (t.data_ptr(), tuple(t.shape), t.dtype)
        if t.numel() and key in seen:                                  # tensors shared by several layers: once
            meta["same"][k] = seen[key]
            continue
        seen[key] = k
        if k not in values:
            tensors[k] = t.detach().cpu().contiguous().clone()
    save_file(tensors, str(path), metadata={"q5": json.dumps(meta, ensure_ascii=False)})
    return path.stat().st_size


def read_info(path) -> dict:
    safe_open = _safetensors().safe_open
    with safe_open(str(path), "pt") as f:
        meta = (f.metadata() or {}).get("q5")
    if not meta:
        raise ValueError(f"{path} ليس ملف Q5")
    meta = json.loads(meta)
    if meta["format"] != FORMAT:
        raise ValueError(f"صيغة الملف {meta['format']} غير مدعومة في هذه النسخة")
    return meta


def _packed(f, meta: dict) -> Iterator[Tuple[str, dict, layers.QWeight]]:
    """The packed layers of an open file, one after the other: (name, description, layer)."""
    for name, d in meta["layers"].items():
        segs, k_bias = [tuple(x) for x in d["segs"]], d["bias"]
        if d["kind"] == "embedding":
            q = layers.QEmbedding(d["n"], d["k"], segs, d.get("pad"), out_dtype=getattr(torch, d["dtype"]),
                                  gain=d.get("gain", 1.0))
        elif d["kind"] == "values":
            q = layers.QWeight(d["n"], d["k"], segs)
        else:
            q = targets.rebuild(d, segs, k_bias)
        q.origin = {k: x for k, x in d.items() if k not in ("segs", "bias", "scale_peak", "bias_peak", "gain_peak", "dtype")}
        raw, a, blocks = f.get_tensor(f"{name}.codes"), 0, []
        for v, r in segs:
            t = q.width(v)
            blocks.append(layers.pack_blocks(raw[a:a + r * t].reshape(r, t)).reshape(-1))
            a += r * t
        q.codes = torch.cat(blocks)
        if len(segs) > 1:
            q.order = codec.row_order(_unpack_nibbles(f.get_tensor(f"{name}.rates"), q.n)).to(torch.int32)
        q.scale = f.get_tensor(f"{name}.scale").float() * d["scale_peak"]
        q.signs = _unpack_signs(f.get_tensor(f"{name}.signs"), q.k)
        if "gain_peak" in d:
            q.signs = q.signs * f.get_tensor(f"{name}.gains").float() * d["gain_peak"]
        q.shift = f.get_tensor(f"{name}.bias").float() * d["bias_peak"] if k_bias else None
        q._c = None
        yield name, d, q


def unpack(path, dtype=torch.float32) -> Dict[str, torch.Tensor]:
    """The file as ordinary weights (a state_dict): what other programs understand. Large again, of course."""
    safe_open = _safetensors().safe_open
    meta = read_info(path)
    state: Dict[str, torch.Tensor] = {}
    with safe_open(str(path), "pt") as f:
        for name, d, q in _packed(f, meta):
            if d["kind"] == "values":
                state[name] = q.dense(dtype).reshape(d["shape"])
                continue
            w = q.dense(dtype)
            if d.get("turned"):                                        # GPT-2 keeps its linear layers transposed
                w = w.t().contiguous()
            state[f"{name}.weight"] = w.reshape(q.shape) if isinstance(q, layers.QConv) else w
            if q.shift is not None:
                state[f"{name}.bias"] = q.bias.to(dtype)
        for name, table in meta["tied"].items():
            state[f"{name}.weight"] = state[f"{table}.weight"]
        packed = tuple(n + "." for n in meta["layers"])
        for k in f.keys():
            if not k.startswith(packed):
                t = f.get_tensor(k).clone()
                state[k] = t.to(dtype) if t.is_floating_point() else t
    for k, other in meta["same"].items():
        state[k] = state[other]
    experts.fuse(state, meta.get("experts", {}))
    return state


def load(model: nn.Module, path, device: Optional[str] = None) -> nn.Module:
    """Fill `model` (the same architecture, any or no weights) with a compressed file."""
    safe_open = _safetensors().safe_open
    meta = read_info(path)
    state: Dict[str, torch.Tensor] = {}
    values: Dict[str, layers.QWeight] = {}
    layers.no_shortcuts(model)
    if meta.get("experts"):
        experts.split(model)
    with safe_open(str(path), "pt") as f:
        for name, d, q in _packed(f, meta):
            if d["kind"] == "values":
                state[name] = q.dense().reshape(d["shape"]).to(getattr(torch, d["type"]))
                values[name] = q
                continue
            owner, leaf = targets.parent(model, name)
            setattr(owner, leaf, q)
        for name, table in meta["tied"].items():
            owner, leaf = targets.parent(model, name)
            setattr(owner, leaf, layers.TiedHead(model.get_submodule(table)))
        packed = tuple(n + "." for n in meta["layers"])
        for k in f.keys():
            if not k.startswith(packed):
                state[k] = f.get_tensor(k).clone()                     # a copy, so that the file can be closed
    for k, other in meta["same"].items():
        state[k] = state[other]
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in missing if not k.startswith(packed)]
    if missing or unexpected:
        raise RuntimeError(f"الملف لا يطابق هذا النموذج. ناقص: {missing[:4]}  زائد: {unexpected[:4]}")
    if values:
        model.__dict__["_q5_values"] = values
    model.eval()
    return model.to(device) if device else model
