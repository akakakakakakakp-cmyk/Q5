"""Compressing a whole model, whatever it is.

Two copies of the model read the same example data side by side: the original
and the one being compressed. Layers are handled in the order the data reaches
them, so each layer can repair what the layers before it got wrong
(see engine.py). Before that, one look at the original model measures how much
its answers depend on every single neuron, and the total size is distributed
accordingly (see budget.py).

    compress(model, data)          any PyTorch model: CNN, ViT, AFNN, FAN, MLP ...
    lm.compress_lm(...)            language models, one block at a time (little memory)
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

from . import layers, rotation, targets
from .budget import Budget, Share, row_power, sensitivity, unseen_words
from .experts import Stack
from .engine import Packed, Settings, Stats, compress_matrix, free_memory, stats_for
from .targets import Target


class Stop(Exception):
    """Raised inside a hook once the wanted input has been seen: the rest of the forward pass is not needed."""


@dataclass
class Call:
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)

    def __call__(self, module: nn.Module):
        return module(*self.args, **self.kwargs)

    def look(self, x: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """x: what a layer was given during this call. Returns how to look at it (painters.Guided has a reason to)."""
        return lambda x: x


def as_call(batch: Any, device=None) -> Call:
    """One batch of example data -> how to call the model with it."""
    if isinstance(batch, Call):
        c = copy.copy(batch)                                           # (it may be a special kind of call)
        c.args, c.kwargs = to(c.args, device), to(c.kwargs, device)
        return c
    if isinstance(batch, dict) or hasattr(batch, "keys"):
        c = Call((), {k: batch[k] for k in batch.keys()})
    elif isinstance(batch, (tuple, list)):
        b = list(batch)
        if len(b) == 2 and torch.is_tensor(b[1]) and not b[1].is_floating_point() and b[1].dim() <= 1:
            b = b[:1]                                                  # (inputs, labels): labels are not needed
        c = Call(tuple(b))
    else:
        c = Call((batch,))
    return Call(to(c.args, device), to(c.kwargs, device))


def to(obj, device, dtype=None):
    if device is None:
        return obj
    if torch.is_tensor(obj):
        return obj.to(device=device, dtype=dtype if obj.is_floating_point() else None)
    if isinstance(obj, (tuple, list)):
        return type(obj)(to(o, device, dtype) for o in obj)
    if isinstance(obj, dict):
        return {k: to(v, device, dtype) for k, v in obj.items()}
    return obj


def first_tensor(out) -> torch.Tensor:
    """The main output of a model: .logits if there is one, else the first tensor."""
    if torch.is_tensor(out):
        return out
    if hasattr(out, "keys"):
        if "logits" in out.keys():
            return out["logits"]
        out = [out[k] for k in out.keys()]
    if isinstance(out, (tuple, list)):
        for o in out:
            try:
                return first_tensor(o)
            except TypeError:
                pass
    raise TypeError(f"no tensor in the model's output ({type(out).__name__})")


# ---------------------------------------------------------------------------
# watching a model run
# ---------------------------------------------------------------------------
def plan(block: nn.Module, calls: List[Call], found: Dict[str, Target]) -> Tuple[List[List[str]], Dict[str, int]]:
    """Layers grouped in 'waves' (same input = same wave) in execution order; how often a layer is used by one batch.
    One look is enough, except for models that use some layers only now and then (experts)."""
    seen, keys, count, keep, first = [], {}, {}, [], {}
    now = [0]

    def hook(name):
        def f(mod, args, kw):
            x = targets.given(args, kw)
            keep.append(x)                                             # alive: its address cannot be reused
            if name not in keys:
                keys[name] = (now[0], x.data_ptr(), tuple(x.shape), x._version, x.dtype)
                seen.append(name)
                first[name] = now[0]
            count[name] = count.get(name, 0) + (first[name] == now[0])
        return f

    handles = [block.get_submodule(n).register_forward_pre_hook(hook(n), with_kwargs=True) for n in found]
    try:
        for i, call in enumerate(calls):
            now[0] = i
            call(block)
            keep.clear()
            if len(seen) == len(found) or (i > 0 and not any(first[n] == i for n in seen)):
                break                                                  # everything seen, or nothing new any more
    finally:
        for h in handles:
            h.remove()
    waves: List[List[str]] = []
    where: Dict[tuple, int] = {}
    for n in seen:
        conv = found[n].module if found[n].is_conv else None
        key = (keys[n], count[n], None if conv is None else (conv.kernel_size, conv.stride, conv.padding, conv.dilation,
                                                             conv.groups, conv.padding_mode))
        if count[n] == 1 and key in where:
            waves[where[key]].append(n)
        else:
            where[key] = len(waves)
            waves.append([n])
    return waves, count


def steps(block: nn.Module, waves: List[List[str]], together: int = 16) -> List[List[List[str]]]:
    """Waves that can be watched in one go: the same matrix of different experts does not depend on each other."""
    out: List[List[List[str]]] = []
    last = None
    for w in waves:
        owner = w[0].rpartition(".")[0]
        mine = owner if owner and isinstance(block.get_submodule(owner), Stack) else None
        if mine is not None and mine == last and len(out[-1]) < together:
            out[-1].append(w)
        else:
            out.append([w])
        last = mine
    return out


def _copy(x):
    """Copy of what a module returned: (copy, bytes). TypeError for kinds that are not known."""
    if torch.is_tensor(x):
        return x.detach().clone(), x.numel() * x.element_size()
    if x is None or isinstance(x, (bool, int, float, str)):
        return x, 0
    if type(x) in (tuple, list):
        parts = [_copy(v) for v in x]
        return type(x)(p[0] for p in parts), sum(p[1] for p in parts)
    if type(x) is dict:
        parts = {k: _copy(v) for k, v in x.items()}
        return {k: p[0] for k, p in parts.items()}, sum(p[1] for p in parts.values())
    raise TypeError(type(x).__name__)


class Memory:
    """The parts of a model in front of the layer being compressed do not change any more: remember their answers
    instead of computing them again for every layer (that would cost layers x layers).

    An answer is found again by its place in the program: the chain of calls that led to it."""

    def __init__(self, model: nn.Module, heavy: Iterable[str], limit: float):
        self.kept: Dict[tuple, tuple] = {}
        self.bytes, self.limit = 0, limit
        self.stack: List[dict] = []
        self.on = False
        inside = {model.get_submodule(n) for n in heavy}
        worth = lambda m: any(c in inside or "Pool" in type(c).__name__ for c in m.modules())
        self.wrapped = [m for m in model.modules() if m is not model and not isinstance(m, torch.jit.ScriptModule) and worth(m)]
        self.before = [m.__dict__.get("forward") for m in self.wrapped]
        for m in self.wrapped:
            m.forward = self._wrap(m, m.forward)

    def close(self) -> None:
        for m, f in zip(self.wrapped, self.before):
            m.__dict__.pop("forward", None)
            if f is not None:                                          # somebody else had replaced it already
                m.forward = f
        self.kept.clear()
        self.wrapped = []

    def start(self, batch: int, on: bool = True) -> None:
        self.stack = [{"key": (batch,), "count": {}, "saved": []}]
        self.on = on

    def _wrap(self, m: nn.Module, original: Callable) -> Callable:
        def forward(*args, **kw):
            if not self.on:
                return original(*args, **kw)
            up = self.stack[-1]
            nth = up["count"][id(m)] = up["count"].get(id(m), 0) + 1
            key = up["key"] + ((id(m), nth),)
            if key in self.kept:
                up["saved"].append(key)
                return _copy(self.kept[key][0])[0]
            me = {"key": key, "count": {}, "saved": []}
            self.stack.append(me)
            out = original(*args, **kw)
            if self.stack[-1] is me:
                self.stack.pop()
            if not self.on:                                            # it contains the layer that is still changing
                return out
            try:
                keep, size = _copy(out)
            except TypeError:
                size = float("inf")
            freed = sum(self.kept[k][1] for k in me["saved"] if k in self.kept)
            if self.bytes - freed + size <= self.limit:
                for k in me["saved"]:                                  # its own parts are not needed any more
                    self.bytes -= self.kept.pop(k, (0, 0))[1]
                self.kept[key] = (keep, size)
                self.bytes += size
                up["saved"].append(key)
            else:
                up["saved"] += me["saved"]
            return out
        return forward


def followers(model: nn.Module, call: Call, found: Dict[str, Target]) -> Dict[str, str]:
    """Convolution without a bias -> the BatchNorm that reads its output. The BatchNorm subtracts a mean from every
    channel, so a constant error of the convolution can be corrected there, at no cost."""
    outputs: Dict[int, str] = {}
    keep, pairs, uses = [], {}, {}

    def conv(name):
        def f(m, args, out):
            keep.append(out)                                           # alive: its number cannot be reused
            outputs[id(out)] = name
            uses[name] = uses.get(name, 0) + 1
        return f

    def norm(name):
        def f(m, args):
            uses[name] = uses.get(name, 0) + 1
            if args and id(args[0]) in outputs:
                pairs[outputs[id(args[0])]] = name
        return f

    hs = [model.get_submodule(n).register_forward_hook(conv(n)) for n, t in found.items() if t.is_conv and t.bias() is None]
    hs += [m.register_forward_pre_hook(norm(n)) for n, m in model.named_modules()
           if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.running_mean is not None]
    try:
        with torch.no_grad():
            call(model)
    finally:
        for h in hs:
            h.remove()
    readers = list(pairs.values())
    return {c: b for c, b in pairs.items() if uses[c] == uses[b] == 1 and readers.count(b) == 1}


def watch(block: nn.Module, call: Call, names: Dict[str, int], memory: Optional[Memory] = None,
          batch: int = 0, use: bool = True) -> Dict[str, List[torch.Tensor]]:
    """Inputs of some layers (name -> how often it is used) during one forward pass, which is stopped as soon as
    they are complete."""
    got: Dict[str, List[torch.Tensor]] = {n: [] for n in names}
    missing = [sum(names.values())]

    def see(name):
        def f(mod, args, kw):
            got[name].append(targets.given(args, kw).detach())
            if memory is not None:
                memory.on = False
            missing[0] -= 1
            if missing[0] <= 0:
                raise Stop
        return f

    if memory is not None:
        memory.start(batch, use)
    hs = [block.get_submodule(n).register_forward_pre_hook(see(n), with_kwargs=True) for n in names]
    try:
        call(block)
    except Stop:
        pass
    finally:
        for h in hs:
            h.remove()
        if memory is not None:
            memory.on = False
    return got


def same(a: Dict[str, List[torch.Tensor]], b: Dict[str, List[torch.Tensor]]) -> bool:
    return all(len(a[n]) == len(b[n]) and all(x.shape == y.shape and bool((x - y).float().norm() <= 1e-3 * y.float().norm())
                                              for x, y in zip(a[n], b[n])) for n in b)


def row_limit(t: Target, rows_total: int, n_calls: int, n_uses: int) -> int:
    """How many rows of one call are used (0 = all of them)."""
    per = max(64, rows_total // max(1, n_calls * n_uses))
    return 0 if not t.is_conv and per >= 512 else per


@dataclass
class Words:
    """What is known about the word table of a model that reads text."""
    table: nn.Parameter
    seen: List[torch.Tensor]                                           # the words of the examples
    counts: Optional[torch.Tensor] = None                              # how often every word occurs in a larger text


def make_budget(model: nn.Module, calls: List[Call], found: Dict[str, Target], s: Settings, answer: str = "auto",
                log: Optional[Callable[[str], None]] = None, rest: Optional[Dict[str, nn.Parameter]] = None,
                words: Optional[Words] = None) -> Budget:
    """Measure how much every row of every layer matters, and turn the wanted size into a budget."""
    rest = rest or {}
    weights = {n: (t.param, t.transposed) for n, t in found.items()}
    weights.update({n: (p, targets.n_rows(p)) for n, p in rest.items()})
    damage = sensitivity(model, calls, weights, first_tensor, answer, log=log)
    for n, p in rest.items():
        if words is not None and p is words.table and n in damage and damage[n].numel() == p.shape[0]:
            damage[n] = unseen_words(damage[n], words.seen, words.counts, row_power(p))
    look = lambda n: ((rest[n].numel() // targets.n_rows(rest[n]), n.split(".")[-1], REST_GROUP) if n in rest
                      else (found[n].k, found[n].kind, found[n].group))
    return Budget({n: Share(d, rotation.factor(k)[0], kind, group) for n, d in damage.items() for k, kind, group in [look(n)]},
                  s.bits, floor=s.floor)


def alone(w: torch.Tensor, group: int, s: Settings) -> Callable[[float], torch.Tensor]:
    """Rates for a layer the data says nothing about: its own small budget, larger rows are finer."""
    power = w.float().pow(2).mean(1).cpu()
    return lambda gain: Budget({"x": Share(power, rotation.factor(w.shape[1])[0], "x", group)}, s.bits).rates_for("x", gain)


# ---------------------------------------------------------------------------
# one block (a transformer block, or a complete small model)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compress_block(fb: nn.Module, qb: nn.Module, calls_f: List[Call], calls_q: List[Call], found: Dict[str, Target],
                   s: Settings, rates: Optional[Callable[[str], Optional[Callable]]] = None, rows_total: int = 32768,
                   cache_bytes: Optional[float] = None, progress: Optional[Callable[[str, Packed], None]] = None,
                   norms: Optional[Dict[str, str]] = None) -> Dict[str, Packed]:
    """fb: the original block. qb: its copy; every layer of it is replaced by its compressed
    (but still ordinary, dense) version. Returns the packed form of every layer.
    norms: see `followers`; the BatchNorms of qb take over the constant corrections of these layers."""
    done: Dict[str, Packed] = {}
    if not found:
        return done
    waves, count = plan(fb, calls_f, found)
    if cache_bytes is None:
        cache_bytes = room(next(iter(found.values())).weight().device)

    def finish(names: List[str], st: Optional[Stats]):
        for n in names:
            t, own = found[n], copy.copy(s)
            if t.groups > 1:
                own.heal = own.bias = False                            # one shared picture of the inputs of all groups
            own.new_bias = s.new_bias or n in (norms or {})
            pk = compress_matrix(t.weight(), t.bias(), st, own, rates=(rates(n) if rates else None) or alone(t.weight(), t.group, s))
            if n in (norms or {}) and pk.bias is not None:
                qb.get_submodule(norms[n]).running_mean.sub_(pk.bias)  # out + bias - mean = out - (mean - bias)
                pk.bias = None
            done[n] = pk
            set_dense(qb, n, t, pk)
            if progress:
                progress(n, pk)

    # the original's inputs can be recorded in one pass when they are small enough
    cached: Dict[str, List[List[torch.Tensor]]] = {}
    if _input_bytes(fb, calls_f[0], waves) * len(calls_f) <= cache_bytes:
        cached = {w[0]: [] for w in waves}
        for c in calls_f:
            got: Dict[str, list] = {w[0]: [] for w in waves}
            hs = [fb.get_submodule(n).register_forward_pre_hook(
                lambda m, a, kw, n=n: got[n].append(targets.given(a, kw).detach().clone()), with_kwargs=True) for n in got]
            c(fb)
            for h in hs:
                h.remove()
            for n in got:
                cached[n].append(got[n])

    # both models get a memory; for every layer, the first batch is also computed without it, to be sure
    memory = {id(b): Memory(b, found, cache_bytes / 2) for b in (fb, qb)} if len(waves) > 2 else {}

    def inputs(block: nn.Module, call: Call, names: List[str], i: int, check: bool) -> Dict[str, List[torch.Tensor]]:
        mem, times = memory.get(id(block)), {n: count[n] for n in names}
        got = watch(block, call, times, mem, i)
        if mem is not None and check:
            plain = watch(block, call, times, mem, i, use=False)
            if not same(got, plain):                                   # some part has a will of its own
                memory.pop(id(block)).close()
            return plain
        return got

    try:
        for w, step in enumerate(steps(fb, waves)):
            work = []                                                  # (layers with the same input, one of them, statistics, rows)
            for wave in step:
                t = found[wave[0]]
                st = stats_for(t.k, t.weight().device, s.heal and t.groups == 1, len(step))
                if st is None:                                         # not enough memory to look at its inputs
                    finish(wave, None)
                else:
                    work.append((wave, t, st, row_limit(t, rows_total, len(calls_f), count[wave[0]])))
            names = [wave[0] for wave, *_ in work]
            pairs = any(st.paired for _, _, st, _ in work)
            for i, (cf, cq) in enumerate(zip(calls_f, calls_q) if work else ()):
                check = i == 0 and w > 0
                xf = {n: cached[n][i] for n in names} if cached else inputs(fb, cf, names, i, check) if pairs else {}
                xq = inputs(qb, cq, names, i, check)
                for (n, *_), t, st, lim in work:
                    for j, q in enumerate(xq[n]):
                        f = xf[n][j] if pairs and j < len(xf[n]) and xf[n][j].shape == q.shape else None
                        seed, look = i * 1009 + j, cq.look(q)
                        st.add(t.rows(look(q), lim, seed), None if f is None else t.rows(look(f), lim, seed))
            for wave, _, st, _ in work:
                cached.pop(wave[0], None)
                finish(wave, st if st.n else None)
    finally:
        for m in memory.values():
            m.close()
    finish([n for n in found if n not in done], None)                  # layers this data never reaches
    return done


def room(device: torch.device) -> float:
    """Bytes that may be used to remember what the layers have seen."""
    if device.type == "cuda":
        return 0.4 * free_memory(device)
    return min(8e9, max(1e9, 0.4 * free_memory()))


def _input_bytes(block: nn.Module, call: Call, waves: List[List[str]]) -> int:
    total = []

    def see(m, args, kw):
        x = targets.given(args, kw)
        total.append(x.numel() * x.element_size())
    hs = [block.get_submodule(w[0]).register_forward_pre_hook(see, with_kwargs=True) for w in waves]
    call(block)
    for h in hs:
        h.remove()
    return sum(total)


def set_dense(block: nn.Module, name: str, t: Target, pk: Packed) -> None:
    """Put the compressed weights into the ordinary layer (fast to run while the rest is being compressed)."""
    m = block.get_submodule(name)
    w = pk.weight(t.dtype)
    if targets.is_hf_conv1d(m):
        w = w.t().contiguous()
    m.weight = nn.Parameter(w.reshape(m.weight.shape), requires_grad=False)
    m.bias = None if pk.bias is None else nn.Parameter(pk.bias.to(t.dtype), requires_grad=False)


# ---------------------------------------------------------------------------
# weights that no packed layer exists for (LSTM, torch's attention, transposed convolutions ...)
# ---------------------------------------------------------------------------
REST_GROUP = 4


@torch.no_grad()
def compress_rest(model: nn.Module, qb: nn.Module, calls: List[Call], rest: Dict[str, nn.Parameter], s: Settings,
                  rates: Callable[[str], Optional[Callable]], progress: Callable[[str, Packed], None]) -> Dict[str, Packed]:
    """Packed for the file; `qb` gets the (slightly changed) ordinary weights, so that the layers after them can
    repair the difference."""
    stats: Dict[str, Stats] = {}
    hooks = []
    tables = set()                                                     # word tables: their rows are also used directly
    for n, p in rest.items():
        for m, leaf in targets.users(model, p):
            def see(m, args, n=n, leaf=leaf, k=p.numel() // targets.n_rows(p)):
                x = targets.input_of(m, leaf, args)
                if x is not None and x.shape[-1] == k:
                    if n not in stats:
                        stats[n] = stats_for(k, x.device, False, len(rest))
                    if stats[n] is not None:
                        stats[n].add(x.detach())
            hooks.append(m.register_forward_pre_hook(see))
            if isinstance(m, nn.Embedding):
                tables.add(n)
    try:
        for c in calls:
            c(model)
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for n, p in rest.items():
        w = p.data.reshape(targets.n_rows(p), -1)
        st, H, damp = stats.get(n), None, s
        if st is not None:
            H, damp = st.finish(False)[0], copy.copy(s)
            damp.damp = s.damp + min(0.3, w.shape[1] / st.n)
            if n in tables:
                H = H / H.diagonal().mean() + 0.3 * torch.eye(H.shape[0], device=H.device)
        out[n] = compress_matrix(w, None, None, damp, H=H, rates=rates(n) or alone(w, REST_GROUP, s))
        put(qb, n, out[n].weight(p.dtype).reshape(p.shape))
        progress(n, out[n])
    return out


def put(model: nn.Module, name: str, w: torch.Tensor) -> None:
    """Replace one weight, everywhere it is used."""
    owner, leaf = targets.parent(model, name)
    old, new = owner._parameters[leaf], nn.Parameter(w, requires_grad=False)
    for m in model.modules():
        for k, p in list(m._parameters.items()):
            if p is old:
                setattr(m, k, new)
                if isinstance(m, nn.RNNBase):
                    m.flatten_parameters()


# ---------------------------------------------------------------------------
# any model
# ---------------------------------------------------------------------------
@dataclass
class Report:
    layers: List[dict] = field(default_factory=list)
    bytes_before: int = 0
    bytes_after: int = 0
    seconds: float = 0.0
    damage: Optional[float] = None
    lesson: List[float] = field(default_factory=list)


def model_bytes(model: nn.Module) -> int:
    """Size on disk: packed layers + everything else in its own precision (shared tensors once)."""
    total, seen = 0, set()
    for n, q in values(model).items():
        owner, leaf = targets.parent(model, n)
        seen.add(id(owner._parameters[leaf]))
        total += q.nbytes()
    for m in model.modules():
        if isinstance(m, layers.QWeight):
            if id(m) not in seen:
                seen.add(id(m))
                total += m.nbytes()
            continue
        for x in list(m._parameters.values()) + [b for n, b in m._buffers.items() if n not in m._non_persistent_buffers_set]:
            if x is not None and id(x) not in seen:
                seen.add(id(x))
                total += x.numel() * x.element_size()
    return total


def values(model: nn.Module) -> Dict[str, layers.QWeight]:
    """The packed form of the weights that are ordinary in memory (see compress_rest), by name."""
    return model.__dict__.get("_q5_values", {})


def forget_results(model: nn.Module) -> None:
    """Numbers that a model left in its own attributes while running cannot be copied: cut them off from their history."""
    for m in model.modules():
        for k, x in list(vars(m).items()):
            if torch.is_tensor(x) and not x.is_leaf:
                m.__dict__[k] = x.detach()


def compress(model: nn.Module, data: Optional[Iterable] = None, settings: Optional[Settings] = None,
             answer: str = "auto", rows_total: int = 32768, skip: Tuple[str, ...] = (), device=None,
             log: Callable[[str], None] = print, words: Optional[Words] = None) -> Report:
    """Compress any model in place. `data`: a few batches of real inputs (without labels, or (inputs, labels)).
    answer: "classes" when the output is class scores, "values" for anything else, "auto" to guess."""
    s = settings or Settings()
    t0 = time.time()
    model.eval()
    if device is not None:
        model.to(device)
    device = next(model.parameters()).device
    rep = Report(bytes_before=model_bytes(model))
    layers.no_shortcuts(model)
    forget_results(model)
    names = targets.find(model, skip)
    rest = targets.leftovers(model, names, skip)
    if not names and not rest:
        raise ValueError("لا توجد طبقات قابلة للضغط في هذا النموذج")
    calls = [as_call(b, device) for b in data] if data is not None else []
    found = {n: Target(n, m) for n, m in names.items()}
    for n, t in found.items():
        if t.module is not names[n]:                                   # layers that compute their weight: make it plain
            targets.replace(model, n, t.module)
    qb = copy.deepcopy(model)                                          # becomes the compressed one (before measuring:
    total = len(found) + len(rest)                                     # some networks cannot be copied afterwards)

    def progress(n, pk):
        rep.layers.append({"name": n, "error": pk.error, "bits": pk.bits, "shape": [pk.n, pk.signs.numel()]})
        if len(rep.layers) % max(1, total // 10) == 0 or len(rep.layers) == total:
            log(f"  الطبقة {len(rep.layers)}/{total}  ({time.time() - t0:.0f} ثانية)")

    teacher = []
    if calls and s.lesson and found:
        with torch.no_grad():
            teacher = [first_tensor(c(model)).detach().clone() for c in calls]
    rates = lambda n: None
    if calls and not s.v:
        budget = make_budget(model, calls, found, s, answer, log=log, rest=rest, words=words)
        rates = lambda n: (lambda gain: budget.rates_for(n, gain)) if n in budget.left else None
    if not calls:
        log("  لا توجد بيانات أمثلة: ضغط بدون معايرة (أضعف). يُفضّل تمرير بعض الصور أو النصوص.")
    other = compress_rest(model, qb, calls, rest, s, rates, progress)
    means = {}
    if calls:
        norms = followers(model, calls[0], found)
        done = compress_block(model, qb, calls, calls, found, s, rates, rows_total, progress=progress, norms=norms)
        means = {b: qb.get_submodule(b).running_mean.clone() for b in norms.values()}
    else:
        done = {}
        for n, t in found.items():
            done[n] = compress_matrix(t.weight(), t.bias(), None, s, rates=alone(t.weight(), t.group, s))
            progress(n, done[n])
    del qb
    for n, mean in means.items():
        model.get_submodule(n).running_mean.copy_(mean)
    for n, pk in other.items():
        p = rest[n]
        put(model, n, pk.weight(p.dtype).reshape(p.shape))
        model.__dict__.setdefault("_q5_values", {})[n] = layers.QWeight(pk.n, pk.signs.numel()).fill(pk).cpu()
    for n, pk in done.items():
        targets.replace(model, n, found[n].build(pk))
    if teacher:
        from . import tune
        classes = answer == "classes" or (answer == "auto" and teacher[0].dim() == 2 and teacher[0].shape[1] > 1)
        rep.lesson = tune.tune(model, tune.output_loss(calls, teacher, first_tensor, classes), len(calls), s.lesson,
                               s.lesson_rate, next(iter(found.values())).dtype, log)
    rep.bytes_after = model_bytes(model)
    rep.seconds = time.time() - t0
    return rep
