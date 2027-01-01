"""Language models (chat): compressed one block at a time.

Only one block needs a second copy in memory. The rest of the original can even
stay on the disk: its numbers are read when their block has its turn, so a model
that is larger than the memory of the computer can still be compressed. The word
table (embedding), which is often tied to the output layer, is packed too:
common words get more bits than rare ones.
"""
from __future__ import annotations

import copy
import time
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from . import experts, layers, rotation, targets, tune
from .budget import Budget, RowGradients, Share, frozen, row_power, unseen_words
from .pipeline import Call, Report, Stop, compress_block, first_tensor, model_bytes, to
from .engine import Packed, Settings, Stats, compress_matrix, stats_for
from .targets import Target

TABLE = "table"


def find_blocks(model: nn.Module) -> Tuple[str, nn.ModuleList]:
    """The repeated transformer blocks (model.layers, transformer.h, ...): the largest ModuleList."""
    best, most = None, -1
    for name, m in model.named_modules():
        if isinstance(m, nn.ModuleList) and len(m) > 1:
            n = sum(p.numel() for p in m.parameters())
            if n > most:
                best, most = (name, m), n
    if best is None:
        raise RuntimeError("لم أجد كتل المحوّل (transformer blocks) في هذا النموذج")
    return best


class _Catcher(nn.Module):
    """Stands in for the first block: records what it receives, then stops the forward pass."""

    def __init__(self, inner: nn.Module, store: List[Call]):
        super().__init__()
        self.inner, self.store = inner, store
        for a in ("attention_type", "layer_idx", "is_sliding"):
            if hasattr(inner, a):
                setattr(self, a, getattr(inner, a))

    def forward(self, *args, **kwargs):
        if not args:                                                   # hidden states passed by name
            args = (kwargs.pop("hidden_states"),)
        self.store.append(Call(args, kwargs))
        raise Stop


def _first_block_inputs(model: nn.Module, blocks: nn.ModuleList, ids: List[torch.Tensor]) -> List[Call]:
    store: List[Call] = []
    first = blocks[0]
    blocks[0] = _Catcher(first, store)
    try:
        for x in ids:
            try:
                model(x, use_cache=False)
            except Stop:
                pass
    finally:
        blocks[0] = first
    return store


class _Road:
    """What the blocks are called with, besides the hidden states. Most models give every block the same;
    models that mix two kinds of attention (Gemma 2 and 3, ...) do not, so there it is written down per block."""

    class Sign(nn.Module):
        """Stands in for a block: writes down how it is called and lets the hidden states pass."""

        def __init__(self, inner: nn.Module, seen: List[dict], wrap: bool):
            super().__init__()
            self.inner, self.seen, self.wrap = inner, seen, wrap
            for a in ("attention_type", "layer_idx", "is_sliding"):
                if hasattr(inner, a):
                    setattr(self, a, getattr(inner, a))

        def forward(self, *args, **kw):
            x = args[0] if args else kw.pop("hidden_states")
            self.seen.append(kw)
            return (x,) if self.wrap else x

    @torch.no_grad()
    def __init__(self, model: nn.Module, blocks: nn.ModuleList, ids: List[torch.Tensor], device: str, work=None):
        self.own: Dict[tuple, List[dict]] = {}
        first = _first_block_inputs(model, blocks, [ids[0][:1, :8]])[0]
        here = next(blocks[0].parameters()).device
        wrap = isinstance(blocks[0](*to(first.args, here), **to(first.kwargs, here)), (tuple, list))
        real = list(blocks)
        for x in ids:
            if tuple(x.shape) in self.own:
                continue
            seen: List[dict] = []
            try:
                for b, blk in enumerate(real):
                    blocks[b] = _Road.Sign(blk, seen, wrap)
                model(x, use_cache=False)
            finally:
                for b, blk in enumerate(real):
                    blocks[b] = blk
            same = all(kw.keys() == seen[0].keys() and all(_alike(v, seen[0][k]) for k, v in kw.items()) for kw in seen)
            if same or len(seen) != len(real):
                break                                                  # the usual case: nothing to remember
            self.own[tuple(x.shape)] = [to(kw, device, work) for kw in seen]

    def at(self, call: Call, b: int) -> Call:
        own = self.own.get(tuple(call.args[0].shape[:2]))
        return call if own is None else Call(call.args[:1], own[b])


def _alike(a, b) -> bool:
    if a is b:
        return True
    if torch.is_tensor(a) and torch.is_tensor(b):
        return a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_alike(x, y) for x, y in zip(a, b))
    return False if torch.is_tensor(a) or torch.is_tensor(b) else a == b


def _batches(ids: List[torch.Tensor], size: int) -> List[torch.Tensor]:
    """Neighbouring texts of the same length go through the model together."""
    out: List[torch.Tensor] = []
    for x in ids:
        if out and out[-1].shape[1] == x.shape[1] and out[-1].shape[0] < size:
            out[-1] = torch.cat((out[-1], x))
        else:
            out.append(x)
    return out


def _ready(module: nn.Module, device, dtype=None) -> nn.Module:
    """The module itself when it can compute as it is, else a copy on `device` (numbers of type `dtype`).
    The original is never moved: maybe its numbers are still on the disk."""
    p = next(module.parameters(), None)
    if p is None or (p.device.type == torch.device(device).type and dtype in (None, p.dtype)):
        return module
    return copy.deepcopy(module).to(device=device, dtype=dtype)


def _next(blk: nn.Module, call: Call) -> Call:
    y = blk(*call.args, **call.kwargs)
    return Call((y[0] if isinstance(y, (tuple, list)) else y,) + call.args[1:], call.kwargs)


def _last_states(model: nn.Module, blocks: nn.ModuleList, road: "_Road", calls: List[Call], device, work) -> List[torch.Tensor]:
    """What the output layer of the original model receives."""
    for b in range(len(blocks)):
        blk = _ready(blocks[b], device, work)
        calls = [_next(blk, road.at(c, b)) for c in calls]
    norm = _final_norm(model)
    norm = _ready(norm, device, work) if isinstance(norm, nn.Module) else norm
    return [norm(c.args[0]) for c in calls]


def head_and_table(model: nn.Module) -> Tuple[Optional[nn.Module], Optional[nn.Module], bool]:
    """(output layer, word table, do they share one matrix?)"""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    table = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if not isinstance(table, nn.Embedding) or table.weight.shape[1] < targets.MIN_K:
        table = None
    tied = head is not None and table is not None and head.weight is table.weight
    if tied and getattr(head, "bias", None) is not None:
        table = None                                                   # unusual: leave the pair alone
    return head, table, tied


def sensitivity_by_blocks(model: nn.Module, prefix: str, blocks: nn.ModuleList, ids: List[torch.Tensor],
                          weights: Dict[str, tuple], device: str, together: int = 4,
                          log: Optional[Callable[[str], None]] = None, work=None) -> Dict[str, torch.Tensor]:
    """budget.sensitivity for language models: only one block at a time has to be on `device`, so it also
    works for a model that is larger than the memory of the GPU. Adds TABLE (word table) and "head".
    work: compute with this type of numbers (None: the model's own)."""
    home = next(model.parameters()).device
    head, table, tied = head_and_table(model)
    names = [f"{prefix}.{b}." for b in range(len(blocks))]
    mine = [{n: w for n, w in weights.items() if n.startswith(name)} for name in names]
    watch = [RowGradients(w) for w in mine]
    norm = copy.deepcopy(_final_norm(model))
    norm = norm.to(device=device, dtype=work) if isinstance(norm, nn.Module) else norm
    W = to(head.weight.data, device, work)
    bias = None if getattr(head, "bias", None) is None else to(head.bias.data, device, work)
    gen = torch.Generator().manual_seed(0)
    rows = {n: torch.zeros(m.weight.shape[0], dtype=torch.float64) for n, m in ((TABLE, table), ("head", head)) if m is not None}
    answers = 0
    road = _Road(model, blocks, ids, device, work)
    with frozen(model):
        for a in range(0, len(ids), together):
            part = ids[a:a + together]
            calls = [Call(to(c.args, device, work), to(c.kwargs, device, work)) for c in _first_block_inputs(model, blocks, part)]
            inputs: List[Optional[List[torch.Tensor]]] = []
            for b in range(len(blocks)):                               # forward, remember what every block receives
                blk = _ready(blocks[b], device, work)
                inputs.append([c.args[0].to(home) for c in calls])
                calls = [_next(blk, road.at(c, b)) for c in calls]
            back, same = [], []
            for x, c in zip(part, calls):                              # the answers: closed form of the gradient
                h = c.args[0].detach().requires_grad_(True)
                with torch.enable_grad():
                    z = norm(h)
                y = z.detach()[0]
                e = torch.softmax(nn.functional.linear(y.to(W.dtype), W, bias).float(), -1)
                pick = torch.multinomial(e.cpu(), 1, generator=gen).to(e.device)
                e.scatter_add_(1, pick, torch.full_like(pick, -1, dtype=e.dtype))
                y = y.float()
                rows["head"] += (((y @ y.t()) @ e) * e).sum(0).double().cpu()
                words = x[0].unique()
                same.append((words, (e[:, words.to(e.device)].t() @ y).cpu() if tied else None))
                z.backward((e.to(W.dtype) @ W)[None].to(z.dtype))
                back.append(h.grad)
                answers += x.numel()
            for b in reversed(range(len(blocks))):                     # backward
                blk = _ready(blocks[b], device, work)
                watch[b].point_to({n: (blk.get_submodule(n[len(names[b]):]).weight, how) for n, (_, how) in mine[b].items()})
                with watch[b], torch.enable_grad():
                    for i, c in enumerate(calls):
                        h = inputs[b][i].to(device).detach().requires_grad_(True)
                        _next(blk, road.at(Call((h,) + c.args[1:], c.kwargs), b)).args[0].backward(back[i])
                        back[i] = h.grad
                watch[b].point_to(mine[b])
                if b:
                    inputs[b] = None
            if table is not None:
                for x, h, g, (words, other) in zip(part, inputs[0], back, same):
                    at = torch.searchsorted(words, x[0]).cpu()
                    e, h = table.weight.data[x[0]].float().cpu(), h[0].float().cpu()
                    f = (h * e).sum() / e.pow(2).sum().clamp_min(1e-30)  # some models multiply the table by a constant
                    G = torch.zeros(words.numel(), e.shape[1]).index_add_(0, at, g[0].float().cpu() * f)
                    r = G.pow(2).sum(1) + (0 if other is None else 2 * (G * other).sum(1))
                    rows["head" if tied else TABLE][words.cpu()] += r.double()
            if log:
                log(f"  قياس الأهمية: {min(len(ids), a + together)}/{len(ids)}")
    out: Dict[str, torch.Tensor] = {}
    for w in watch:
        out.update(w.damage(answers))
    if tied and table is not None:
        rows[TABLE] = rows.pop("head")
    for n, r in rows.items():
        out[n] = 0.5 * r / answers * row_power((head if n == "head" else table).weight)
    return out


@torch.no_grad()
def compress_lm(model: nn.Module, samples: List[torch.Tensor], settings: Optional[Settings] = None,
                counts: Optional[torch.Tensor] = None, device: Optional[str] = None,
                only: Optional[Callable[[int], bool]] = None, pack: bool = True, pack_table: bool = True,
                log: Callable[[str], None] = print, work: Optional[torch.dtype] = None) -> Report:
    """samples: token ids [1, length]. counts: how often every word occurs in a larger text.
    Compresses in place; pack=False keeps ordinary weights (for experiments).
    work: compute with this type of numbers, one block at a time; the rest of the model stays as it was loaded."""
    s = settings or Settings()
    t0 = time.time()
    model.eval()
    rep = Report(bytes_before=model_bytes(model))
    home = next(model.parameters()).device
    device = device or str(home)
    prefix, blocks = find_blocks(model)
    dtype = work or next(blocks.parameters()).dtype
    experts.split_checked(model, lambda m: first_tensor(m(samples[0][:, :32].to(home), use_cache=False)))
    head, table, tied = head_and_table(model)
    gain = _table_gain(table) if table is not None and pack_table else None
    if gain is None:                                                   # not wanted, or a table with rules of its own
        table = None
    ids = [x.to(home) for x in samples]
    n_tokens = sum(x.numel() for x in ids)
    every = {f"{prefix}.{b}.{n}": Target(f"{prefix}.{b}.{n}", m) for b, blk in enumerate(blocks)
             if only is None or only(b) for n, m in targets.find(blk).items()}
    inside = sum(p.numel() for p in blocks.parameters())
    if only is None and sum(t.n * t.k for t in every.values()) < 0.7 * inside:
        log("  ⚠ جزء كبير من أوزان هذا النموذج من نوع خاص لا نضغطه (مثل نماذج MoE): سيبقى كما هو، والملف سيكون أكبر من المتوقع")
    head_target = None
    if head is not None and not tied and only is None and targets.packable(head):
        head_target = Target("head", head)

    # 1. how much does every neuron and every word matter?
    budget = None
    if not s.v:
        watched = dict(every)
        if head_target is not None:
            watched["head"] = head_target
        some = [ids[i] for i in torch.linspace(0, len(ids) - 1, min(len(ids), s.probe)).round().long().tolist()]
        damage = sensitivity_by_blocks(model, prefix, blocks, some, {n: (t.param, t.transposed) for n, t in every.items()},
                                       device, log=log, work=work)
        shares = {n: Share(damage[n], rotation.factor(t.k)[0], t.kind, t.group) for n, t in watched.items()}
        if table is not None:
            damage[TABLE] = unseen_words(damage[TABLE], some, counts, row_power(table.weight))
            shares[TABLE] = Share(damage[TABLE], rotation.factor(table.weight.shape[1])[0], TABLE)
        budget = Budget(shares, s.bits, floor=s.floor)
        del watched, damage, shares
        log(f"  انتهى قياس الأهمية ({time.time() - t0:.0f} ثانية)")
    every = list(every)                                                # only the names: the numbers must be free to go
    rates = (lambda name: (lambda gain: budget.rates_for(name, gain))) if budget else (lambda name: None)

    lesson = s.lesson and pack and only is None and head is not None
    original = (head.weight.data.clone(), None if getattr(head, "bias", None) is None else head.bias.data.clone()) if lesson else None

    # 2. the word table
    groups = _batches(ids, 4)
    road = _Road(model, blocks, groups, device, work)
    start = lambda: [Call(to(c.args, device, work), to(c.kwargs, device, work)) for c in _first_block_inputs(model, blocks, groups)]
    calls_f = start()
    calls_q, table_pk = calls_f, None
    if table is not None:
        H = None
        if tied:                                                      # the same table also produces the answer
            st = stats_for(table.weight.shape[1], device, False) or Stats(table.weight.shape[1], "cpu", False, 1)
            for h in _last_states(model, blocks, road, calls_f, device, work):
                st.add(h)
            H = st.finish(False)[0].to(table.weight.device)
            H = H / H.diagonal().mean() + 0.3 * torch.eye(H.shape[0], device=H.device)
        own = copy.copy(s)
        own.beams = min(16, s.beams)
        if s.v:
            own.v = min(s.v, 2)
        table_pk = compress_matrix(table.weight.data, None, None, own, H=H, rates=rates(TABLE))
        rep.layers.append({"name": TABLE, "error": table_pk.error, "bits": table_pk.bits, "shape": list(table.weight.shape)})
        table.weight.data = table_pk.weight(table.weight.dtype)        # tied head: changed with it
        calls_q = start()
        log(f"  جدول الكلمات: {table_pk.bits:.2f} بت لكل رقم، خطأ {table_pk.error:.3f}  ({time.time() - t0:.0f} ثانية)")

    # 3. block after block
    for b, blk in enumerate(blocks):
        blk.to(device=device, dtype=work)
        calls_f, calls_q = [road.at(c, b) for c in calls_f], [road.at(c, b) for c in calls_q]
        name = f"{prefix}.{b}."
        found = [n[len(name):] for n in every if n.startswith(name)]
        fb = blk
        if found:
            fb = copy.deepcopy(blk)
            local = {n: Target(n, fb.get_submodule(n)) for n in found}
            own = copy.copy(s)
            own.seed = b                                              # one set of signs per block: shared lookup tables
            pks = compress_block(fb, blk, calls_f, calls_q, local, own, lambda n: rates(name + n), n_tokens)
            rep.layers += [{"name": name + n, "error": pk.error, "bits": pk.bits, "shape": [local[n].n, local[n].k]}
                           for n, pk in pks.items()]
        calls_f = [_next(fb, c) for c in calls_f]
        calls_q = [_next(blk, c) for c in calls_q]
        if found:
            drift = sum(((q.args[0] - f.args[0]).float().pow(2).sum() / f.args[0].float().pow(2).sum()).item()
                        for f, q in zip(calls_f, calls_q)) / len(calls_f)
            size = sum(p.n * p.signs.numel() for p in pks.values())
            log(f"  الكتلة {b + 1}/{len(blocks)}: {sum(p.bits * p.n * p.signs.numel() for p in pks.values()) / size:.2f} بت، "
                f"الانحراف المتراكم {drift ** 0.5:.3f}  ({time.time() - t0:.0f} ثانية)")
            if pack:
                for n, pk in pks.items():
                    targets.replace(blk, n, local[n].build(pk))
            del fb, local, pks

    norm = _final_norm(model)
    if isinstance(norm, nn.Module):
        norm.to(dtype=work)
        norm = copy.deepcopy(norm).to(device)
    teacher = [z.clone() for c in calls_f for z in norm(c.args[0])] if lesson else []

    # 4. the output layer
    if table_pk is not None and pack:
        install_table(model, table_pk, table, head if tied else None, dtype, gain)
    if head_target is not None:
        st = stats_for(head_target.k, device, s.heal) or Stats(head_target.k, "cpu", False, 1)
        for f, q in zip(calls_f, calls_q):
            st.add(norm(q.args[0]), norm(f.args[0]))
        pk = compress_matrix(head_target.weight().to(device), to(head_target.bias(), device), st, s, rates=rates("head"))
        rep.layers.append({"name": "head", "error": pk.error, "bits": pk.bits, "shape": [head_target.n, head_target.k]})
        if pack:
            targets.replace(model, next(n for n, m in model.named_modules() if m is head), head_target.build(pk))
        else:
            head.weight.data = pk.weight(head.weight.dtype)
    del calls_f, calls_q
    if lesson:
        model.to(device)
        W, bias = to(original[0], device), to(original[1], device)
        dense = model.get_output_embeddings().weight.to(dtype)         # the output layer itself stays as it is
        run = tune.lm_loss([x.to(device) for x in ids], teacher, W, bias, lambda: dense, bias)
        rep.lesson = tune.tune(model, run, len(ids), s.lesson, s.lesson_rate, dtype, log,
                               skip=(model.get_output_embeddings(),))
    rep.bytes_after = model_bytes(model)
    rep.seconds = time.time() - t0
    rep.damage = budget.damage if budget else None
    return rep


def _final_norm(model: nn.Module) -> Callable:
    base = model.base_model
    for n in ("norm", "ln_f", "final_layer_norm", "final_layernorm", "norm_f", "ln_out"):
        for m in (base, getattr(base, "decoder", None), getattr(base, "language_model", None), getattr(base, "text_model", None)):
            if m is not None and isinstance(getattr(m, n, None), nn.Module):
                return getattr(m, n)
    return lambda x: x


def _table_gain(table: nn.Embedding) -> Optional[float]:
    """The constant this table multiplies its rows by (usually 1); None if it does something else."""
    ids = torch.linspace(0, table.num_embeddings - 1, 64).round().long().to(table.weight.device)
    raw, out = table.weight.data[ids].float(), table(ids[None])[0].float()
    if raw.shape != out.shape:
        return None
    f = float((raw * out).sum() / raw.pow(2).sum().clamp_min(1e-30))
    if float((out - f * raw).norm()) > 1e-2 * float(out.norm()):
        return None
    return 1.0 if abs(f - 1) < 1e-2 else float(getattr(table, "embed_scale", f))


def install_table(model, pk: Packed, table: nn.Module, head: Optional[nn.Module], dtype, gain: float = 1.0) -> None:
    q = layers.QEmbedding(table.num_embeddings, table.embedding_dim, None, table.padding_idx, out_dtype=dtype, gain=gain).fill(pk)
    q.origin = {"kind": "embedding", "n": table.num_embeddings, "k": table.embedding_dim, "pad": table.padding_idx, "gain": gain}
    names = {id(m): n for n, m in model.named_modules()}
    targets.replace(model, names[id(table)], q)
    if head is not None:
        targets.replace(model, names[id(head)], layers.TiedHead(q))
