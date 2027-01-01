"""Who gets how many bits.

Not every neuron matters equally for the final answer. With a fixed total size,
the smallest damage is reached when every byte buys the same improvement
everywhere (reverse water-filling). So:

1. `sensitivity`: run the original model on example data, draw answers from its
   own predictions and look at the gradient of every weight. The mean squared
   gradient of a row says how much the answers move when that row is a little
   wrong (Fisher information): expected damage = 1/2 * |grad|^2 * error^2.
   Works for every kind of layer, also when it is used several times.
2. `Budget`: hands out rates (weights per byte) to groups of rows of the whole
   model so that the total has the wanted size.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from . import codec


def draw_answer(out: torch.Tensor, kind: str, gen: torch.Generator) -> Tuple[torch.Tensor, int]:
    """(a scalar whose gradient is a random draw of the score, number of answers).

    kind "classes": the output is a probability distribution (dim 1 of images, else the last dim);
    "values": any other output (its own spread is the yardstick)."""
    out = out.float()
    if kind == "auto":
        kind = "classes" if out.dim() == 2 and out.shape[1] > 1 else "values"
    if kind == "classes":
        p = out if out.dim() <= 3 else out.movedim(1, -1)
        p = p.reshape(-1, p.shape[-1])
        with torch.no_grad():
            y = torch.multinomial(torch.softmax(p, -1).cpu(), 1, generator=gen)[:, 0].to(p.device)
        return nn.functional.cross_entropy(p, y, reduction="sum"), p.shape[0]
    r = torch.randn(out.shape, generator=gen).to(out.device)
    return (out * r).sum() / out.detach().std().clamp_min(1e-6), out.shape[0]


def as_rows(w: torch.Tensor, how) -> torch.Tensor:
    """[N, K]. how: True = the rows are columns, False = first dimension, a number = that many rows."""
    return w.t() if how is True else w.reshape(w.shape[0] if how is False else how, -1)


class RowGradients:
    """While active, every backward pass adds |gradient|^2 of every row of the given weights to `total`.
    weights: name -> (parameter, how it is cut into rows: see as_rows)"""

    def __init__(self, weights: Dict[str, Tuple[nn.Parameter, object]]):
        self.weights = weights
        self.total: Dict[str, torch.Tensor] = {}
        self.names: Dict[int, List[str]] = {}                          # one parameter can serve several layers
        for n, (p, _) in weights.items():
            self.names.setdefault(id(p), []).append(n)
        self.hooks: list = []

    def point_to(self, weights: Dict[str, Tuple[nn.Parameter, object]]) -> None:
        """Go on with copies of the same weights."""
        self.weights = weights

    def __enter__(self) -> "RowGradients":
        for names in self.names.values():
            p = self.weights[names[0]][0]
            p.requires_grad_(True)
            self.hooks.append(p.register_post_accumulate_grad_hook(lambda p, n=names[0]: self._ready(n, p)))
        return self

    def __exit__(self, *exc) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks = []
        for names in self.names.values():
            p = self.weights[names[0]][0]
            p.requires_grad_(False)
            p.grad = None

    def _ready(self, n: str, p: torch.Tensor) -> None:
        g = p.grad.detach().float()
        p.grad = None                                                  # never keep more than one gradient around
        r = as_rows(g, self.weights[n][1]).pow(2).sum(1).double().cpu()
        self.total[n] = self.total[n] + r if n in self.total else r

    @torch.no_grad()
    def damage(self, answers: int) -> Dict[str, torch.Tensor]:
        """Expected damage of every row, per answer, when the row has a relative squared error of 1."""
        out = {}
        for names in self.names.values():
            if names[0] in self.total:
                p, how = self.weights[names[0]]
                d = 0.5 * self.total[names[0]] / max(1, answers) * row_power(p, how)
                out.update({n: d for n in names})
        return out


def row_power(p: torch.Tensor, how=False) -> torch.Tensor:
    """Mean square of every row."""
    return torch.cat([x.float().pow(2).mean(1).double().cpu() for x in as_rows(p.detach(), how).split(16384)])


class frozen:
    """No gradients for any parameter of the model inside this block; restores the old flags."""

    def __init__(self, model: nn.Module):
        self.flags = [(p, p.requires_grad) for p in model.parameters()]

    def __enter__(self):
        for p, _ in self.flags:
            p.requires_grad_(False)

    def __exit__(self, *exc):
        for p, r in self.flags:
            p.requires_grad_(r)
            p.grad = None


@contextlib.contextmanager
def backward_works(model: nn.Module, careful: bool = False):
    """The fast LSTM / GRU of the graphics card refuses to compute gradients outside of training: use the other one.
    careful: also for networks that overwrite numbers which the gradient needs later (copies are kept; slower)."""
    with contextlib.ExitStack() as use:
        if any(isinstance(m, nn.RNNBase) for m in model.modules()):
            use.enter_context(torch.backends.cudnn.flags(enabled=False))
        if careful:
            use.enter_context(torch.autograd.graph.allow_mutation_on_saved_tensors())
        yield


def sensitivity(model: nn.Module, calls: Iterable[Callable], weights: Dict[str, Tuple[nn.Parameter, object]],
                answer_of: Callable, kind: str = "auto", draws: int = 1,
                log: Optional[Callable[[str], None]] = None) -> Dict[str, torch.Tensor]:
    """Any model that fits in memory. weights: see RowGradients. Returns name -> expected damage of every row
    (empty when the model does not let gradients through)."""
    calls = list(calls)
    try:
        return _sensitivity(model, calls, weights, answer_of, kind, draws, log)
    except torch.OutOfMemoryError:
        raise
    except RuntimeError:
        pass
    try:
        return _sensitivity(model, calls, weights, answer_of, kind, draws, log, careful=True)
    except torch.OutOfMemoryError:
        raise
    except RuntimeError as e:
        if log:
            log(f"  ⚠ لا يمكن قياس أهمية الأوزان في هذه الشبكة ({str(e).splitlines()[0][:80]}): كل طبقة تأخذ نفس الحجم")
        return {}


def _sensitivity(model, calls, weights, answer_of, kind, draws, log, careful: bool = False) -> Dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    answers = 0
    with frozen(model), backward_works(model, careful), RowGradients(weights) as rows, torch.enable_grad():
        for i, c in enumerate(calls):
            y = answer_of(c(model))
            if not y.requires_grad:
                continue
            for d in range(draws):
                loss, m = draw_answer(y, kind, gen)
                loss.backward(retain_graph=d + 1 < draws)
                answers += m
            if log and (i % 8 == 7 or i + 1 == len(calls)):
                log(f"  قياس الأهمية: {i + 1}/{len(calls)}")
    return rows.damage(answers)


def unseen_words(damage: torch.Tensor, ids: Sequence[torch.Tensor], counts: Optional[torch.Tensor], power: torch.Tensor) -> torch.Tensor:
    """damage: what the examples say about every row of a word table. They contain only a few thousand different
    words. All others get the average importance of one occurrence, times how often they are expected to occur.
    That is estimated from a larger text (counts), and (one fifth) from the number of the word itself: dictionaries
    are built by adding the most common pieces first, so a small number means a common word - also in program code
    or in languages that the text does not contain."""
    n = damage.numel()
    seen = torch.bincount(torch.cat([x.reshape(-1) for x in ids]).cpu(), minlength=n).double()[:n]
    often = seen if counts is None else counts.double()[:n]
    often = nn.functional.pad(often, (0, n - often.numel()))
    rank = 1 / (torch.arange(n, dtype=torch.float64) + 10)
    share = 0.8 * often / often.sum().clamp_min(1) + 0.2 * rank / rank.sum()
    here = seen > 0
    one = damage[here].sum() / (seen * power)[here].sum().clamp_min(1e-30) * seen.sum()    # per occurrence and unit of size
    return torch.maximum(damage, one * share * power)


@dataclass
class Share:
    cost: torch.Tensor       # [N] expected damage of every row (see sensitivity)
    k: int                   # inputs per row (after padding for the rotation)
    kind: str                # layers of the same kind behave alike
    group: int = codec.GROUP


class Budget:
    """Total size -> rate of every group of rows, layer by layer.

    How much the encoder can hide of the error (the `gain` of a layer) is only known
    when its turn comes; until then the average of similar layers is assumed, and the
    price of a byte is corrected as the work goes on.
    """

    def __init__(self, shares: Dict[str, Share], bits: float, rates: Sequence[int] = (1, 2, 3, 4, 5, 6),
                 floor: float = 0.05, first_guess: float = 0.3):
        self.rates, self.left, self.guess = tuple(sorted(rates)), {}, first_guess
        self.seen: Dict[str, List[float]] = {}
        self.k = {n: s.k for n, s in shares.items()}
        self.kind = {n: s.kind for n, s in shares.items()}
        self.group = {n: s.group for n, s in shares.items()}
        self.cost: Dict[str, torch.Tensor] = {}
        weights = 0
        for n, s in shares.items():
            c = s.cost.double()
            self.cost[n] = c + floor * c.mean().clamp_min(1e-30)       # data never shows everything: nobody gets nothing
            self.left[n] = self._groups(n, self.cost[n])[1]
            weights += c.numel() * s.k
        self.bytes = weights * bits / 8
        self.used = 0.0
        self.damage = 0.0
        self.price = 0.0

    def _groups(self, name: str, cost: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        g = self.group[name]
        order = cost.argsort(descending=True)
        c = cost[order]
        return order, torch.nn.functional.pad(c, (0, -c.numel() % g)).reshape(-1, g).sum(1)

    def _gain(self, kind: str) -> float:
        s = self.seen.get(kind)
        if s:
            return sum(s) / len(s)
        every = [x for v in self.seen.values() for x in v]
        return sum(every) / len(every) if every else self.guess

    def rates_for(self, name: str, gain: float) -> torch.Tensor:
        """Rate of every row of this layer (uint8 [N])."""
        self.seen.setdefault(self.kind[name], []).append(gain)
        cost, size = [], []
        for n, c in self.left.items():
            f = gain if n == name else self._gain(self.kind[n])
            cost.append(c * f)
            size.append(torch.full_like(c, self.k[n] * self.group[n] / codec.GROUP))
        self.price = codec.solve_price(torch.cat(cost), torch.cat(size), self.bytes - self.used, self.rates)
        order, c = self._groups(name, self.cost[name])
        r = codec.pick_rates(c * gain, self.k[name] * self.group[name] / codec.GROUP, self.price, self.rates)
        v = torch.empty(order.numel(), dtype=torch.uint8)
        v[order] = r.repeat_interleave(self.group[name])[:order.numel()].to(torch.uint8)
        del self.left[name]
        self.used += float((self.k[name] / v.double()).sum())
        self.damage += float((self.cost[name] * gain * torch.tensor([0.0] + [codec.DISTORTION[i] for i in range(1, 7)],
                                                                    dtype=torch.float64)[v.long()]).sum())
        return v
