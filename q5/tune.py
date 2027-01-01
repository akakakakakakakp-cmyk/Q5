"""A short lesson after compressing: the compressed model imitates the original.

The bytes stay fixed. Only the few ordinary numbers around them learn: the
scale of every output (and its bias, if the layer has one), a gain for every
input, and the norms - about 1 % of the model. Nothing gets slower. The teacher
is the original model itself, so no labels are needed.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import layers, targets
from .budget import backward_works


class _Pupil(nn.Module):
    """Stand-in for a packed layer while it learns: fixed dense weight, trainable numbers around it."""

    def __init__(self, q: layers.QWeight, dtype):
        super().__init__()
        self.q = [q]                                                   # in a list: not a submodule
        self.w = q.dense(dtype)
        dev = self.w.device
        self.s = nn.Parameter(torch.ones(q.n, device=dev))
        self.d = nn.Parameter(torch.ones(q.k, device=dev))
        self.unit = float(q.scale.abs().mean()) * q.k ** 0.5            # typical size of an output for inputs of size 1
        self.b = None if q.shift is None else nn.Parameter(q.bias / self.unit)

    def write_back(self) -> layers.QWeight:
        q = self.q[0]
        o = slice(None) if q.order is None else q.order.long()
        with torch.no_grad():
            q.scale = (q.scale * self.s.data[o]).contiguous()
            q.signs = q.signs.float() * self.d.data
            if self.b is not None:
                q.shift = (self.b.data * self.unit)[o].contiguous()
            q._c = None
            if isinstance(q, layers.QConv):
                q._full = None
        return q


class PupilLinear(_Pupil):
    def forward(self, input):
        x, t = input, input.dtype
        y = F.linear(x * self.d.to(t), self.w.to(t)) * self.s.to(t)
        return y if self.b is None else y + (self.b * self.unit).to(t)


class PupilConv(_Pupil):
    def forward(self, input):
        x, q, t = input, self.q[0], input.dtype
        w = (self.w.reshape(q.n, -1) * self.s[:, None] * self.d[None]).reshape(q.shape).to(t)
        pad = q.padding
        if q.padding_mode != "zeros":
            x, pad = F.pad(x, q._rev, mode=q.padding_mode), 0
        f = {3: F.conv1d, 4: F.conv2d, 5: F.conv3d}[len(q.shape)]
        return f(x, w, None if self.b is None else (self.b * self.unit).to(t), q.stride, pad, q.dilation, q.groups)


NORMS = ("RMSNorm", "LayerNorm", "GroupNorm", "BatchNorm")


def tune(model: nn.Module, run: Callable[[nn.Module, int], float], n_samples: int, steps: int, lr: float = 1e-3,
         dtype=torch.float32, log: Callable[[str], None] = print, every: int = 16, skip: Sequence = ()) -> List[float]:
    """run(model, i): loss on sample i, with .backward() already done. skip: layers that stay as they are.
    Returns the losses."""
    qs = {n: m for n, m in model.named_modules() if type(m) in (layers.QLinear, layers.QConv) and not any(m is x for x in skip)}
    pupils: Dict[str, _Pupil] = {}
    flags = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in flags:
        p.requires_grad_(False)
    for n, q in qs.items():
        pupils[n] = (PupilConv if isinstance(q, layers.QConv) else PupilLinear)(q, dtype)
        targets.replace(model, n, pupils[n])
    gains, norms, seen = [], [], set()
    for p in pupils.values():
        gains += [p.s, p.d] + ([] if p.b is None else [p.b])
    for m in model.modules():
        if any(k in type(m).__name__ for k in NORMS):
            for p in m.parameters(recurse=False):
                if id(p) not in seen:
                    seen.add(id(p))
                    norms.append(p)
    master = [nn.Parameter(p.detach().float().clone()) for p in norms]
    for p in norms:
        p.requires_grad_(True)
    opt = torch.optim.Adam([{"params": gains}, {"params": master}], lr=lr, betas=(0.9, 0.99))
    losses, t0, careful = [], time.time(), False
    order = torch.Generator().manual_seed(0)
    queue: List[int] = []
    try:
        for step in range(steps):
            if not queue:
                queue = torch.randperm(n_samples, generator=order).tolist()
            f = min(1.0, (step + 1) / 8) * max(0.05, 1 - step / max(1, steps))     # warm-up, then linear decay
            for g in opt.param_groups:
                g["lr"] = lr * f
            i = queue.pop()
            try:
                with torch.enable_grad(), backward_works(model, careful):
                    losses.append(run(model, i))
            except torch.OutOfMemoryError:
                raise
            except RuntimeError as e:                                  # see backward_works
                if careful or losses:
                    raise
                careful = True
                try:
                    with torch.enable_grad(), backward_works(model, careful):
                        losses.append(run(model, i))
                except torch.OutOfMemoryError:
                    raise
                except RuntimeError:
                    log(f"  التعليم بالتقليد غير ممكن لهذه الشبكة ({str(e).splitlines()[0][:80]}): تخطّيناه، والضغط سليم")
                    break
            for p, m in zip(norms, master):
                if p.grad is not None:
                    m.grad = p.grad.float()
                    p.grad = None
            nn.utils.clip_grad_norm_(gains + master, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                for p, m in zip(norms, master):
                    p.copy_(m)
            if step % every == every - 1 or step + 1 == steps:
                w = losses[-every:]
                log(f"  التعليم بالتقليد: {step + 1}/{steps}، الفرق عن الأصل {sum(w) / len(w):.4f}  ({time.time() - t0:.0f} ثانية)")
    finally:
        for n, p in pupils.items():
            targets.replace(model, n, p.write_back())
        for p, r in flags:
            p.requires_grad_(r)
            p.grad = None
    return losses


def kl(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Mean difference between two answers (scores in the last dim)."""
    a = torch.log_softmax(teacher.float(), -1)
    return (a.exp() * (a - torch.log_softmax(student.float(), -1))).sum(-1).mean()


def lm_loss(ids: List[torch.Tensor], teacher: List[torch.Tensor], teacher_table: torch.Tensor,
            teacher_bias: Optional[torch.Tensor], head_weight: Callable[[], torch.Tensor],
            head_bias: Optional[torch.Tensor], piece: int = 128) -> Callable[[nn.Module, int], float]:
    """Imitation loss of a language model. The scores of all words take a lot of memory,
    so the output layer is handled in pieces with its own backward pass."""
    def run(model, i):
        h = model.base_model(ids[i], use_cache=False).last_hidden_state[0]
        W = head_weight()
        g = torch.zeros_like(h)
        total, n = 0.0, h.shape[0]
        for a in range(0, n, piece):
            x = h[a:a + piece].detach().requires_grad_(True)
            with torch.enable_grad():
                loss = kl(F.linear(x, W, head_bias), F.linear(teacher[i][a:a + piece].to(x.device), teacher_table,
                                                              teacher_bias)) * x.shape[0] / n
            g[a:a + piece] = torch.autograd.grad(loss, x)[0]
            total += float(loss)
        h.backward(g)
        return total
    return run


def output_loss(calls: List[Callable], teacher: List[torch.Tensor], first: Callable, classes: bool) \
        -> Callable[[nn.Module, int], float]:
    """Imitation loss of any other model: class probabilities, or plain values."""
    def run(model, i):
        y, t = first(calls[i](model)), teacher[i]
        loss = kl(y, t) if classes else F.mse_loss(y.float(), t.float()) / t.float().var().clamp_min(1e-12)
        loss.backward()
        return float(loss.detach())
    return run
