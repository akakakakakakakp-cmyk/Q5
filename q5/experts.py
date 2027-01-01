"""Models made of many experts (Mixtral, Qwen MoE, gpt-oss, OLMoE ...): every word is answered by a few small
networks chosen out of many.

The transformers library keeps the matrices of all experts of a layer in one block of numbers
[experts, rows, columns] and picks one of them with `self.down_proj[i]`. `split` replaces this block by a list of
ordinary linear layers that still answers to `[i]`: what comes back can be used like a matrix, but multiplying with
it calls the layer. The model's own code stays as it is, and everything that works for linear layers (hooks,
packing, the fast reader, the file) works for the experts too.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_TIMES = {torch.matmul, torch.mm, torch.Tensor.matmul, torch.Tensor.mm, torch.Tensor.__matmul__}


class Expert:
    """What `stack[i]` gives: takes the place of a matrix in F.linear(x, matrix) and in x @ matrix."""

    def __init__(self, layer: nn.Module):
        self.layer = layer

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if func is F.linear and len(args) >= 2 and isinstance(args[1], cls):
            bias = args[2] if len(args) > 2 else kw.get("bias")
            y = args[1].layer(args[0])
            return y if bias is None else y + bias
        if func in _TIMES and len(args) == 2 and isinstance(args[1], cls):
            return args[1].layer(args[0])
        raise TypeError(f"an expert's matrix cannot be used in {getattr(func, '__name__', func)}")

    def to(self, *a, **kw) -> "Expert":
        return self

    float = to


class Stack(nn.Module):
    """The same matrix of all experts, one linear layer each."""

    def __init__(self, w: torch.Tensor, turned: bool):
        super().__init__()
        self.turned, self.size, self._kind = turned, tuple(w.shape), w.dtype
        for i, m in enumerate(w.detach()):                             # (views: no second copy of the numbers)
            m = m.t() if turned else m
            layer = nn.Linear(m.shape[1], m.shape[0], bias=False, device="meta")
            layer.weight = nn.Parameter(m, requires_grad=False)
            self.add_module(str(i), layer)

    def __getitem__(self, i) -> Expert:
        return Expert(self._modules[str(int(i))])

    def __len__(self) -> int:
        return len(self._modules)

    shape = property(lambda self: torch.Size(self.size))
    dtype = property(lambda self: self._kind)
    device = property(lambda self: next(iter(self._modules.values())).weight.device)


def _blocks_of_numbers(model: nn.Module) -> List[Tuple[nn.Module, str]]:
    return [(m, leaf) for m in model.modules() if "expert" in type(m).__name__.lower() and not isinstance(m, Stack)
            for leaf, p in m._parameters.items() if p is not None and p.dim() == 3 and p.shape[0] > 1]


def split(model: nn.Module) -> List[tuple]:
    """Returns what `join` needs to undo it (empty: this model has no such experts)."""
    done = []
    for m, leaf in _blocks_of_numbers(model):
        p = m._parameters.pop(leaf)
        m.add_module(leaf, Stack(p, bool(getattr(m, "is_transposed", False))))
        done.append((m, leaf, p))
    if done and hasattr(model, "set_experts_implementation"):          # the plain loop over the experts, not one big operation
        try:
            model.set_experts_implementation("eager")
        except Exception:
            pass
    return done


def join(done: List[tuple]) -> None:
    for m, leaf, p in done:
        del m._modules[leaf]
        m._parameters[leaf] = p


@torch.no_grad()
def split_checked(model: nn.Module, run) -> bool:
    """split, but only if the model still gives the same answer. run(model) -> tensor."""
    if not _blocks_of_numbers(model):
        return any(isinstance(m, Stack) for m in model.modules())
    before = run(model).float()
    done = split(model)
    try:
        after = run(model).float()
        good = after.shape == before.shape and float((after - before).norm()) <= 0.02 * float(before.norm())
    except Exception:                                                  # this model uses the block in another way
        good = False
    if not good:
        join(done)
    return good


def stacks(model: nn.Module) -> Dict[str, dict]:
    """For the file: name -> how to put the block of numbers together again."""
    return {n: {"n": len(m), "turned": m.turned} for n, m in model.named_modules() if isinstance(m, Stack)}


def fuse(state: Dict[str, torch.Tensor], known: Dict[str, dict]) -> None:
    """The matrices of all experts in one block of numbers again (in a state_dict)."""
    for name, d in known.items():
        parts = [state.pop(f"{name}.{i}.weight") for i in range(d["n"])]
        state[name] = torch.stack([p.t() if d["turned"] else p for p in parts])
