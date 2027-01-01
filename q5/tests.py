"""Self-tests:  python الملف_التشغيلي.py test      (no internet, no GPU needed, about a minute)

Without a GPU the GPU reader runs in Triton's CPU interpreter: slow, but the
same kernel code. Its speed can only be measured on a real card (bench).
"""
from __future__ import annotations

import copy
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import budget, codec, engine, layers, native, rotation, store, targets, tune
from .engine import Packed, Settings
from .pipeline import Call, compress, first_tensor

PROJECT = Path(__file__).resolve().parent.parent
QUIET = lambda text: None


class Skip(Exception):
    pass


def close(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def random_packed(n: int, k: int, rates, seed: int = 0, bias: bool = True) -> Packed:
    g = torch.Generator().manual_seed(seed)
    kr = rotation.factor(k)[0]
    v = torch.tensor(rates, dtype=torch.uint8)[torch.randint(0, len(rates), (n,), generator=g)]
    parts = [(r, torch.randint(0, 256, (int((v == r).sum()), -(-kr // r)), dtype=torch.uint8, generator=g))
             for r in sorted(set(v.tolist()))]
    code = codec.Encoded(parts, torch.rand(n, generator=g) + 0.5, v)
    return Packed(code, rotation.random_signs(k, seed), torch.randn(n, generator=g) if bias else None, 0.0)


# ---------------------------------------------------------------------------
# the codec
# ---------------------------------------------------------------------------
def test_rotation_is_exact():
    for k in (16, 27, 96, 130, 896, 1000):
        s = rotation.random_signs(k, 1)
        x, w = torch.randn(5, k, dtype=torch.float64), torch.randn(7, k, dtype=torch.float64)
        assert close(rotation.unrotate(rotation.rotate(x, s), s), x) < 1e-6
        assert close(rotation.rotate(x, s) @ rotation.rotate(w, s).t(), x @ w.t()) < 1e-6


def test_error_of_every_precision():
    w = torch.randn(64, 960, generator=torch.Generator().manual_seed(0))
    last = 0.0
    for v in codec.RATES:
        e = codec.encode(w, None, v, beams=32)
        assert e.parts[0][1].shape == (64, 960 // v)                    # exactly 8 / v bits per weight
        d = codec.relative_error(w, e) ** 2
        assert last < d < codec.DISTORTION[v] * 1.15, (v, d)
        last = d


def test_search_uses_what_the_layer_receives():
    """Inputs that move together leave directions in which an error does not matter."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4000, 24, generator=g) @ torch.randn(24, 192, generator=g) + 0.1 * torch.randn(4000, 192, generator=g)
    w, H = torch.randn(32, 192, generator=g), x.t() @ x / 4000
    err = lambda e: float((((w - e.decode()) @ H) * (w - e.decode())).sum() / ((w @ H) * w).sum())
    blind, smart = err(codec.encode(w, None, 3, beams=8)), err(codec.encode(w, H, 3, beams=8))
    assert smart < blind * 0.6, (blind, smart)


def test_both_encoders_agree():
    if native.load("encoder") is None:
        raise Skip("لا يوجد مترجم C")
    from .encode_torch import encode_torch
    g = torch.Generator().manual_seed(0)
    for v in (2, 3, 5):
        k = 60 * v
        w, a = torch.randn(9, k, generator=g), torch.randn(2 * k, k, generator=g)
        U = codec.upper_factor(a.t() @ a / (2 * k), 0.01)
        c, t = codec.Encoder(U, k, v, 8)(w), encode_torch(w, U, v, 8)
        assert (c == t).float().mean() > 0.98, (v, (c == t).float().mean())


def test_healing_repairs_wrong_inputs():
    """The input of the layer was damaged by earlier layers: the new weight gives nearly the old output."""
    g = torch.Generator().manual_seed(0)
    xf = torch.randn(6000, 64, generator=g) @ torch.randn(64, 64, generator=g)
    xq = xf + 0.3 * torch.tanh(xf @ torch.randn(64, 64, generator=g) / 8) + 0.5
    w = torch.randn(32, 64, generator=g)
    out = {}
    for heal in (False, True):
        st = engine.Stats(64, "cpu")
        for a, b in zip(xq.split(500), xf.split(500)):
            st.add(a, b)
        p = engine.compress_matrix(w, None, st, Settings(v=2, heal=heal, bias=heal))
        out[heal] = close(xq @ p.weight().t() + (0 if p.bias is None else p.bias), xf @ w.t())
    assert out[True] < out[False] * 0.75, out


def test_repair_that_does_not_generalise_is_not_made():
    """Pure noise between the two streams: nothing can be learned from it, and nothing may be 'repaired'."""
    g = torch.Generator().manual_seed(0)
    st = engine.Stats(64, "cpu")
    for _ in range(8):
        x = torch.randn(16, 64, generator=g)
        st.add(x, x + torch.randn(16, 64, generator=g))
    w = torch.randn(32, 64, generator=g)
    H, D, _, _ = st.finish(True)
    step = engine.repair(w, H, D, st, True, 0.03)
    naive = engine._ridge(w @ D, H, 0.03)
    assert float(step.norm()) < 0.35 * float(naive.norm()), (float(step.norm()), float(naive.norm()))


# ---------------------------------------------------------------------------
# the readers
# ---------------------------------------------------------------------------
def test_useless_examples_do_no_harm():
    """A layer that always receives the same input, and one whose inputs contain broken numbers."""
    torch.manual_seed(0)
    W, x = torch.randn(96, 64), torch.randn(500, 64)
    one = torch.randn(64) * 100
    broken = x.clone()
    broken[3, 5] = float("nan")
    for data in (one.repeat(500, 1), broken):
        for bias in (None, torch.zeros(96)):
            st = engine.Stats(64, "cpu")
            st.add(data, data + 0.0)
            st.add(data, data + 0.0)
            pk = engine.compress_matrix(W, bias, st, Settings(bits=4, beams=2))
            assert pk.weight().isfinite().all() and (pk.bias is None or pk.bias.isfinite().all())
            assert float((pk.weight() - W).norm() / W.norm()) < 0.2


def test_cpu_reader():
    if layers.reader() is None:
        raise Skip("لا يوجد مترجم C: سيُستخدم مسار PyTorch")
    for n, k, rates, m in ((200, 96, (3,), 1), (333, 130, (2, 3, 4), 5), (64, 27, (1, 6), 20), (1000, 896, (1, 2, 3, 4, 5, 6), 3)):
        p = random_packed(n, k, rates)
        q = layers.QLinear(k, n).fill(p)
        w, x = p.weight(), torch.randn(m, k)
        assert close(q.dense(), w) < 1e-5
        rows = torch.randint(0, n, (11,))
        assert close(q.dense(rows=rows), w[rows]) < 1e-5
        right = x @ w.t() + p.bias
        assert close(q(x), right) < 0.03, (n, k, close(q(x), right))   # inputs are rounded to 8 bits
        assert close(q._matmul_decode(x), right) < 1e-5


GPU_CODE = """
import torch
from q5 import gpu, layers
from q5.tests import random_packed, close
assert gpu.interpret()
for n, k, rates, m in ((70, 48, (3,), 1), (130, 60, (2, 4), 2)):
    p = random_packed(n, k, rates); q = layers.QLinear(k, n).fill(p); x = torch.randn(m, k)
    d = close(gpu.matmul(q, x), x @ p.weight().t() + p.bias)
    assert d < 1e-4, d
print("OK")
"""


def test_gpu_reader():
    import importlib.util
    if importlib.util.find_spec("triton") is None:
        raise Skip("Triton غير مثبّت")
    r = subprocess.run([sys.executable, "-c", GPU_CODE], cwd=PROJECT, capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""))
    assert "OK" in r.stdout, r.stderr[-1500:]


# ---------------------------------------------------------------------------
# whole models
# ---------------------------------------------------------------------------
def shapes_data(n: int, seed: int, size: int = 16):
    """Noisy pictures of 6 simple shapes: enough to train a small network in seconds, without downloads."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 6, (n,), generator=g)
    a = torch.arange(size).float()
    cx, cy = (torch.randint(5, size - 5, (n, 1, 1), generator=g).float() for _ in range(2))
    dx, dy = a[None, None, :] - cx, a[None, :, None] - cy
    r = 3.0 + 1.5 * torch.rand(n, 1, 1, generator=g)
    d2 = dx * dx + dy * dy
    kinds = torch.stack([(d2 < r * r), (d2 < r * r) & (d2 > (r - 1.6) ** 2), (dx.abs() < r) & (dy.abs() < r),
                         (dx.abs() < 1) & (dy.abs() < r) | (dy.abs() < 1) & (dx.abs() < r),
                         (dx.abs() < 1) & (dy.abs() < r), (dy.abs() < 1) & (dx.abs() < r)], 1).float()
    x = kinds[torch.arange(n), y][:, None] * (0.6 + 0.4 * torch.rand(n, 1, 1, 1, generator=g))
    return (x + 0.35 * torch.randn(x.shape, generator=g)).repeat(1, 3, 1, 1), y


class Fractal(nn.Module):
    """AFNN-like: branches of different depth, merged by learned weights."""

    def __init__(self, c: int, depth: int):
        super().__init__()
        block = lambda: nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.short, self.deep = block(), Fractal(c, depth - 1) if depth else block()
        self.w = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        w = self.w.softmax(0)
        return self.short(x) * w[0] + self.deep(x) * w[1]


class Shared(nn.Module):
    """FAN-like: one convolution used three times; answers with a dictionary."""

    def __init__(self, c: int = 64):
        super().__init__()
        self.stem = nn.Conv2d(3, c, 3, stride=2, padding=1)
        self.core, self.norm = nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(4, c)
        self.head = nn.Linear(c * 16, 6)

    def forward(self, x):
        x = self.stem(x)
        for _ in range(3):
            x = x + F.gelu(self.core(self.norm(x)))
        return {"logits": self.head(F.adaptive_avg_pool2d(x, 4).flatten(1)), "steps": 3}


class SmallViT(nn.Module):
    def __init__(self, d: int = 64):
        super().__init__()
        self.patch = nn.Conv2d(3, d, 4, stride=4)
        self.pos = nn.Parameter(torch.randn(1, 16, d) * 0.02)
        self.blocks = nn.ModuleList([nn.ModuleDict(dict(n1=nn.LayerNorm(d), qkv=nn.Linear(d, 3 * d), out=nn.Linear(d, d),
                                                        n2=nn.LayerNorm(d), up=nn.Linear(d, 4 * d), down=nn.Linear(4 * d, d)))
                                     for _ in range(2)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 6)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        for b in self.blocks:
            q, k, v = b["qkv"](b["n1"](x)).reshape(x.shape[0], 16, 3, 4, -1).permute(2, 0, 3, 1, 4)
            x = x + b["out"](F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape))
            x = x + b["down"](F.gelu(b["up"](b["n2"](x))))
        return self.head(self.norm(x).mean(1))


class TorchTransformer(nn.Module):
    """Built from torch's own transformer layers; the picture is read line by line."""

    def __init__(self, d: int = 64):
        super().__init__()
        self.up, self.pos = nn.Linear(48, d), nn.Parameter(torch.randn(1, 16, d) * 0.02)
        self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 256, 0.0, batch_first=True), 2)
        self.head = nn.Linear(d, 6)

    def forward(self, x):
        return self.head(self.body(self.up(x.transpose(1, 2).flatten(2)) + self.pos).mean(1))


class Memory(nn.Module):
    """LSTM that reads the picture line by line."""

    def __init__(self, d: int = 96):
        super().__init__()
        self.lstm, self.head = nn.LSTM(48, d, batch_first=True, bidirectional=True), nn.Linear(2 * d, 6)

    def forward(self, x):
        return self.head(self.lstm(x.transpose(1, 2).flatten(2))[0].mean(1))


class Painter(nn.Module):
    """Makes pictures instead of answers (transposed convolutions)."""

    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Conv2d(3, 48, 3, 2, 1), nn.Conv2d(48, 64, 3, 2, 1)
        self.c, self.d = nn.ConvTranspose2d(64, 48, 4, 2, 1), nn.ConvTranspose2d(48, 3, 4, 2, 1)

    def forward(self, x):
        return self.d(F.relu(self.c(F.relu(self.b(F.relu(self.a(x)))))))


def small_networks() -> dict:
    c = 48
    conv = lambda a, b, s=1, g=1: nn.Sequential(nn.Conv2d(a, b, 3, stride=s, padding=1, groups=g, bias=False),
                                                nn.BatchNorm2d(b), nn.ReLU())
    return {
        "CNN عادية": nn.Sequential(conv(3, c), conv(c, c, 2), conv(c, 2 * c, 2, 2), nn.AdaptiveAvgPool2d(2), nn.Flatten(),
                                   nn.Linear(8 * c, 6)),
        "AFNN (كسرية)": nn.Sequential(conv(3, 32), Fractal(32, 2), conv(32, 64, 2), Fractal(64, 1), nn.AdaptiveAvgPool2d(2),
                                      nn.Flatten(), nn.Linear(256, 6)),
        "FAN (طبقة مشتركة)": Shared(),
        "ViT (محوّل صور)": SmallViT(),
        "MLP (شبكة عادية)": nn.Sequential(nn.Flatten(), nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                          nn.Linear(128, 6)),
        "Transformer (PyTorch)": TorchTransformer(),
        "LSTM (تسلسل)": Memory(),
    }


def train_small(model: nn.Module, steps: int, seed: int = 0) -> None:
    x, y = shapes_data(4096, 1)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-3, total_steps=steps)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(0, 4096, (64,), generator=g)
        opt.zero_grad()
        F.cross_entropy(first_tensor(model(x[i])), y[i]).backward()
        opt.step()
        plan.step()
    model.eval()


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    return float((torch.cat([first_tensor(model(b)) for b in x.split(256)]).argmax(1) == y).float().mean())


def test_every_kind_of_network():
    torch.manual_seed(0)
    x, y = shapes_data(1500, 2)
    data = list(shapes_data(512, 3)[0].split(64))
    for name, m in small_networks().items():
        torch.manual_seed(0)
        train_small(m, 90)
        a = accuracy(m, x, y)
        r = compress(m, data, Settings(bits=8 / 3, beams=4), log=QUIET)
        b = accuracy(m, x, y)
        assert a > 0.4, (name, "not trained", a)                       # guessing would give 0.17
        assert b > a - 0.05, (name, a, b)
        assert r.bytes_after < r.bytes_before / 5, (name, r.bytes_before, r.bytes_after)


def test_file_roundtrip():
    torch.manual_seed(0)
    make = lambda: nn.ModuleDict(dict(a=nn.Conv2d(3, 32, 3, padding=1, padding_mode="reflect"), n=nn.BatchNorm2d(32),
                                      g=nn.Conv2d(32, 64, 3, groups=2, bias=False), l=nn.Linear(64, 100)))
    run = lambda m, x: m["l"](m["g"](m["n"](m["a"](x)).relu()).mean((2, 3)))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = make()

        def forward(self, x):
            return run(self.m, x)

    net, x = Net().eval(), torch.randn(8, 3, 12, 12)
    r = compress(net, [torch.randn(8, 3, 12, 12) for _ in range(4)], Settings(bits=3, beams=2), log=QUIET)
    with tempfile.TemporaryDirectory() as d, torch.no_grad():
        y = net(x)
        n = store.save(net, Path(d) / "a.q5")
        other = store.load(Net(), Path(d) / "a.q5")
        assert close(other(x), y) < 1e-2, close(other(x), y)           # scales are stored with 16 bits
        assert n < r.bytes_after + 12000, (n, r.bytes_after)
        again = store.save(other, Path(d) / "b.q5")
        assert again == n


SCRIPT = """
import torch, torch.nn as nn
WIDTH = 96
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Block(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.a, self.b = nn.Linear(n, 2 * n), nn.Linear(2 * n, n)

    def forward(self, x):
        return x + self.b(torch.relu(self.a(x)))

class Net(nn.Module):
    def __init__(self, inputs=20, num_classes=1000):
        super().__init__()
        self.first, self.body = nn.Linear(inputs, WIDTH), nn.Sequential(Block(WIDTH), Block(WIDTH))
        self.last = nn.Linear(WIDTH, num_classes)

    def forward(self, x):
        return self.last(self.body(torch.relu(self.first(x))))

net = Net(num_classes=3).to(device)
for epoch in range(100):
    raise SystemExit("the script started to train")
"""


def test_your_own_files():
    """A training script, the file it saved and a table with inputs are enough: nothing else is asked, nothing is run."""
    from . import images, own
    with tempfile.TemporaryDirectory() as d:
        code, weights, table = (str(Path(d) / n) for n in ("train.py", "best.pt", "inputs.csv"))
        Path(code).write_text(SCRIPT, encoding="utf-8")
        torch.manual_seed(0)
        net, wish = own.user_code(code, True).Net(num_classes=3), torch.randn(20, 3)
        x = torch.randn(4000, 20)
        y = (x @ wish + (x[:, :3] * x[:, 3:6])).argmax(1)
        opt = torch.optim.AdamW(net.parameters(), 3e-3)
        for i in torch.randint(0, 4000, (200, 128)):
            opt.zero_grad()
            F.cross_entropy(net(x[i]), y[i]).backward()
            opt.step()
        torch.save({"epoch": 3, "model_state_dict": {f"module.{k}": v for k, v in net.state_dict().items()},
                    "optimizer_state_dict": opt.state_dict()}, weights)
        rows = [",".join(f"input {i}" for i in range(20))] + [",".join(f"{v:.5f}" for v in r) for r in x[:600].tolist()]
        Path(table).write_text("\n".join(rows), encoding="utf-8")
        r = images.compress_own(code=code, weights=weights, data=table, out=str(Path(d) / "a.q5"), log=QUIET)
        assert r["agreement"] > 0.95 and r["bytes_after"] < r["bytes_before"] / 4, r
        back = own.user_code(code, True).Net(num_classes=3)
        back.load_state_dict(store.unpack(Path(d) / "a.q5"))
        new = torch.randn(1000, 20)
        assert images.agreement(net.eval()(new), back.eval()(new)) > 0.93
        torch.save({"other.weight": torch.zeros(3, 3)}, weights)
        try:
            own.build(code=code, weights=weights)
            raise AssertionError("numbers of another network were accepted")
        except ValueError:
            pass


def test_unpacking_gives_an_ordinary_model():
    """The file as ordinary weights fits the unchanged design and gives the same answers."""
    pick = lambda name: lambda: small_networks()[name]
    for make, lesson in ((pick("CNN عادية"), 0), (pick("CNN عادية"), 8), (pick("AFNN (كسرية)"), 0), (Shared, 4), (Memory, 0),
                         (TorchTransformer, 0)):
        torch.manual_seed(0)
        net, x = make().eval(), shapes_data(32, 6)[0]
        compress(net, list(shapes_data(128, 3)[0].split(64)), Settings(bits=3, beams=1, lesson=lesson), log=QUIET)
        with tempfile.TemporaryDirectory() as d, torch.no_grad():
            store.save(net, Path(d) / "a.q5")
            plain = make().eval()
            plain.load_state_dict(store.unpack(Path(d) / "a.q5"))       # strict: nothing missing, nothing new
            packed = store.load(make(), Path(d) / "a.q5")
            for n, m in packed.named_modules():
                if isinstance(m, layers.QWeight):
                    assert torch.equal(m.weight, plain.get_submodule(n).weight), (make, n)
            a, b = first_tensor(plain(x)), first_tensor(packed(x))
            assert close(b, a) < 0.02, (make, close(b, a))              # only the rounding inside the fast reader


class Sneaky(nn.Module):
    """Its second half reads something the first half has put aside, not only what it is given."""

    class Half(nn.Module):
        def __init__(self, box, writes):
            super().__init__()
            self.a, self.b, self.box, self.writes = nn.Linear(64, 64), nn.Linear(64, 64), box, writes

        def forward(self, x):
            y = self.b(torch.tanh(self.a(x)))
            if self.writes:
                self.box["x"] = y * 3
                return x
            return x + y + self.box["x"]

    def __init__(self):
        super().__init__()
        box = {}
        self.one, self.two, self.three = Sneaky.Half(box, True), Sneaky.Half(box, False), Sneaky.Half(box, False)

    def forward(self, x):
        return self.three(self.two(self.one(x)))


def test_remembering_changes_nothing():
    """Parts in front of the layer being compressed are not computed again; the result must be the same,
    also for a network that hides something from this trick."""
    from . import pipeline
    plain = pipeline.watch
    nets = {"CNN": (small_networks()["CNN عادية"], list(shapes_data(128, 3)[0].split(32))),
            "sneaky": (Sneaky(), list(torch.randn(128, 64).split(32)))}
    for name, (m, data) in nets.items():
        out = []
        for remember in (True, False):
            c = copy.deepcopy(m).eval()
            pipeline.watch = plain if remember else (lambda b, call, names, mem=None, i=0, use=True: plain(b, call, names))
            try:
                compress(c, data, Settings(beams=1), log=QUIET)
            finally:
                pipeline.watch = plain
            with torch.no_grad():
                out.append(c(data[0]))
        assert close(*out) < 1e-5, (name, close(*out))


def test_layers_without_a_packed_twin():
    """LSTM, torch's attention and transposed convolutions: small in the file, ordinary in memory."""
    data = list(shapes_data(256, 3)[0].split(64))
    x = shapes_data(64, 4)[0]
    for make, few in ((TorchTransformer, 4), (Memory, 4), (Painter, 1)):
        torch.manual_seed(0)
        m = make().eval()
        with torch.no_grad(), tempfile.TemporaryDirectory() as d:
            right = m(x)
            r = compress(m, data, Settings(bits=4, beams=2), log=QUIET)
            y = m(x)
            assert close(y, right) < 0.25, (make.__name__, close(y, right))
            n = store.save(m, Path(d) / "a.q5")
            assert n < r.bytes_before / 5 + 8000, (make.__name__, r.bytes_before, n)
            other = store.load(make(), Path(d) / "a.q5")
            assert close(other(x), y) < 0.01, (make.__name__, close(other(x), y))
            assert len(other.__dict__["_q5_values"]) == few, list(other.__dict__["_q5_values"])
            assert store.save(other, Path(d) / "b.q5") == n


class OwnWay(nn.Conv2d):
    """Changes its weight before it uses it."""

    def forward(self, x):
        w = self.weight - self.weight.mean((1, 2, 3), keepdim=True)
        return self._conv_forward(x, 0.05 * w / w.std((1, 2, 3), keepdim=True), self.bias)


class Unusual(nn.Module):
    """One small network for every habit that has broken a compressor before."""

    def __init__(self, habit: str):
        super().__init__()
        self.habit = habit
        self.a, self.b, self.c = nn.Linear(64, 64), nn.Linear(64, 64), nn.Linear(64, 6)
        if habit == "one matrix in two layers":
            self.b.weight = self.a.weight
        if habit == "weight_norm":
            self.a = nn.utils.weight_norm(self.a)
        if habit == "own way":
            self.conv = OwnWay(3, 64, 3)
        if habit == "loose weight":
            self.w = nn.Parameter(torch.randn(64, 64) / 8)

    def forward(self, x):
        if self.habit == "own way":
            x = self.conv(x.reshape(-1, 3, 8, 8)).mean((2, 3))
        if self.habit == "no gradient":
            with torch.no_grad():
                return self.c(self.b(self.a(x).tanh()).tanh())
        if self.habit == "called by name":
            return {"answer": self.c(input=self.b(input=self.a(input=x).tanh()).tanh()), "other": None}
        x = self.a(x)
        if self.habit == "overwrites":
            y = self.b(x)
            x.mul_(0.5).add_(y)
            return self.c(x)
        if self.habit == "loose weight":
            x = x @ self.w
        return self.c(self.b(x.tanh()).tanh())


def test_unusual_networks():
    for habit in ("one matrix in two layers", "weight_norm", "own way", "loose weight", "no gradient", "called by name", "overwrites"):
        torch.manual_seed(0)
        net, data = Unusual(habit).eval(), lambda n: torch.randn(n, 192 if habit == "own way" else 64)
        x = data(64)
        with torch.no_grad():
            before = first_tensor(net(x))
        compress(net, [data(64) for _ in range(4)], Settings(bits=6, beams=2, lesson=4), log=QUIET)
        with tempfile.TemporaryDirectory() as d, torch.no_grad():
            store.save(net, Path(d) / "a.q5")
            packed = first_tensor(store.load(Unusual(habit), Path(d) / "a.q5")(x))
            plain = Unusual(habit).eval()
            plain.load_state_dict(store.unpack(Path(d) / "a.q5"))
            assert close(packed, before) < 0.15, (habit, close(packed, before))
            assert close(first_tensor(plain(x)), packed) < 0.03, (habit, close(first_tensor(plain(x)), packed))


def test_reading_weight_and_bias_directly():
    """Code that reads layer.weight / layer.bias itself must see the usual order."""
    p = random_packed(200, 96, (2, 3, 4))
    q, x = layers.QLinear(96, 200).fill(p), torch.randn(4, 96)
    assert close(q.bias, p.bias) < 1e-6
    assert close(F.linear(x, q.weight, q.bias), q._matmul_decode(x)) < 1e-5


def test_requested_size_is_met():
    torch.manual_seed(0)
    for bits in (1.6, 2.0, 8 / 3, 4.0):
        net = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 64))
        with torch.no_grad():
            net[0].weight[:64] *= 6                                    # some neurons matter much more
        r = compress(net, [torch.randn(64, 256) for _ in range(4)], Settings(bits=bits, beams=1), "values", log=QUIET)
        w = [l["shape"][0] * l["shape"][1] for l in r.layers]
        got = sum(l["bits"] * x for l, x in zip(r.layers, w)) / sum(w)
        assert abs(got - bits) < 0.12 * bits, (bits, got)
    v = net[0].rates().float()
    assert v[:64].mean() < v[64:].mean(), "the important neurons must get more bits"


def test_lesson_helps_and_is_stored_exactly():
    torch.manual_seed(0)
    net = small_networks()["CNN عادية"]
    train_small(net, 60)
    x = shapes_data(256, 5)[0]
    data = list(shapes_data(512, 3)[0].split(64))
    with torch.no_grad():
        right = net(x)
    dist = {}
    for steps in (0, 48):
        m = copy.deepcopy(net)
        r = compress(m, data, Settings(bits=2, beams=2, lesson=steps), log=QUIET)
        with torch.no_grad():
            dist[steps] = float(tune.kl(m(x), right))
        if steps:
            assert sum(r.lesson[-8:]) < sum(r.lesson[:8]) * 1.05, r.lesson
            with tempfile.TemporaryDirectory() as d, torch.no_grad():
                store.save(m, Path(d) / "a.q5")
                assert close(store.load(small_networks()["CNN عادية"], Path(d) / "a.q5")(x), m(x)) < 2e-3
    assert dist[48] < dist[0], dist


# ---------------------------------------------------------------------------
# chat models (tiny random ones)
# ---------------------------------------------------------------------------
def hugging_face():
    import importlib.util
    if importlib.util.find_spec("transformers") is None:
        raise Skip("transformers غير مثبّتة (تُثبَّت عند أول ضغط لنموذج جاهز)")
    import transformers
    transformers.utils.logging.set_verbosity_error()
    return transformers


def tiny_lm(kind: str, **extra):
    transformers = hugging_face()
    d = dict(vocab_size=400, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
             num_key_value_heads=2, max_position_embeddings=512, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    c = transformers.AutoConfig.for_model(kind, **{**d, **extra})
    torch.manual_seed(0)
    return transformers.AutoModelForCausalLM.from_config(c).float().eval()


def words(n: int, length: int = 80, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(3, 400, (1, length), generator=g) for _ in range(n)]


def test_importance_block_by_block():
    from . import lm
    for kind, tied in (("qwen2", True), ("llama", False)):
        m, ids = tiny_lm(kind, tie_word_embeddings=tied), words(3)
        prefix, blocks = lm.find_blocks(m)
        found = {f"{prefix}.{b}.{n}": targets.Target(n, x) for b, k in enumerate(blocks) for n, x in targets.find(k).items()}
        w = {n: (t.param, False) for n, t in found.items()}
        every = dict(w, **{lm.TABLE: (m.model.embed_tokens.weight, False)}, **({} if tied else {"head": (m.lm_head.weight, False)}))
        a = budget.sensitivity(m, [Call((x,), {"use_cache": False}) for x in ids], every, first_tensor, "classes")
        b = lm.sensitivity_by_blocks(m, prefix, blocks, ids, w, "cpu", together=2)
        assert set(a) == set(b) and max(close(b[n], a[n]) for n in a) < 1e-3, {n: close(b[n], a[n]) for n in a}


def test_little_memory():
    """A large model whose numbers stay on the disk in 16 bits, compressed in 32 bits block by block; and wide layers
    for whose statistics there is not enough memory."""
    from . import lm
    x, res = words(1, 60, 9)[0], {}
    with torch.no_grad():
        right = tiny_lm("qwen2", tie_word_embeddings=True)(x).logits
        for case in ("plain", "from the disk", "one picture", "no picture"):
            m = tiny_lm("qwen2", tie_word_embeddings=True)
            free, engine.free_memory = engine.free_memory, {"one picture": lambda d="cpu": 4.0 * 128 * 128 * 9,
                                                            "no picture": lambda d="cpu": 0.0}.get(case, engine.free_memory)
            try:
                if case == "from the disk":
                    m = m.to(torch.bfloat16)
                    lm.compress_lm(m, words(6), Settings(bits=6, beams=2), log=QUIET, work=torch.float32)
                    assert all(p.dtype == torch.float32 for p in m.parameters()), [n for n, p in m.named_parameters() if p.dtype != torch.float32]
                else:
                    lm.compress_lm(m, words(6), Settings(bits=6, beams=2), log=QUIET)
            finally:
                engine.free_memory = free
            res[case] = close(m(x).logits, right)
    assert res["plain"] < 0.15 and abs(res["from the disk"] - res["plain"]) < 0.03, res
    assert res["one picture"] < 2 * res["plain"] and res["no picture"] < 3 * res["plain"], res


def test_every_block_is_called_like_in_the_real_model():
    """Gemma mixes two kinds of attention and multiplies what it reads from its word table."""
    from . import lm
    sizes = dict(head_dim=32, sliding_window=16, query_pre_attn_scalar=32, num_hidden_layers=4)
    for kind, extra in (("gemma2", sizes), ("gemma3_text", dict(sizes, layer_types=["sliding_attention", "full_attention"] * 2)),
                        ("gemma", dict(head_dim=32)), ("gpt_neox", {}), ("mamba", dict(state_size=8))):
        m, x = tiny_lm(kind, **extra), words(1, 60, 9)[0]
        with torch.no_grad():
            before, want = m(x).logits, m.base_model(x, use_cache=False)[0]
            blocks = lm.find_blocks(m)[1]
            road = lm._Road(m, blocks, [x], "cpu")
            call = lm._first_block_inputs(m, blocks, [x])[0]
            for b, block in enumerate(blocks):
                call = lm._next(block, road.at(call, b))
            assert close(lm._final_norm(m)(call.args[0]), want) < 1e-5, kind
            lm.compress_lm(m, words(4), Settings(v=1, beams=1), log=QUIET)
            assert close(m(x).logits, before) < 0.06, (kind, close(m(x).logits, before))


def test_models_made_of_many_experts():
    """The library keeps all experts in one block of numbers: every expert must be packed, saved and unpacked right."""
    from . import experts, hf, lm
    for kind, extra in (("mixtral", dict(num_local_experts=3)), ("gpt_oss", dict(head_dim=32, num_local_experts=3, num_experts_per_tok=2)),
                        ("qwen3_moe", dict(head_dim=32, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=128))):
        m, x = tiny_lm(kind, **extra), words(1, 60, 9)[0]
        m.config.architectures = [type(m).__name__]
        with torch.no_grad():
            before = m(x).logits
            r = lm.compress_lm(m, words(6), Settings(v=1, beams=1), log=QUIET)
            y = m(x).logits
            assert close(y, before) < 0.06, (kind, close(y, before))
            assert r.bytes_after < 0.35 * r.bytes_before and experts.stacks(m), (kind, r.bytes_after, r.bytes_before)
            with tempfile.TemporaryDirectory() as d:
                hf.save_hf(m, None, d)
                y2 = hf.load_hf(d, "cpu")[0].float()(x).logits
                assert close(y2, y) < 0.03, (kind, close(y2, y))
                hf.unpack_hf(d, Path(d) / "full")
                full = type(m).from_pretrained(Path(d) / "full").float().eval()
                assert close(full(x).logits, y) < 0.06, (kind, close(full(x).logits, y))    # (rounded to 16 bits)


def test_models_that_listen():
    """Speech models are compressed with artificial speech: no recordings are needed."""
    from . import artificial, hf
    tf = hugging_face()
    a, b = artificial.voices(2, 6, seed=3), artificial.voices(2, 6, seed=3)
    assert all(torch.equal(x, y) and x.isfinite().all() and 4 * 16000 <= len(x) <= 6 * 16000 and 0.05 < x.abs().max() < 1 for x, y in zip(a, b))
    small = dict(d_model=64, encoder_layers=2, decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4,
                 encoder_ffn_dim=128, decoder_ffn_dim=128, vocab_size=300, max_target_positions=64, pad_token_id=0, bos_token_id=1,
                 eos_token_id=2, decoder_start_token_id=3, suppress_tokens=None, begin_suppress_tokens=None)
    waves = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, vocab_size=40, conv_dim=[32] * 7)
    for cls, config, ear in ((tf.WhisperForConditionalGeneration, tf.WhisperConfig(**small), tf.WhisperFeatureExtractor()),
                             (tf.Wav2Vec2ForCTC, tf.Wav2Vec2Config(**waves), tf.Wav2Vec2FeatureExtractor())):
        torch.manual_seed(0)
        m = cls(config).eval()
        with tempfile.TemporaryDirectory() as d:
            m.save_pretrained(Path(d) / "first")
            ear.save_pretrained(Path(d) / "first")
            info = hf.compress_hf(str(Path(d) / "first"), str(Path(d) / "small"), bits=6, examples=4, beams=2, device="cpu", log=QUIET)
            assert info["examples"] == 16 and info["bytes_after"] < info["bytes_before"] / 1.25, info
            packed, listener = hf.load_hf(Path(d) / "small", "cpu")
            x = dict(listener([v.numpy() for v in artificial.voices(1, 5)], sampling_rate=16000, return_tensors="pt"))
            if packed.config.is_encoder_decoder:
                x["decoder_input_ids"] = torch.tensor([[3, 7, 9]])
            with torch.no_grad():
                got = close(first_tensor(packed.float()(**x)), first_tensor(m(**x)))
            assert got < 0.25, (cls.__name__, got)


def test_models_that_paint():
    """A complete little Stable Diffusion (never trained): compressed, painted with, and turned back into an ordinary one."""
    import json

    from . import hf, painters
    from .bootstrap import has
    tf = hugging_face()
    if not has("diffusers"):
        raise Skip("diffusers غير مثبّتة (تُثبَّت عند أول ضغط لنموذج رسم)")
    import diffusers as D
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        letters = "abcdefghijklmnopqrstuvwxyz0123456789,.'-"
        table = [*letters, *(x + "</w>" for x in letters), "<|startoftext|>", "<|endoftext|>"]
        (d / "words").mkdir()
        (d / "words" / "vocab.json").write_text(json.dumps({x: i for i, x in enumerate(table)}), encoding="utf-8")
        (d / "words" / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        reader = tf.CLIPTextModel(tf.CLIPTextConfig(
            hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, vocab_size=len(table),
            max_position_embeddings=77, projection_dim=64, bos_token_id=len(table) - 2, eos_token_id=len(table) - 1, pad_token_id=1))
        painter = D.UNet2DConditionModel(
            sample_size=16, in_channels=4, out_channels=4, block_out_channels=(32, 64), layers_per_block=1, norm_num_groups=8,
            down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
            cross_attention_dim=64, attention_head_dim=4)
        vae = D.AutoencoderKL(block_out_channels=(32, 64), down_block_types=("DownEncoderBlock2D",) * 2, latent_channels=4,
                              up_block_types=("UpDecoderBlock2D",) * 2, norm_num_groups=8, sample_size=32)
        D.StableDiffusionPipeline(
            vae=vae, text_encoder=reader, tokenizer=tf.CLIPTokenizer.from_pretrained(d / "words", model_max_length=77), unet=painter,
            scheduler=D.DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False),
            safety_checker=None, feature_extractor=None, requires_safety_checker=False).save_pretrained(d / "first")
        info = hf.compress_hf(str(d / "first"), str(d / "small"), examples=32, beams=2, device="cpu", log=QUIET)
        assert info["bytes_after"] < info["bytes_before"] / 2 and info["difference"] < 0.1 and (d / "small" / "before_after.png").exists(), info
        hf.unpack_hf(d / "small", d / "full")
        pictures = []
        for pipe in (hf.load_hf(d / "small", "cpu")[0], D.DiffusionPipeline.from_pretrained(d / "full", torch_dtype=torch.float32)):
            pipe.set_progress_bar_config(disable=True)
            pictures.append(painters.paint(pipe, "a red car", 5, 4))
        assert painters.side_by_side(pictures[:1], pictures[1:], d / "x.png") < 0.01


def test_chat_engine():
    from . import fastchat, hf, lm
    kinds = (("qwen2", dict(tie_word_embeddings=True)), ("llama", dict(tie_word_embeddings=False)),
             ("mistral", dict(sliding_window=None)), ("qwen3", dict(head_dim=32)), ("gpt2", dict(n_embd=128, n_layer=2, n_head=4)))
    for kind, extra in kinds:
        m = tiny_lm(kind, **extra)
        lm.compress_lm(m, words(4), Settings(bits=4, beams=1, lesson=4), log=QUIET)
        x = words(1, 60, 9)[0]
        with torch.no_grad():
            y = m(x).logits[0]
            with tempfile.TemporaryDirectory() as d:                    # through the disk and back
                hf.save_hf(m, None, d)
                import transformers
                other = store.load(transformers.AutoModelForCausalLM.from_config(m.config), Path(d) / hf.FILE).eval()
                y2 = other.float()(x).logits[0]
                assert close(y2, y) < 0.02, kind
                hf.unpack_hf(d, Path(d) / "full")                       # an ordinary model again
                full = transformers.AutoModelForCausalLM.from_pretrained(Path(d) / "full").float().eval()
                assert close(full(x).logits[0], y2) < 0.02, (kind, close(full(x).logits[0], y2))
        if kind == "gpt2" or layers.reader() is None:
            continue
        chat = fastchat.FastChat(m)
        assert chat.difference(x[0].tolist()) < 0.06, (kind, chat.difference(x[0].tolist()))
        chat.reset()
        whole = torch.from_numpy(chat.feed(x[0].tolist(), every=True))
        chat.reset()
        chat.feed(x[0, :31].tolist())
        for i in range(31, 60):
            step = torch.from_numpy(chat.feed([int(x[0, i])]))
            assert close(step, whole[i]) < 1e-4, (kind, i)


def run_all() -> bool:
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    bad = 0
    t0 = time.time()
    for name, f in tests:
        t = time.time()
        try:
            f()
            print(f"  ✓ {name}  ({time.time() - t:.1f} ثانية)", flush=True)
        except Skip as why:
            print(f"  – {name}: تخطّيناه ({why})", flush=True)
        except Exception:
            bad += 1
            print(f"  ✗ {name}", flush=True)
            traceback.print_exc()
    print(f"\n{len(tests) - bad}/{len(tests)} نجحت في {time.time() - t0:.0f} ثانية")
    return bad == 0
