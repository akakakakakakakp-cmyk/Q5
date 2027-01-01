"""Example inputs without any recordings or photos.

voices     artificial speech: a throat (pulses with a wandering pitch), a mouth (three moving resonances), hissing
           and popping sounds, pauses and the noise of a room. Speech models hear words in it, so their own answers
           to it show which of their weights matter.
pictures   things of all sizes in front of each other, each with its own colour, shading and grain, on a cloudy
           background: the edges and the statistics of photographs, without their content. Much better than no
           examples, but not as good as real photos.
"""
from __future__ import annotations

import math
from typing import List

import torch
import torch.nn.functional as F

RATE = 16000
# the three resonances of the mouth for nine vowels, in Hz
VOWELS = torch.tensor([[280, 2250, 2900], [400, 2000, 2600], [550, 1800, 2500], [750, 1250, 2500], [600, 1000, 2500],
                       [450, 850, 2400], [320, 800, 2250], [500, 1500, 2500], [300, 1100, 2200.]])
# s, sh, f, kh: middle and width of the noise
HISS = torch.tensor([[5500, 1500], [3200, 1200], [2500, 3500], [1500, 800.]])


class _Dice:
    def __init__(self, seed: int):
        self.g = torch.Generator().manual_seed(seed)

    def real(self, a: float, b: float) -> float:
        return a + (b - a) * float(torch.rand((), generator=self.g))

    def pick(self, n: int) -> int:
        return int(torch.randint(0, n, (), generator=self.g))

    def normal(self, *size) -> torch.Tensor:
        return torch.randn(*size, generator=self.g)

    def uniform(self, *size) -> torch.Tensor:
        return torch.rand(*size, generator=self.g)


# ---------------------------------------------------------------------------
# sound
# ---------------------------------------------------------------------------
def voice(seconds: float, dice: _Dice, rate: int = RATE) -> torch.Tensor:
    hop, n = rate // 100, 512                                          # one step = 10 ms
    steps = int(seconds * 100)
    tone, hiss = torch.zeros(steps), torch.zeros(steps)                # how loud are the throat and the breath
    form, noise = VOWELS[7:8].repeat(steps, 1), HISS[:1].repeat(steps, 1)
    size, pitch = dice.real(0.88, 1.2), math.exp(dice.real(math.log(85), math.log(260)))    # man, woman, child
    now, t = VOWELS[dice.pick(9)], dice.pick(20)
    while t < steps:
        for _ in range(1 + dice.pick(9)):                              # syllables until the next pause
            kind, d = dice.pick(6), 4 + dice.pick(8)
            a = slice(t, t + d)
            if kind == 0:                                              # s, sh, f, kh
                hiss[a], noise[a] = dice.real(0.05, 0.35), HISS[dice.pick(4)]
            elif kind == 1:                                            # p, t, k: silence and a pop
                d = 7
                a = slice(t + 5, t + 7)
                hiss[a], noise[a] = dice.real(0.2, 0.8), HISS[dice.pick(4)] * dice.real(0.5, 1)
            elif kind == 2:                                            # m, n
                tone[a], form[a] = dice.real(0.1, 0.3), VOWELS[8] * torch.tensor([0.85, 1, 1])
            elif kind == 3:                                            # z, v
                tone[a], hiss[a], noise[a] = 0.15, dice.real(0.05, 0.2), HISS[dice.pick(4)]
            if kind < 4:
                t += d
            d, new = 6 + dice.pick(16), VOWELS[dice.pick(9)] * dice.real(0.93, 1.07)
            a = slice(t, t + d)
            w = (torch.arange(len(tone[a])) / 5).clamp(max=1)[:, None]
            form[a], tone[a], now = now * (1 - w) + new * w, dice.real(0.5, 1), new
            t += d
        t += dice.pick(4) and 5 + dice.pick(60)
    k = torch.arange(steps) / 100
    wave = lambda f, a: a * torch.sin(2 * math.pi * k * f + dice.real(0, 6.28))
    height = pitch * torch.exp(wave(dice.real(0.15, 0.5), 0.15) + wave(dice.real(0.8, 2), 0.06) - 0.02 * (k % 4))
    turns = torch.cumsum(height.repeat_interleave(hop).double() / rate, 0).floor()
    pulses = (turns.diff(prepend=torch.zeros(1).double()) > 0).float()
    win = torch.hann_window(n)
    spec = lambda x: torch.stft(x, n, hop, window=win, return_complex=True)[:, :steps]
    soft = lambda x: F.avg_pool1d(x[None], 3, 1, 1, count_include_pad=False)
    f = (torch.arange(n // 2 + 1) * rate / n)[:, None]
    mouth = 1 / (1 + (f / 300) ** 2) ** 0.55
    for i, width in enumerate((80.0, 110.0, 170.0)):
        c = (form[:, i] * size)[None]
        mouth = mouth * c * c / torch.sqrt((f * f - c * c) ** 2 + (width * f) ** 2)
    breath = torch.exp(-0.5 * ((f - noise[:, 0]) / noise[:, 1]) ** 2)
    both = spec(pulses) * mouth * soft(tone) + 0.02 * spec(dice.normal(len(pulses))) * breath * soft(hiss)
    out = torch.istft(F.pad(both, (0, 1)), n, hop, window=win, length=len(pulses))
    out = out / out.abs().max().clamp_min(1e-6)
    return dice.real(0.1, 0.8) * (out + 10 ** dice.real(-4.5, -2) * dice.normal(len(out)))


def voices(n: int, longest: float = 29.0, seed: int = 0, rate: int = RATE) -> List[torch.Tensor]:
    """n pieces of artificial speech of 4 to `longest` seconds, `rate` numbers per second."""
    dice = _Dice(seed)
    return [voice(dice.real(4, longest), dice, rate) for _ in range(n)]


# ---------------------------------------------------------------------------
# pictures
# ---------------------------------------------------------------------------
def clouds(n: int, size: int, dice: _Dice, slope: float) -> torch.Tensor:
    """[n, size, size] noise whose strength falls with 1 / frequency^slope; mean 0, spread 1."""
    f = torch.sqrt(torch.fft.fftfreq(size)[:, None] ** 2 + torch.fft.rfftfreq(size)[None] ** 2).clamp_min(1 / size)
    x = torch.fft.irfft2(torch.fft.rfft2(dice.normal(n, size, size)) * f ** -slope, s=(size, size))
    return (x - x.mean((1, 2), keepdim=True)) / x.std((1, 2), keepdim=True).clamp_min(1e-6)


def picture(size: int, dice: _Dice, grain: torch.Tensor) -> torch.Tensor:
    """[3, size, size], from 0 to 1."""
    line = torch.linspace(-1, 1, size)
    y, x = torch.meshgrid(line, line, indexing="ij")
    base = dice.uniform(5) * 0.9 + 0.05
    colours = (base[:, None] + (dice.uniform(5, 3) - 0.5) * dice.real(0.05, 0.9) * base[:, None].clamp(0.2)).clamp(0, 1)
    texture = lambda: grain[dice.pick(len(grain))].roll((dice.pick(size), dice.pick(size)), (0, 1))
    im = colours[0][:, None, None] + dice.real(0, 0.25) * (x * dice.real(-1, 1) + y * dice.real(-1, 1)) + dice.real(0, 0.25) * texture()
    im = im.clamp(0, 1)
    sun = dice.real(0, 2 * math.pi)
    count = 5 + int(150 * dice.real(0, 1) ** 2)
    for _ in range(count):
        r = min(1.2, 0.03 / max(1e-3, dice.real(0, 1)) ** 0.8) if count > 20 else dice.real(0.15, 0.9)    # few large, many small
        cx, cy, t = dice.real(-1.1, 1.1), dice.real(-1.1, 1.1), dice.real(0, 2 * math.pi)
        dx, dy = (x - cx) * math.cos(t) + (y - cy) * math.sin(t), (y - cy) * math.cos(t) - (x - cx) * math.sin(t)
        dy = dy * dice.real(1, 4)
        if dice.real(0, 1) < 0.6:                                      # a rounded thing
            angle = torch.atan2(dy, dx)
            edge = 1 + sum(dice.real(0, 0.35) / k * torch.cos(k * angle + dice.real(0, 6.28)) for k in range(1, 5))
            inside = dx * dx + dy * dy < (r * edge) ** 2
        else:
            inside = (dx.abs() < r) & (dy.abs() < r * dice.real(0.3, 1))
        if not bool(inside.any()):
            continue
        colour = (colours[dice.pick(5)] + (dice.uniform(3) - 0.5) * 0.15)[:, None, None]
        light = dice.real(0, 0.25) * ((x - cx) * math.cos(sun) + (y - cy) * math.sin(sun)) / max(r, 0.1)
        skin = dice.real(0, 0.3) ** 1.5 * texture()
        if dice.real(0, 1) < 0.2:                                      # stripes
            skin = skin + dice.real(0.05, 0.3) * torch.sign(torch.sin(dx * dice.real(10, 80)))
        im = torch.where(inside, (colour * (1 + light) + skin).clamp(0, 1), im)
    s = dice.real(0.3, 1.0)                                            # no lens is perfect
    k = torch.exp(-torch.arange(-2, 3).float() ** 2 / (2 * s * s))
    k = (k[:, None] * k / k.sum() ** 2).expand(3, 1, 5, 5)
    im = F.conv2d(F.pad(im[None], (2,) * 4, mode="replicate"), k, groups=3)[0]
    return (im + dice.real(0, 0.03) * dice.normal(*im.shape)).clamp(0, 1)


def pictures(n: int, size: int, channels: int = 3, seed: int = 0) -> torch.Tensor:
    """[n, channels, size, size], from 0 to 1."""
    dice = _Dice(seed)
    grain = torch.cat([clouds(8, size, dice, slope) for slope in (0.3, 0.7, 1.0, 1.4)])
    x = torch.stack([picture(size, dice, grain) for _ in range(n)])
    if channels == 3:
        return x
    return (x * torch.tensor([0.299, 0.587, 0.114])[:, None, None]).sum(1, keepdim=True).repeat(1, channels, 1, 1)
