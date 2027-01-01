"""Image networks, and any other network of your own (CNN, ViT, AFNN, FAN ...).

    compress_afnn("AFNN0.py", "best.pt", images="my_photos", out="afnn.q5")
    compress_fan("FAN", "runs/fan/model.pt", images="my_photos", out="fan.q5")
    compress_own(code="net.py", weights="best.pt", images="my_photos", out="net.q5")
    compress_own(code="net.py", weights="best.pt", data="inputs.npy", out="net.q5")          not a picture network
    compress_own("torchvision.models.resnet18(weights='DEFAULT')", images="my_photos", out="resnet18.q5")

A few hundred pictures (or other inputs) of the kind the network will see are enough; no labels are needed.
"""
from __future__ import annotations

import json
import random
import time
import types
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from . import store
from .engine import Settings, careful
from .own import build, picture_shape, read_data, user_code
from .pipeline import compress, first_tensor

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
ENDINGS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}
HUB = {"photos": ("frgfm/imagenette", "160px/validation-00000-of-00001.parquet", "image"),        # 3925 photos, 31 MB
       "cifar10": ("uoft-cs/cifar10", "plain_text/test-00000-of-00001.parquet", "img"),
       "mnist": ("ylecun/mnist", "mnist/test-00000-of-00001.parquet", "image")}


def find_pictures(source: str, n: int, seed: int = 0) -> list:
    """Up to n pictures (file names or open files), in random order, from a folder (searched completely) or from
    "photos" / "cifar10" / "mnist"."""
    rng = random.Random(seed)
    if source in HUB:
        import io

        from .bootstrap import ensure_extra
        ensure_extra(["huggingface_hub", "pyarrow"], ["huggingface_hub", "pyarrow"])
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
        repo, file, column = HUB[source]
        rows = pq.read_table(hf_hub_download(repo, file, repo_type="dataset"), columns=[column]).column(column)
        return [io.BytesIO(rows[i].as_py()["bytes"]) for i in rng.sample(range(len(rows)), min(n, len(rows)))]
    files = sorted(p for p in Path(source).rglob("*") if p.suffix.lower() in ENDINGS)
    if not files:
        raise FileNotFoundError(f"لا توجد صور في {source}")
    return rng.sample(files, min(n, len(files)))


def some_pictures(source: Optional[str], n: int, size: int, log: Callable[[str], None]) -> Tuple[list, bool]:
    """(pictures, are they real?) from `source`. When the user has none: a small public collection, and without internet
    artificial ones."""
    if source:
        return find_pictures(source, n), True
    log("   لم تحدد صوراً، فسنستعمل صوراً عامة. الأحسن دائماً صور من النوع الذي سيراه النموذج:  --images مجلد_الصور")
    try:
        return find_pictures("photos" if size > 64 else "cifar10", n), True
    except Exception as e:
        log(f"   تعذّر تنزيلها ({type(e).__name__}): نرسم صوراً صناعية. النتيجة أضعف من الصور الحقيقية")
    from PIL import Image

    from .artificial import pictures as draw
    x = (draw(min(n, 320), size) * 255).byte().permute(0, 2, 3, 1).numpy()
    return [Image.fromarray(p) for p in x], False


def open_picture(item, mode: str = "RGB"):
    """item: a file name, an open file or a picture."""
    from PIL import Image
    return (item if isinstance(item, Image.Image) else Image.open(item)).convert(mode)


def pictures(items: list, size: int = 224, channels: int = 3, mean: Sequence[float] = (0.0,), std: Sequence[float] = (1.0,),
             n: Optional[int] = None, seed: int = 0) -> torch.Tensor:
    """[n, channels, size, size]: the middle of every picture; when there are fewer pictures than n, other cut-outs
    and mirror images of them are added."""
    import numpy as np
    from PIL import Image
    rng = random.Random(seed)
    n, good = n or len(items), list(items)
    out = torch.empty(n, channels, size, size)
    for i in range(n):
        im = None
        while im is None:
            if not good:
                raise ValueError("لم أستطع قراءة أي صورة من هذه الصور")
            try:
                im = open_picture(good[i % len(good)], "L" if channels == 1 else "RGB")
            except (OSError, ValueError, SyntaxError):                 # a damaged file: go on without it
                good.pop(i % len(good))
        w, h = im.size
        if i < len(good):
            side = min(w, h)
            a, b = (w - side) // 2, (h - side) // 2
        else:
            side = max(1, round(min(w, h) * rng.uniform(0.6, 1.0)))
            a, b = rng.randint(0, w - side), rng.randint(0, h - side)
            if rng.random() < 0.5:
                im, a = im.transpose(Image.FLIP_LEFT_RIGHT), w - side - a
        im = im.resize((size, size), Image.BILINEAR, box=(a, b, a + side, b + side))
        x = torch.from_numpy(np.asarray(im, np.float32).copy()) / 255
        out[i] = x[None] if channels == 1 else x.permute(2, 0, 1)
    m, s = (torch.tensor(list(v) * (channels if len(v) == 1 else 1)).view(1, -1, 1, 1) for v in (mean, std))
    return (out - m) / s


@torch.no_grad()
def answers(model: nn.Module, x: torch.Tensor, batch: int = 64) -> torch.Tensor:
    dev = next(model.parameters(), torch.empty(0)).device
    return torch.cat([first_tensor(model(b.to(dev))).float().cpu() for b in x.split(batch)])


def agreement(before: torch.Tensor, after: torch.Tensor) -> float:
    """Share of the pictures that get the same answer from both networks (class scores), or 1 - relative error."""
    if before.dim() == 2 and before.shape[1] > 1:
        return float((before.argmax(1) == after.argmax(1)).float().mean())
    return 1 - float((before - after).norm() / before.norm().clamp_min(1e-12))


def compress_net(model: nn.Module, images: Optional[str], out: str, bits: float = 8 / 3, size: Optional[int] = None,
                 channels: Optional[int] = None, mean: Optional[Sequence[float]] = None,
                 std: Optional[Sequence[float]] = None, examples: int = 512, lesson: Optional[int] = None,
                 device: Optional[str] = None, info: Optional[dict] = None, log: Callable[[str], None] = print,
                 data: Optional[str] = None) -> dict:
    """Compress a trained network with the help of some pictures (or a file with other inputs: data), compare its
    answers before and after, save it."""
    t0 = time.time()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    millions = sum(p.numel() for p in model.parameters()) / 1e6
    if data:
        x = read_data(data, model)
        x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0))][:examples + 256]
        k = min(256, len(x) // 3)                                      # these are only used to compare before and after
        test, batches, real = x[:k], list(x[k:].split(64)), True
        log(f"النموذج: {millions:.2f} مليون رقم · مدخلات الأمثلة: {len(x) - k} · للاختبار: {k} · شكل المدخل: {tuple(x.shape[1:])}")
    else:
        test, batches, real = _picture_examples(model, images, examples, size, channels, mean, std, millions, log)
    before = answers(model, test)
    if lesson is None:                                                 # for large inputs it takes long and gains little
        lesson = 4 * len(batches) if test[0].numel() <= 3 * 64 * 64 else 0
    s = Settings(bits=bits, beams=16, lesson=lesson if real else 0)
    rep = compress(model, batches, s if real else careful(s), log=log)
    same = agreement(before, answers(model, test))
    n = store.save(model, out, dict(info or {}, bits=bits, agreement=same))
    log(f"الحجم: {rep.bytes_before / 1e6:.2f} ميجا ← {n / 1e6:.2f} ميجا  (أصغر {rep.bytes_before / n:.1f} مرة)")
    what = "نفس الجواب" if before.dim() == 2 and before.shape[1] > 1 else "تطابق الناتج"
    log(f"{what} على {'مدخلات' if data else 'صور'} لم يرها أثناء الضغط: {same * 100:.1f}%   ·   {time.time() - t0:.0f} ثانية   ·   الملف: {out}")
    return {"bytes_before": rep.bytes_before, "bytes_after": n, "agreement": same}


def _picture_examples(model: nn.Module, images: Optional[str], examples: int, size: Optional[int], channels: Optional[int],
                      mean: Optional[Sequence[float]], std: Optional[Sequence[float]], millions: float,
                      log: Callable[[str], None]) -> Tuple[torch.Tensor, list, bool]:
    """(pictures for the comparison, batches of examples, are they real photos?)"""
    cfg = getattr(model, "cfg", None)                                  # AFNN and FAN know their own input
    known = getattr(model, "pretrained_cfg", None) or {}               # and so do the models of the timm library
    shape = known.get("input_size") or (None, None)
    size = size or getattr(cfg, "input_size", None) or getattr(cfg, "image_size", None) or shape[-1]
    channels = channels or getattr(cfg, "input_channels", None) or getattr(cfg, "in_channels", None) or shape[0]
    if not size or not channels:
        size, channels = (a or b for a, b in zip((size, channels), picture_shape(model)))
    if mean is None and std is None and cfg is None:
        mean, std = (known.get("mean") or IMAGENET[0], known.get("std") or IMAGENET[1]) if channels == 3 else ((0.5,), (0.5,))
        if not known:
            log(f"   أرقام تجهيز الصور: mean={tuple(mean)} std={tuple(std)}. لو درّبت نموذجك بغيرها أضف --mean و --std")
    items, real = some_pictures(images, examples + 256, size, log)
    if len(items) < 3:
        raise ValueError("محتاج 3 صور على الأقل (والأحسن 100 أو أكثر) من نفس نوع الصور التي يراها النموذج")
    k = min(256, len(items) // 3)                                      # these are only used to compare before and after
    look = (size, channels, mean or (0.0,), std or (1.0,))
    test, data = pictures(items[:k], *look), pictures(items[k:], *look, n=min(examples, 8 * (len(items) - k)))
    log(f"النموذج: {millions:.2f} مليون رقم · صور الأمثلة: {len(items) - k} · صور الاختبار: {k} ({channels}x{size}x{size})")
    return test, list(data.split(32 if size > 64 else 64)), real


def compress_own(make: Optional[str] = None, images: Optional[str] = None, out: str = "model.q5", code: Optional[str] = None,
                 weights: Optional[str] = None, trust: bool = False, **settings) -> dict:
    """make, code, weights: see own.build. images: a folder. data: a file with other inputs, one per row."""
    return compress_net(build(make, code, weights, trust), images, out, **settings)


def load_own(file: str, make: str, code: Optional[str] = None, device: Optional[str] = None) -> nn.Module:
    """The compressed network back: `make` only has to build the same architecture (its weights are replaced)."""
    return store.load(build(make, code), file, device)


# ---------------------------------------------------------------------------
# AFNN: the program knows how to build it, the file knows its settings
# ---------------------------------------------------------------------------
def compress_afnn(code: str, weights: str, images: Optional[str], out: str, **settings) -> dict:
    """code: the AFNN program (Python file). weights: a model saved by it (.pt)."""
    if not Path(weights).is_file():
        raise FileNotFoundError(f"لا يوجد ملف {weights}")
    model, cfg, saved = user_code(code).Trainer.load_checkpoint(str(weights))
    info = {"kind": "afnn", "config": cfg.to_dict(), "branches": model.count_branches_per_stage(),
            "extra": {k: saved[k] for k in ("class_names", "learning_description") if saved.get(k)}}
    return compress_net(model, images, out, info=info, **settings)


def _empty_afnn(program: types.ModuleType, info: dict) -> nn.Module:
    if info.get("kind") != "afnn":
        raise ValueError("هذا الملف ليس نموذج AFNN")
    cfg = program.AFNNConfig.from_dict(info["config"])
    model = program.AFNN(cfg)
    for stage, wanted in zip(model.stages, info["branches"]):          # branches that grew during training
        while stage.fractal.branches < wanted:
            if not stage.fractal.add_branch(cfg.max_branches_per_stage):
                raise RuntimeError("لا أستطيع بناء نفس عدد الفروع بهذا الملف من AFNN")
    return model.eval()


def load_afnn(file: str, code: str, device: Optional[str] = None) -> nn.Module:
    return store.load(_empty_afnn(user_code(code), store.read_info(file)["info"]), file, device)


def unpack_afnn(file: str, code: str, out: str) -> int:
    """Back to an ordinary .pt that the AFNN program itself can open. Returns its size."""
    program, info = user_code(code), store.read_info(file)["info"]
    model = _empty_afnn(program, info)
    model.load_state_dict(store.unpack(file))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    program.Trainer(model, opt, None, model.cfg).save_checkpoint(str(out), **info.get("extra", {}))
    return Path(out).stat().st_size



# ---------------------------------------------------------------------------
# FAN: a folder with the program, and the files its training saves
# ---------------------------------------------------------------------------
def _fan(folder: str) -> types.ModuleType:
    for root in (Path(folder), Path(folder).parent):
        if (root / "fan" / "train.py").is_file():
            return user_code(str(root / "fan" / "train.py"))
    raise FileNotFoundError(f"لا أجد مشروع FAN في {folder}")


def _fan_file(weights: str) -> dict:
    if not Path(weights).is_file():
        raise FileNotFoundError(f"لا يوجد ملف {weights}")
    try:
        saved = torch.load(weights, map_location="cpu", weights_only=True)
    except Exception:                                                  # the user's own file, opened the way FAN itself does
        saved = torch.load(weights, map_location="cpu", weights_only=False)
    if not isinstance(saved, dict) or not {"kind", "meta", "state_dict"} <= saved.keys():
        raise ValueError(f"{weights} ليس نموذجاً محفوظاً من مشروع FAN")
    return saved


def compress_fan(folder: str, weights: str, images: Optional[str], out: str, **settings) -> dict:
    """folder: the FAN project. weights: a model.pt saved by its training."""
    saved = _fan_file(weights)
    model, meta = _fan(folder).model_from_checkpoint(saved), saved["meta"]
    known = {"size": meta["image_size"], "channels": meta["in_channels"], "mean": meta.get("mean"), "std": meta.get("std")}
    settings.update({k: v for k, v in known.items() if settings.get(k) is None})
    rest = json.loads(json.dumps({k: v for k, v in saved.items() if k != "state_dict"}, default=str))
    return compress_net(model, images, out, info={"kind": "fan", "saved": rest}, **settings)


def _fan_again(file: str, folder: str) -> tuple:
    info = store.read_info(file)["info"]
    if info.get("kind") != "fan":
        raise ValueError("هذا الملف ليس نموذج FAN")
    program, saved = _fan(folder), dict(info["saved"])
    if saved["kind"] == "fan":
        model = program.FractalAttractorNet(program.FANConfig.from_dict(saved["model_cfg"]))
    else:                                                              # the ordinary network it is compared with
        model = program.build_resnet(saved["model_name"], saved["meta"]["in_channels"], saved["meta"]["num_classes"])
    lost = model.load_state_dict(store.unpack(file), strict=False)
    helpers = {f"{n}.u" for n, m in model.named_modules() if hasattr(m, "normalized_weight")}
    if lost.unexpected_keys or set(lost.missing_keys) - helpers:
        raise ValueError(f"الملف لا يطابق مشروع FAN هذا: {(lost.unexpected_keys + lost.missing_keys)[:4]}")
    for m in model.modules():                                          # strict mode measures its weights with this vector
        if hasattr(m, "normalized_weight"):
            for _ in range(50):
                m._power_step()
    return model.eval(), dict(saved, state_dict=model.state_dict())


def load_fan(file: str, folder: str, device: Optional[str] = None) -> nn.Module:
    return store.load(_fan_again(file, folder)[0], file, device)


def unpack_fan(file: str, folder: str, out: str) -> int:
    """Back to an ordinary model.pt for the FAN program. Returns its size."""
    torch.save(_fan_again(file, folder)[1], out)
    return Path(out).stat().st_size
