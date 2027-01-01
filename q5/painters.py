"""Models that paint pictures: Stable Diffusion and the other pipelines of the diffusers library.

Such a model is a team. One part reads the description, one paints step by step, one turns the result into a picture.
Before anything is compressed the original team paints a few pictures, and everything its parts tell each other
meanwhile is written down: these are the examples, so no pictures are needed from the user. Then every part is
compressed on its own. In the end the same pictures are painted again and put next to the first ones.
"""
from __future__ import annotations

import importlib
import inspect
import json
import random
import shutil
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn

from . import store, targets
from .engine import Settings, free_memory
from .pipeline import Call, Stop, Words, compress, first_tensor, to

INDEX = "model_index.json"
FILE = "model.q5"
WHO = {"text_encoder": "قارئ الوصف", "unet": "الرسّام", "transformer": "الرسّام", "vae": "محوّل الرسمة لصورة",
       "vqvae": "محوّل الرسمة لصورة", "safety_checker": "المراقب"}
OTHERS = ["a photo of a dog running on the beach", "a glass of tea with mint on a table", "a castle on a hill, fantasy painting",
          "a yellow bicycle in front of a blue wall"]                  # only for the comparison before / after

THINGS = ("a cat", "a red car", "an old fisherman with a white beard", "a bowl of fresh fruit", "a camel", "a green sofa and plants",
          "a cartoon robot holding a yellow flower", "two children with a kite", "a slice of chocolate cake", "an astronaut on a horse",
          "a bird with bright feathers", "a small boat", "a woman in a white dress", "a wooden house", "a cup of coffee and a book",
          "a football player", "an elephant and a mouse", "a train", "a market full of people", "a glass bottle", "a lion", "a bridge",
          "a doctor in a hospital", "pink roses")
PLACES = ("on a wooden table", "on a street in the rain at night", "next to a wide river, sunset", "in the desert, blue sky",
          "in a modern living room", "in front of snowy mountains and a lake", "in a dark forest", "at a train station",
          "in a kitchen, bright light", "on the moon", "in an old city", "in a garden", "under water", "on a white background")
STYLES = ("photo", "oil painting", "digital art, highly detailed", "black and white photo", "watercolour", "a page of a children's book",
          "35mm film, close-up", "cinematic lighting, 4k", "pencil drawing", "3d render", "wide angle photo", "cartoon")


def descriptions(n: int) -> List[str]:
    """What people ask painters for. No description of the comparison is among them."""
    dice, out = random.Random(0), []
    for i in range(n):
        thing, place = THINGS[i % len(THINGS)], PLACES[(i * 5 + i // len(PLACES)) % len(PLACES)]
        out.append(f"{thing} {place}, {dice.choice(STYLES)}")
    return out


def _library():
    from .bootstrap import ensure_extra
    if not ensure_extra(["diffusers", "transformers", "accelerate"], ["diffusers", "transformers", "accelerate"]):
        raise SystemExit("تعذّر تثبيت مكتبة diffusers.")
    import diffusers
    diffusers.utils.logging.set_verbosity_error()
    return diffusers


def team(source) -> Optional[Dict[str, List[str]]]:
    """The members of the team: {"unet": ["diffusers", "UNet2DConditionModel"], ...}. None: this is another kind of model."""
    path = Path(source) / INDEX
    if not Path(source).is_dir():
        from huggingface_hub import hf_hub_download
        try:
            path = Path(hf_hub_download(str(source), INDEX))
        except Exception:
            return None
    if not path.is_file():
        return None
    index = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in index.items() if isinstance(v, list) and len(v) == 2 and all(isinstance(x, str) for x in v)}


def _class(library: str, name: str):
    """Only classes of the two libraries: the file that names them came from the internet."""
    module = library if library in ("diffusers", "transformers") else "diffusers.pipelines." + library
    return getattr(importlib.import_module(module), name)


def _empty(source, dtype=torch.float32) -> Dict[str, nn.Module]:
    """Every part of the team that is a network, without its numbers."""
    from accelerate import init_empty_weights
    out = {}
    for part, (library, name) in team(source).items():
        cls = _class(library, name)
        if not (isinstance(cls, type) and issubclass(cls, nn.Module)):
            continue
        with init_empty_weights(include_buffers=False):
            if hasattr(cls, "load_config"):
                model = cls.from_config(cls.load_config(source, subfolder=part))
            else:
                model = cls(cls.config_class.from_pretrained(source, subfolder=part))
        out[part] = model.to(dtype).eval()
    return out


def _numbers(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def _place(source, device: str, log: Callable[[str], None]) -> str:
    """Where there is enough memory for the work. Asked before anything large is downloaded."""
    sizes = [_numbers(m) for m in _empty(source).values()]
    total, biggest = sum(sizes), max(sizes)
    need = {"cuda": 2 * total + 8 * biggest + 3e9, "cpu": 4 * total + 4 * biggest + 3e9}
    for d in dict.fromkeys((device, "cpu")):
        if need[d] <= free_memory(d):
            if d != device:
                log("   ذاكرة كارت الشاشة لا تكفي لهذا النموذج، سنعمل على المعالج (أبطأ)")
            return d
    raise ValueError(f"هذا النموذج فيه {total / 1e9:.1f} مليار رقم، وضغطه يحتاج حوالي {need['cpu'] / 1e9:.0f} جيجا ذاكرة فاضية. "
                     f"المتاح في جهازك الآن {free_memory() / 1e9:.0f} جيجا.")


# ---------------------------------------------------------------------------
# painting, and writing down what the parts tell each other
# ---------------------------------------------------------------------------
def paint(pipe, prompt: Optional[str], seed: int = 0, steps: Optional[int] = None):
    """One picture. The same seed starts from the same noise on every computer."""
    takes = inspect.signature(pipe.__call__).parameters
    how = {"generator": torch.Generator().manual_seed(seed), "num_inference_steps": steps, "prompt": prompt,
           "class_labels": [seed * 37 % 1000]}                         # (some paint one of 1000 kinds of things)
    needs = [k for k, p in takes.items() if p.default is p.empty and p.kind == p.POSITIONAL_OR_KEYWORD and k not in how]
    if needs:
        raise ValueError(f"هذا النوع من نماذج الرسم يحتاج مدخلات أخرى ({', '.join(needs)})، وهذا غير مدعوم بعد")
    out = pipe(**{k: v for k, v in how.items() if k in takes and v is not None})
    pictures = getattr(out, "images", None)
    if pictures is None:
        raise ValueError(f"هذا النموذج لا يعطي صورة بل {type(out).__name__}، وهذا غير مدعوم بعد")
    return pictures[0]


class Listener:
    """Remembers what every part of the team is asked, and which of its layers take part in the answer."""

    def __init__(self, parts: Dict[str, nn.Module]):
        self.calls: Dict[str, List["Inside"]] = {n: [] for n in parts}
        self.used = {n: set() for n in parts}
        self.deep = dict.fromkeys(parts, 0)
        self.handles = []
        for part, model in parts.items():
            for name, m in model.named_modules():
                self.handles.append(m.register_forward_pre_hook(self._before(part, name), with_kwargs=True))
                self.handles.append(m.register_forward_hook(self._after(part), always_call=True))

    def _before(self, part, name):
        def hook(mod, args, kwargs):
            if self.deep[part] == 0:                                   # asked from outside: "unet", or "decoder" of the vae
                self.calls[part].append(Inside(name, to(args, "cpu"), to(kwargs, "cpu")))
            self.deep[part] += 1
            self.used[part].add(name)
        return hook

    def _after(self, part):
        def hook(mod, args, out):
            self.deep[part] -= 1
        return hook

    def __enter__(self) -> "Listener":
        return self

    def __exit__(self, *exc) -> None:
        for h in self.handles:
            h.remove()


class Inside(Call):
    """A question to one module inside the part."""

    def __init__(self, name: str, args: tuple, kwargs: dict):
        super().__init__(args, kwargs)
        self.name = name

    def __call__(self, module: nn.Module):
        return super().__call__(module.get_submodule(self.name) if self.name else module)

    def tensors(self) -> List[torch.Tensor]:
        out = []

        def look(x):
            if torch.is_tensor(x):
                out.append(x)
            elif isinstance(x, (tuple, list)):
                for y in x:
                    look(y)
            elif isinstance(x, dict):
                look(list(x.values()))
        look([self.args, self.kwargs])
        return out

    def cut(self, how: Callable[[torch.Tensor], torch.Tensor]) -> "Inside":
        def go(x):
            if torch.is_tensor(x):
                return how(x)
            if isinstance(x, (tuple, list)):
                return type(x)(go(y) for y in x)
            return {k: go(v) for k, v in x.items()} if isinstance(x, dict) else x
        return Inside(self.name, go(self.args), go(self.kwargs))

    def one(self, which: int) -> "Inside":
        """The painter paints twice at the same time, with and without the description: one of them needs half the memory."""
        sizes = {x.shape[0] for x in self.tensors() if x.dim()}
        if sizes not in ({2}, {3}):
            return self
        i = which % sizes.pop()
        return self.cut(lambda x: x[i:i + 1] if x.dim() else x)

    def corners(self) -> List["Inside"]:
        """The last part works on every region of the picture in the same way: a few small regions say as much as all of it."""
        big, size = [x for x in self.tensors() if x.dim() == 4], 256 if self.name.startswith("encoder") else 32
        if len(big) != 1 or min(big[0].shape[-2:]) <= size:
            return [self]
        h, w = big[0].shape[-2:]
        return [self.cut(lambda x: x[..., i:i + size, j:j + size] if x.dim() == 4 else x)
                for i, j in ((0, 0), (h - size, w - size), ((h - size) // 2, (w - size) // 2))]


class Guided(Inside):
    """A painter paints everything twice at the same time, with and without the description. The picture then follows the
    difference between the two, enlarged about seven times - and with it every error in this difference. So the
    enlarged difference is the answer that counts, and what the layers contribute to it is looked at as well."""

    def __init__(self, call: Inside, scale: float):
        super().__init__(call.name, call.args, call.kwargs)
        self.scale = scale

    def _enlarged(self, x: torch.Tensor) -> torch.Tensor:
        return x[:1] + self.scale * (x[1:] - x[:1])

    def __call__(self, module: nn.Module):
        return self._enlarged(first_tensor(super().__call__(module)))

    def look(self, x: torch.Tensor):
        if x.dim() < 2 or x.shape[0] != 2 or not x.is_floating_point() or (x[1] - x[0]).pow(2).sum() > 0.5 * x[0].pow(2).sum():
            return lambda x: x                                         # not the same place in both (the words of a description)
        return lambda x: torch.cat([x, self._enlarged(x)])


def guidance(pipe) -> float:
    """How much the difference is enlarged when nothing else is asked for."""
    p = inspect.signature(pipe.__call__).parameters.get("guidance_scale")
    return float(p.default) if p is not None and isinstance(p.default, (int, float)) else 1.0


def evenly(items: list, n: int) -> list:
    return items if len(items) <= n else [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def in_turn(calls: List[Inside], part: nn.Module) -> List[List[Inside]]:
    """The questions, separately for every module that was asked. Modules without anything to compress are left out."""
    heavy, sets = targets.find(part), {}
    for c in calls:
        if any(not c.name or n == c.name or n.startswith(c.name + ".") for n in heavy):
            sets.setdefault(c.name, []).append(c)
    return list(sets.values())


def look_at(vae: nn.Module, picture) -> None:
    """The half that turns pictures into drawings is not needed for painting from a description, but for changing a
    picture: let it look at what was just painted."""
    import numpy as np
    if hasattr(vae, "encode") and hasattr(vae, "encoder"):
        p = next(vae.parameters())
        x = torch.from_numpy(np.asarray(picture.convert("RGB"), np.float32).copy()).permute(2, 0, 1)[None] / 127.5 - 1
        try:
            with torch.no_grad():
                vae.encode(x.to(p.device, p.dtype))
        except (RuntimeError, ValueError, TypeError):                  # it wants something else: 8 bits then
            pass


def read_only(pipe, readers: List[str], parts: Dict[str, nn.Module], texts: List[str]) -> None:
    """Let the team read descriptions without painting them: the first question to any other part ends it."""
    def stop(*_):
        raise Stop
    hooks = [m.register_forward_pre_hook(stop) for n, p in parts.items() if n not in readers for m in p.modules()]
    try:
        for t in texts:
            try:
                paint(pipe, t, 0, 2)
            except Stop:
                pass
    finally:
        for h in hooks:
            h.remove()


def words_of(pipe, name: str, reader: nn.Module, calls: List[Inside]) -> Optional[Words]:
    """What is known about the word table of a part that reads: see budget.unseen_words."""
    from .anyhf import _texts
    try:
        table, tok = reader.get_input_embeddings(), getattr(pipe, name.replace("text_encoder", "tokenizer"))
        seen = [x.reshape(-1) for c in calls for x in c.tensors()[:1] if not x.is_floating_point()]
        ids = [i for text in _texts(["en"], None, False) for t in text for i in tok(t[:4000], verbose=False)["input_ids"]]
        counts = torch.bincount(torch.tensor(ids), minlength=table.num_embeddings).double()
        return Words(table.weight, seen, counts) if seen else None
    except (AttributeError, NotImplementedError, TypeError, KeyError):
        return None


# ---------------------------------------------------------------------------
# compressing
# ---------------------------------------------------------------------------
def compress_painter(model_id: str, out: Path, bits: Optional[float], gigabytes: Optional[float], examples: int, beams: int,
                     device: str, log: Callable[[str], None]) -> dict:
    diffusers = _library()
    t0 = time.time()
    log(f"1) تحميل النموذج الأصلي: {model_id}")
    device = _place(model_id, device, log)
    fast = device == "cuda"
    pipe = diffusers.DiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16 if fast else torch.float32).to(device)
    pipe.set_progress_bar_config(disable=True)
    parts = {n: m.eval() for n, m in pipe.components.items() if isinstance(m, nn.Module)}
    params = sum(_numbers(m) for m in parts.values())
    bits = min(8.0, max(1.4, gigabytes * 8e9 / params - 0.1)) if gigabytes else bits or 4.0
    pictures = max(1, examples // (8 if fast else 32))
    log(f"   {params / 1e6:.0f} مليون رقم في {len(parts)} أجزاء. الهدف: {bits:.2f} بت لكل رقم")

    takes_text = "prompt" in inspect.signature(pipe.__call__).parameters
    slow = not fast and params > 2e8                                   # minutes per picture
    others, steps = OTHERS[:2 if slow else 4], 10 if takes_text else 25
    log(f"2) الأصلي يرسم {pictures + len(others)} صور، ونتعلم من طريقته (لا تحتاج صوراً من عندك)")

    def compare():
        return [paint(pipe, p, 100 + i, 2 * steps) for i, p in enumerate(others)]
    first = compare()
    log(f"   صور المقارنة جاهزة  ({time.time() - t0:.0f} ثانية)")
    texts = descriptions(max(64, pictures))
    readers = [n for n in parts if n.startswith("text_encoder")] if takes_text else []
    with Listener(parts) as ear:
        for i in range(pictures):
            picture = paint(pipe, texts[i], i, steps)
            if "vae" in parts:
                look_at(parts["vae"], picture)
            log(f"   رسم {i + 1}/{pictures}  ({time.time() - t0:.0f} ثانية)")
        if readers:                                                    # reading is quick: many more examples for that part
            read_only(pipe, readers, parts, texts[pictures:])

    log("3) الضغط")
    out.mkdir(parents=True, exist_ok=True)
    size = 0
    for name in sorted(parts, key=lambda n: _numbers(parts[n])):       # the largest last: the others are small by then
        part, calls = parts[name], ear.calls.pop(name)
        t1, was = time.time(), 2 * _numbers(part)
        label = f"{WHO.get(name.rstrip('_0123456789'), name)} ({name})"
        if was > 1e8:
            log(f"   {label} ...")
        dtype = next(part.parameters()).dtype
        part.float()
        sets = in_turn(calls, part)
        many = 64 if name in readers else 48 if fast else 24
        if name in ("vae", "vqvae", "movq"):
            sets = [[c for k in evenly(kind, 8) for c in k.corners()] for kind in sets]
        sets = [evenly(kind, max(4, many // len(sets))) for kind in sets]
        calls = [kind[i].one(i) for i in range(max(map(len, sets), default=0)) for kind in sets if i < len(kind)]
        if name == "safety_checker":                                   # it must stay exactly as strict: 8 bits, see below
            calls = []
        idle = tuple("=" + n for n in targets.find(part) if n not in ear.used[name])  # like the half of the vae that reads pictures
        tell = log if was > 1e8 else lambda text: None
        if calls:
            if hasattr(part, "enable_gradient_checkpointing") and getattr(part, "_supports_gradient_checkpointing", False):
                part.enable_gradient_checkpointing()                   # (measuring what matters needs much less memory)
            compress(part, calls, Settings(bits=bits, beams=beams), "values", skip=idle, device=device, log=tell,
                     words=words_of(pipe, name, part, calls) if name in readers else None)
            if hasattr(part, "disable_gradient_checkpointing"):
                part.disable_gradient_checkpointing()
        if targets.find(part):                                         # nothing is known about these: 8 bits
            compress(part, None, Settings(v=1, beams=4), log=lambda text: None)
        n = _save_part(part, out / name)
        size += n
        for p in list(part.parameters()) + list(part.buffers()):
            if p.is_floating_point():
                p.data = p.data.to(dtype)
        log(f"   {label}: {was / 1e6:.1f} ← {n / 1e6:.1f} ميجا  ({time.time() - t1:.0f} ثانية)")
    for name, m in pipe.components.items():                            # the words, the plan of the steps
        if name not in parts and hasattr(m, "save_pretrained"):
            m.save_pretrained(out / name)
    pipe.save_config(out)

    log("4) النتيجة")
    away = side_by_side(first, compare(), out / "before_after.png")
    info = {"model": model_id, "kind": "painter", "parameters": params, "bits": bits, "bytes_before": params * 2, "bytes_after": size,
            "difference": away, "seconds": round(time.time() - t0)}
    (out / "q5_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"   الحجم: {params * 2 / 1e6:.0f} ميجا ← {size / 1e6:.0f} ميجا  (أصغر {params * 2 / size:.1f} مرة)")
    log(f"   متوسط الفرق في لون كل نقطة: {away * 100:.1f}%")
    log(f"   شوف بعينك: {out / 'before_after.png'}   (الصف الأعلى الأصلي، والأسفل المضغوط)")
    log(f"   المجلد: {out}")
    return dict(info, folder=str(out))


def _save_part(part: nn.Module, folder: Path) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    if hasattr(part, "save_config"):
        part.save_config(folder)
    else:
        part.config.save_pretrained(folder)
    return store.save(part, folder / FILE)


def side_by_side(first: list, second: list, file: Path) -> float:
    """Saves both rows as one picture. Returns the mean difference of a dot (0 = the same picture, 1 = black and white)."""
    import numpy as np
    from PIL import Image
    a, b = ([np.asarray(p.convert("RGB"), np.float32) / 255 for p in row] for row in (first, second))
    gap = max(2, a[0].shape[1] // 40)
    line = np.ones((gap, sum(p.shape[1] + gap for p in a) - gap, 3), np.float32)
    rows = [np.concatenate([np.pad(p, ((0, 0), (0, gap), (0, 0)), constant_values=1.0) for p in row], 1)[:, :-gap] for row in (a, b)]
    Image.fromarray((np.concatenate([rows[0], line, rows[1]]) * 255).round().astype("uint8")).save(file)
    return float(np.mean([np.abs(x - y).mean() for x, y in zip(a, b)]))


# ---------------------------------------------------------------------------
# using it
# ---------------------------------------------------------------------------
def load(folder, device: Optional[str] = None):
    """The packed team, ready to paint: pipe = load(folder); pipe("a cat").images[0]"""
    diffusers, folder = _library(), Path(folder)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    parts = {}
    for name, model in _empty(folder, dtype).items():
        if (folder / name / FILE).exists():
            parts[name] = store.load(model, folder / name / FILE)
            for p in list(model.parameters()) + list(model.buffers()):
                if p.is_floating_point() and p.dtype != dtype:
                    p.data = p.data.to(dtype)
    pipe = diffusers.DiffusionPipeline.from_pretrained(folder, torch_dtype=dtype, **parts).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def unpack(folder, out) -> int:
    """Back to an ordinary folder for diffusers and the programs that use it. Returns the size of its weights."""
    _library()
    folder, out = Path(folder), Path(out)
    size = 0
    shutil.copytree(folder, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns(FILE, "q5_info.json", "before_after.png"))
    for name, model in _empty(folder, torch.float16).items():
        if (folder / name / FILE).exists():
            model.load_state_dict(store.unpack(folder / name / FILE, torch.float16), strict=False, assign=True)
            lost = [n for n, p in model.named_parameters() if p.is_meta]
            if lost:
                raise RuntimeError(f"الملف لا يطابق هذا النموذج. ناقص: {lost[:4]}")
            model.save_pretrained(out / name)
            size += sum(f.stat().st_size for f in (out / name).glob("*.safetensors"))
    return size


def talk(folder, device: Optional[str] = None) -> None:
    """Descriptions in, pictures out (files in the folder it was started from)."""
    t0 = time.time()
    pipe = load(folder, device)
    pipe.set_progress_bar_config(disable=False)
    reads = "prompt" in inspect.signature(pipe.__call__).parameters
    print(f"جاهز خلال {time.time() - t0:.1f} ثانية. «خروج» = إنهاء")
    n = 0
    while True:
        try:
            q = input("\nاكتب وصف الصورة (أغلب هذه النماذج تفهم الإنجليزي فقط): " if reads else "\nاضغط Enter وسيرسم صورة جديدة: ").strip()
        except EOFError:
            break
        if q in ("خروج", "exit", "quit"):
            break
        if reads and not q:
            continue
        n += 1
        while (file := Path(f"q5_picture_{n}.png")).exists():
            n += 1
        t = time.time()
        paint(pipe, q, n, 25 if reads else 50).save(file)
        print(f"✓ {file.resolve()}   ({time.time() - t:.0f} ثانية)")
