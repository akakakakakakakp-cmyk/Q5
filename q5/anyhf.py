"""Every other kind of ready-made model on Hugging Face: translation and summaries (T5, Marian, BART ...),
classification and search (BERT and its family), pictures (ViT, CLIP ...), sound (Whisper ...).

The whole model is handled as one network (pipeline.compress). The example inputs are made from texts, from
pictures (a folder, or a small public collection) or, for sound, from artificial speech (artificial.py).
Chat models have their own path (lm.py), which needs less memory and measures more precisely.
"""
from __future__ import annotations

import inspect
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import artificial, textdata
from .engine import Settings, careful
from .pipeline import Words, as_call, compress, first_tensor

Batch = Dict[str, object]


def _texts(languages: Sequence[str], text: Optional[str], last: bool) -> List[List[str]]:
    if text:
        parts = [t for _, t in textdata.from_file(text)]
        cut = max(1, len(parts) * 3 // 4)
        return [parts[cut:] or parts if last else parts[:cut]]
    out = []
    for g in languages:
        try:
            out.append([t for _, t in textdata.articles(g, last=last)])
        except Exception:                                              # no internet
            out.append([t for _, t in textdata.OFFLINE.get(g, textdata.OFFLINE["en"])])
    return out


def _pieces(tok, texts: List[str], writing: bool = False) -> Tuple[List[int], float]:
    """(the texts as numbers, how foreign they are to this model: pieces per letter, and an unknown word counts as ten)"""
    ids = [i for t in (tok(text_target=texts) if writing else tok(texts))["input_ids"] for i in t]
    letters = sum(len(t) - t.count(" ") for t in texts)
    return ids, (len(ids) + 10 * ids.count(getattr(tok, "unk_token_id", None))) / max(1, letters)


def _readable(tok, languages: Sequence[str]) -> List[str]:
    """The languages this model really reads. An English-to-Arabic translator has to spell Arabic letter by letter."""
    hard = {g: _pieces(tok, [t for _, t in textdata.OFFLINE[g]])[1] for g in languages if g in textdata.OFFLINE}
    return [g for g in languages if g not in hard or hard[g] < 3.3 * min(hard.values())]


def _text_batches(tok, sources: List[List[str]], n: int, length: int, batch: int, accepted, tasks: Sequence[str]) -> List[Batch]:
    """n pieces, in turn from every source and for every task the model knows ("translate English to German: ").
    Half of them are long, the others short like a question. Pieces of one batch are equally long: nothing is padded."""
    sizes = (length, length // 2, length, length // 4)
    ready: Dict[int, List[dict]] = {}
    out: List[Batch] = []
    made = 0

    def close(size):
        group = ready.pop(size)
        out.append({k: torch.tensor([g[k] for g in group]) for k in group[0] if k in accepted})
    texts = [s[i] for i in range(max(len(s) for s in sources)) for s in sources if i < len(s)]
    for i in range(max(n, len(texts))):
        size = max(8, sizes[(i // len(tasks)) % len(sizes)])
        x = tok(tasks[i % len(tasks)] + texts[i % len(texts)][:size * 12], truncation=True, max_length=size)
        size = len(x["input_ids"])
        ready.setdefault(size, []).append(x)
        made += 1
        if len(ready[size]) == batch:
            close(size)
        if made == n:
            break
    for size in sorted(ready, reverse=True):
        close(size)
    return out


def _picture_batches(tf, model_id: str, files: list, batch: int) -> List[Batch]:
    from .images import open_picture
    processor = tf.AutoImageProcessor.from_pretrained(model_id)
    out, now = [], []
    for f in files:
        try:
            now.append(open_picture(f))
        except (OSError, ValueError, SyntaxError):
            continue
        if len(now) == batch:
            out.append(dict(processor(images=now, return_tensors="pt")))
            now = []
    if now:
        out.append(dict(processor(images=now, return_tensors="pt")))
    return out


def _sound_batches(tf, model_id: str, n: int, batch: int, seed: int, whole: bool) -> List[Batch]:
    """whole: the model always listens to half a minute (Whisper); else shorter pieces, one length per batch."""
    listener = tf.AutoFeatureExtractor.from_pretrained(model_id)
    rate = int(getattr(listener, "sampling_rate", None) or artificial.RATE)
    out = []
    for i in range(0, n, batch):
        waves = [w.numpy() for w in artificial.voices(min(batch, n - i), 29.0 if whole else 12.0, seed + i, rate)]
        if not whole:
            short = min(len(w) for w in waves)
            waves = [w[:short] for w in waves]
        out.append(dict(listener(waves, sampling_rate=rate, return_tensors="pt")))
    return out


@torch.no_grad()
def examples(tf, model, model_id: str, n: int, languages: Sequence[str], text: Optional[str], images: Optional[str],
             device: str, log: Callable[[str], None]) -> Tuple[List[Batch], List[Batch], Optional[Words], bool]:
    """(for compressing, for comparing before and after, what is known about the word table, are they realistic?).
    Both lists empty: this kind of input cannot be made here."""
    accepted = set(inspect.signature(model.forward).parameters)
    wants_text, wants_pictures = "input_ids" in accepted, "pixel_values" in accepted
    wants_sound = not wants_text and bool(accepted & {"input_features", "input_values"})
    extra = {"use_cache": False} if "use_cache" in accepted else {}
    train: List[Batch] = []
    test: List[Batch] = []
    real = True
    if wants_pictures and (images or not wants_text):
        from .images import some_pictures
        size = getattr(model.config, "image_size", None)
        files, real = some_pictures(images, n + 64, size if isinstance(size, int) else 224, log)
        k = min(64, len(files) // 3)
        test, train = _picture_batches(tf, model_id, files[:k], 16), _picture_batches(tf, model_id, files[k:], 16)
    if wants_sound:
        log("   أصوات صناعية: البرنامج يصنع كلاماً يسمعه النموذج، فلا تحتاج أي تسجيلات")
        whole = "input_features" in accepted
        train, test = (_sound_batches(tf, model_id, k, 4, seed, whole) for k, seed in ((max(16, n // 8), 0), (16, 10 ** 6)))
    if wants_text:
        tok = tf.AutoTokenizer.from_pretrained(model_id)
        longest = getattr(model.config.get_text_config(), "max_position_embeddings", None) or 512
        length = max(16, min(128, longest - 4, getattr(tok, "model_max_length", None) or 512))
        known = (getattr(model.config, "task_specific_params", None) or {}).values()       # (T5 says what it can do)
        tasks = [t["prefix"] for t in known if isinstance(t, dict) and t.get("prefix")] or [""]
        reads = languages if text else _readable(tok, languages)
        made = [_text_batches(tok, _texts(reads, text, last), k, length, 16, accepted, tasks) for last, k in ((False, n), (True, 64))]
        if train:                                                      # a model that reads and sees (CLIP ...): both together
            for old, new in ((train, made[0]), (test, made[1])):
                old[:] = [dict(a, **{k: v[:len(a["pixel_values"])] for k, v in b.items()}) for a, b in zip(old, new)
                          if len(b["input_ids"]) >= len(a["pixel_values"])]
        else:
            train, test = made
    out = []
    for part in (train, test):
        part = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()} for b in part]
        if part and "decoder_input_ids" in accepted and getattr(model.config, "is_encoder_decoder", False):
            how = _ways_to_answer(model, languages) if wants_sound else [{}]
            for i, b in enumerate(part):                               # what the model itself would answer
                part[i] = dict(b, decoder_input_ids=model.generate(**b, max_new_tokens=48, do_sample=False, num_beams=1,
                                                                   **how[i % len(how)]))
                if len(part) > 8 and i % 4 == 3:
                    log(f"  النموذج يكتب أجوبته: {i + 1}/{len(part)}")
        out.append([dict(b, **extra) for b in part])
    return out[0], out[1], _words(tf, model, model_id, out[0], languages, text), real


def _ways_to_answer(model, languages: Sequence[str]) -> List[dict]:
    """Models that listen: every wanted language in turn. (To artificial speech they like to repeat themselves.)"""
    known = getattr(getattr(model, "generation_config", None), "lang_to_id", None) or {}
    ways = [{"language": g, "task": "transcribe"} for g in languages if f"<|{g}|>" in known]
    return [dict(w, no_repeat_ngram_size=3) for w in ways or [{}]]


def _words(tf, model, model_id: str, batches: List[Batch], languages: Sequence[str], text: Optional[str]) -> Optional[Words]:
    try:
        table = model.get_input_embeddings()
    except (AttributeError, NotImplementedError):
        return None
    seen = [b[k].reshape(-1).cpu() for b in batches for k in ("input_ids", "decoder_input_ids") if torch.is_tensor(b.get(k))]
    if not isinstance(table, torch.nn.Embedding) or not seen:
        return None
    try:
        tok = tf.AutoTokenizer.from_pretrained(model_id)
        counts = torch.zeros(table.num_embeddings, dtype=torch.float64)
        for texts in _texts(languages, text, False):                   # every language weighs the same
            texts = [t[:4000] for t in texts]
            ids = min((_pieces(tok, texts, w) for w in (False, True)), key=lambda x: x[1])[0]    # as read or as written
            ids = [i for i in ids if i != getattr(tok, "unk_token_id", None)]
            c = torch.bincount(torch.tensor(ids, dtype=torch.long), minlength=len(counts)).double()[:len(counts)]
            counts += c / c.sum().clamp_min(1)
    except Exception:                                                  # (a model with a table but without a tokenizer)
        counts = None
    return Words(table.weight, seen, counts)


@torch.no_grad()
def _answers(model, batches: List[Batch], classes: bool) -> torch.Tensor:
    out = []
    for b in batches:
        y = first_tensor(as_call(b)(model)).float().cpu()
        y = y.reshape(-1, y.shape[-1])
        out.append(y.argmax(-1) if classes else y)
    return torch.cat(out)


def compress_other(tf, cls, model_id: str, out: Path, bits: Optional[float], languages: Sequence[str], text: Optional[str],
                   images: Optional[str], n: int, lesson: int, beams: int, device: str, save: Callable,
                   log: Callable[[str], None]) -> dict:
    log(f"1) تحميل النموذج الأصلي: {model_id}  ({cls.__name__})")
    model = cls.from_pretrained(model_id).float().eval().to(device)
    params = sum(p.numel() for p in model.parameters())
    listens = getattr(model, "main_input_name", "") in ("input_features", "input_values")
    bits = bits or (6.0 if listens and params < 4e8 else 4.0 if params < 2e9 else 8 / 3)    # small ears are delicate (measured)
    log(f"   {params / 1e6:.1f} مليون رقم. الهدف: {bits:.2f} بت لكل رقم")
    log("2) الأمثلة")
    train, test, words, real = [], [], None, True
    try:
        train, test, words, real = examples(tf, model, model_id, n, languages, text, images, device, log)
    except FileNotFoundError:                                          # the folder with pictures or the text file
        raise
    except Exception as e:                                             # an unusual model: it can still be packed
        log(f"   ⚠ لم أستطع تجهيز أمثلة لهذا النموذج ({type(e).__name__}: {str(e).splitlines()[0][:120] if str(e) else ''})")
    count = lambda part: sum(next(v.shape[0] for v in b.values() if torch.is_tensor(v)) for b in part)
    log(f"   {count(train)} مثال للضغط، {count(test)} للمقارنة قبل وبعد" if train else "   بدون أمثلة: الضغط أضعف قليلاً")
    classes, before = False, None
    if test:
        y = first_tensor(as_call(test[0])(model))
        classes = y.shape[-1] > 1 and any(k in cls.__name__ for k in ("Classification", "ForConditionalGeneration", "LM", "MTModel"))
        before = _answers(model, test, classes)
    log("3) الضغط")
    s = Settings(bits=bits, beams=beams, lesson=lesson)
    rep = compress(model, train or None, s if real else careful(s), "classes" if classes else "values", log=log, words=words)
    info = {"model": model_id, "kind": "other", "class": cls.__name__, "parameters": params, "bits": bits,
            "examples": count(train), "bytes_before": params * 2, "seconds": round(rep.seconds)}
    if before is not None:
        after = _answers(model, test, classes)
        info["quality"] = float((before == after).float().mean()) if classes else \
            float(torch.nn.functional.cosine_similarity(before, after, dim=-1).mean())
    info["bytes_after"] = save(model, info)
    log("4) النتيجة")
    log(f"   الحجم: {params * 4 / 1e6:.0f} ميجا (أو {params * 2 / 1e6:.0f} بنصف الدقة) ← {info['bytes_after'] / 1e6:.0f} ميجا")
    if before is not None:
        log(f"   على أمثلة لم يرها: {'نفس الجواب' if classes else 'تشابه الناتج مع الأصل'} {info['quality'] * 100:.1f}%")
    log(f"   المجلد: {out}")
    return dict(info, folder=str(out))


# ---------------------------------------------------------------------------
# trying a packed model out
# ---------------------------------------------------------------------------
def try_out(model, companion) -> bool:
    """One question, one answer, until the user has seen enough. False: nobody knows what to ask this kind of model."""
    name, reads = type(model).__name__, getattr(model, "main_input_name", "")
    writes = getattr(model.config, "is_encoder_decoder", False) and model.can_generate()
    if name.endswith("ForCTC") or (writes and reads == "input_features"):
        ask, answer = "ملف الصوت", lambda q: listen(model, companion, q)
    elif writes and reads == "input_ids":
        ask, answer = "النص", lambda q: _write(model, companion, companion(q, return_tensors="pt"), 200)
    elif name.endswith("ForImageClassification"):
        ask, answer = "ملف الصورة", lambda q: _classes(model, _look(companion, q))
    elif name.endswith("ForSequenceClassification"):
        ask, answer = "النص", lambda q: _classes(model, companion(q, truncation=True, return_tensors="pt"))
    elif reads == "input_ids" and name.endswith("Model"):
        ask, answer = "جملتان بينهما علامة |", lambda q: _alike(model, companion, q)
    else:
        return False
    print("«خروج» = إنهاء")
    while True:
        try:
            q = input(f"\n{ask}: ").strip().strip('"')
        except EOFError:
            return True
        if q in ("خروج", "exit", "quit"):
            return True
        if q:
            try:
                print("الناتج:", answer(q))
            except (OSError, ValueError) as e:
                print(f"✗ {e}")


def _ready(model, x) -> dict:
    """The inputs where the model is, in its own kind of numbers."""
    p = next(p for p in model.parameters() if p.is_floating_point())
    return {k: v.to(p.device, p.dtype if v.is_floating_point() else v.dtype) for k, v in x.items()}


@torch.no_grad()
def _write(model, companion, x, max_new: int) -> str:
    x = _ready(model, x)
    if getattr(model.config, "is_encoder_decoder", False):
        ids = model.generate(**x, max_new_tokens=max_new)
    else:                                                              # one letter for every moment (wav2vec2 ...)
        ids = model(**x).logits.argmax(-1)
    return companion.batch_decode(ids, skip_special_tokens=True)[0].strip()


@torch.no_grad()
def _classes(model, x) -> str:
    y = model(**_ready(model, x)).logits[0].float()
    p = y.softmax(-1) if len(y) > 1 else y
    names = getattr(model.config, "id2label", None) or {}
    return " · ".join(f"{names.get(int(i), int(i))} {float(p[i]) * 100:.0f}%" for i in p.argsort(descending=True)[:3])


def _look(companion, path: str):
    from .images import open_picture
    if not Path(path).is_file():
        raise FileNotFoundError(f"لا يوجد ملف {path}")
    return companion(images=open_picture(path), return_tensors="pt")


@torch.no_grad()
def _alike(model, companion, q: str) -> str:
    parts = [p.strip() for p in q.split("|") if p.strip()]
    if len(parts) < 2:
        raise ValueError("اكتب جملتين وبينهما العلامة |  وسأقول لك مدى تشابه معناهما")
    x = [first_tensor(model(**_ready(model, companion(p, truncation=True, return_tensors="pt"))))[0].float().mean(0) for p in parts[:2]]
    return f"تشابه المعنى {float(torch.nn.functional.cosine_similarity(x[0], x[1], dim=0)) * 100:.0f}%"


def listen(model, companion, path: str) -> str:
    """What is said in a sound file, half a minute at a time."""
    ear = getattr(companion, "feature_extractor", companion)
    rate = int(getattr(ear, "sampling_rate", None) or artificial.RATE)
    parts = [x for x in read_sound(path, rate).split(30 * rate) if len(x) >= rate // 5]
    return " ".join(_write(model, companion, companion(x.numpy(), sampling_rate=rate, return_tensors="pt"), 400) for x in parts)


def read_sound(path: str, rate: int) -> torch.Tensor:
    """A sound file as numbers from -1 to 1, one channel. Ordinary .wav files need nothing else; for every other kind
    the program ffmpeg is used when it is installed."""
    import io
    import subprocess
    import wave
    file = Path(path).resolve()
    if not file.is_file():
        raise FileNotFoundError(f"لا يوجد ملف {path}")
    try:
        sound = wave.open(str(file), "rb")
    except (wave.Error, EOFError):
        if not shutil.which("ffmpeg"):
            raise ValueError("هذا الملف ليس wav عادياً. حوّله إلى wav، أو ثبّت برنامج ffmpeg") from None
        out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(file), "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le",
                              "-f", "wav", "-"], capture_output=True, stdin=subprocess.DEVNULL)
        if out.returncode or not out.stdout:
            raise ValueError("لم أستطع قراءة ملف الصوت هذا") from None
        sound = wave.open(io.BytesIO(out.stdout), "rb")
    with sound as w:
        channels, width, own = w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = np.frombuffer(w.readframes(w.getnframes()), np.uint8)
    raw = raw[:len(raw) // (width * channels) * width * channels].reshape(-1, channels, width)
    if width == 1:
        x = raw[..., 0].astype(np.float32) / 128 - 1
    else:                                                              # the two highest bytes are enough
        x = raw[..., -2:].copy().view("<i2")[..., 0].astype(np.float32) / 32768
    x = torch.from_numpy(x.mean(1).copy())
    if own != rate and len(x):
        if own > rate:                                                 # remove what the slower rate cannot carry
            k = 2 * (own // rate) + 1
            x = torch.nn.functional.avg_pool1d(x[None, None], k, 1, k // 2)[0, 0]
        x = torch.nn.functional.interpolate(x[None, None], size=max(1, round(len(x) * rate / own)), mode="linear")[0, 0]
    return x
