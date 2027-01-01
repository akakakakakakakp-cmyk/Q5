"""Ready-made models from Hugging Face (or a folder on this computer): chat models here, models that paint pictures in
painters.py, all others in anyhf.py.

    compress_hf("Qwen/Qwen2.5-0.5B-Instruct")            compress once; saved as a folder with one .q5 file
    model, tok = load_hf("models/Qwen2.5-0.5B-Instruct-q5")
    chat("models/Qwen2.5-0.5B-Instruct-q5")

Loading never builds the full-size weights: the empty skeleton of the model is
filled directly with the packed bytes.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import torch

from . import experts, painters, store, textdata
from .engine import Settings, cpu_flag, free_memory

FILE = "model.q5"
INFO = "q5_info.json"
MODELS = Path(__file__).resolve().parent.parent / "models"


def require_hf(source=None):
    """The library of ready-made models, installed when it is missing. source: the model it is needed for."""
    from .bootstrap import ensure_extra, has
    need = ["transformers", "accelerate", "safetensors"]
    if not ensure_extra(need, need):
        raise SystemExit("تعذّر تثبيت transformers / accelerate / safetensors.")
    if source is not None and _old_tokenizer(source):
        small = ["sentencepiece", "google.protobuf"]
        if not all(has(m) for m in small):
            ensure_extra(["sentencepiece", "protobuf"], small)
            for m in [m for m in sys.modules if m.split(".")[0] == "transformers"]:    # it only looks for them when it starts
                del sys.modules[m]
    import transformers
    transformers.utils.logging.set_verbosity_error()
    return transformers


def _old_tokenizer(source) -> bool:
    """Does this model (a folder or a name on the hub) keep its words in a file that needs two more small libraries?
    Mostly translation models."""
    try:
        if Path(source).is_dir():
            names = [p.name for p in Path(source).iterdir()]
        else:
            from huggingface_hub import HfApi
            names = HfApi().list_repo_files(str(source))
    except Exception:                                                  # no internet: the tokenizer itself will complain
        return False
    return "tokenizer.json" not in names and any("/" not in n and n.endswith((".spm", ".model")) for n in names)


def _dtype_kw(dtype) -> dict:
    """transformers >= 4.56 calls it `dtype`; older versions `torch_dtype`."""
    import transformers
    nums = [int(x) for x in transformers.__version__.split(".")[:2] if x.isdigit()]
    return {"dtype": dtype} if tuple(nums) >= (4, 56) else {"torch_dtype": dtype}


def model_class(tf, config):
    """(the class that loads this model, is it a chat model?)"""
    name = (config.architectures or ["ForCausalLM"])[0]
    if name.endswith(("ForCausalLM", "LMHeadModel")):
        return tf.AutoModelForCausalLM, True
    cls = getattr(tf, name, None)
    if cls is None:
        raise ValueError(f"نوع هذا النموذج ({name}) غير معروف في نسخة transformers الموجودة عندك. جرّب: pip install -U transformers")
    # chat models that can also see pictures: their language part is packed, their eyes stay as they are
    sees = name.endswith("ForConditionalGeneration") and hasattr(config, "text_config") and not getattr(config, "is_encoder_decoder", False)
    return cls, sees and hasattr(config, "vision_config")


def _config(tf, model_id):
    try:
        return tf.AutoConfig.from_pretrained(model_id)
    except (OSError, ValueError) as e:
        raise ValueError(f"لا أستطيع قراءة إعدادات النموذج {model_id}: {str(e).splitlines()[0][:200]}\n"
                         "  (لنماذج الصور من مكتبة timm استعمل:  own --make \"timm.create_model('hf_hub:الاسم', pretrained=True)\")") from e


def _skeleton(tf, config, dtype) -> torch.nn.Module:
    """The architecture without any numbers."""
    from accelerate import init_empty_weights
    cls, _ = model_class(tf, config)
    with init_empty_weights(include_buffers=False):
        if cls is tf.AutoModelForCausalLM:
            return cls.from_config(config, **_dtype_kw(dtype))
        return cls(config).to(dtype)


def _companion(tf, folder):
    """The part that turns text, pictures or sound into numbers for the model (its tokenizer, or a "processor" that
    contains one)."""
    for auto in ("AutoProcessor", "AutoTokenizer", "AutoImageProcessor", "AutoFeatureExtractor"):
        try:
            return getattr(tf, auto).from_pretrained(folder)
        except Exception:
            continue
    return None


def tokenizer_of(companion):
    return companion if hasattr(companion, "convert_tokens_to_ids") else getattr(companion, "tokenizer", companion)


def best_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def best_dtype(device: str) -> torch.dtype:
    if device == "cuda":
        # is_bf16_supported() says yes on old cards (it emulates), but cuBLAS refuses bf16 matrix products
        # below compute capability 8.0, and fp16 products below 7.0 (e.g. Maxwell sm_50): use what really runs
        major = torch.cuda.get_device_capability()[0]
        return torch.bfloat16 if major >= 8 else torch.float16 if major >= 7 else torch.float32
    return torch.bfloat16 if cpu_flag("avx512_bf16") or cpu_flag("amx_bf16") else torch.float32


def _fits(n_bytes: float) -> bool:
    return torch.cuda.is_available() and n_bytes < torch.cuda.mem_get_info()[0] * 0.8


def bits_for_size(model, gigabytes: float) -> float:
    """Bits per weight that give a file of about this size."""
    from . import targets
    from .pipeline import model_bytes
    from .lm import find_blocks, head_and_table
    head, table, tied = head_and_table(model)
    big = {id(m.weight): m.weight for m in targets.find(find_blocks(model)[1]).values()}
    for m in (table, None if tied else head):
        if m is not None:
            big[id(m.weight)] = m.weight
    n = sum(w.numel() for w in big.values())
    rest = model_bytes(model) - sum(w.numel() * w.element_size() for w in big.values())
    bits = (gigabytes * 1e9 - rest) * 8 / n - 0.03                    # 0.03: scales, signs, rates
    if not 1.4 <= bits <= 8:
        raise ValueError(f"الحجم المطلوب غير ممكن لهذا النموذج: يحتاج {bits:.2f} بت لكل رقم، والممكن من 1.4 إلى 8")
    return bits


def compress_hf(model_id: str, out_dir: Optional[str] = None, bits: Optional[float] = None, gigabytes: Optional[float] = None,
                text: Optional[str] = None, languages: Sequence[str] = ("ar", "en"), examples: int = 128,
                lesson: int = 0, beams: int = 32, measure: int = 4096, device: Optional[str] = None,
                images: Optional[str] = None, log: Callable[[str], None] = print) -> dict:
    """bits: average size of one number (4 = most exact, 2.67 = balanced, 2 = smallest), or ask for a file size.
    Default: 4 for small models (they have nothing to spare), 2.67 from two billion numbers on.
    measure: words (tokens) of unseen text per language used to compare before and after; 0 = skip.
    images: a folder of pictures, only for models that look at pictures."""
    tf = require_hf(model_id)
    from .lm import compress_lm
    device = device or best_device()
    dtype = best_dtype(device)
    out = Path(out_dir or MODELS / (Path(model_id).name + "-q5"))
    try:
        config = _config(tf, model_id)
    except ValueError:
        if painters.team(model_id) is None:
            raise
        return painters.compress_painter(model_id, out, bits, gigabytes, examples, min(beams, 16), device, log)
    cls, chat_model = model_class(tf, config)
    if not chat_model:
        from .anyhf import compress_other
        return compress_other(tf, cls, model_id, out, bits, languages, text, images, 4 * examples, lesson, min(beams, 16), device,
                              lambda model, info: save_hf(model, _companion(tf, model_id), out, info), log)
    log(f"1) تحميل النموذج الأصلي: {model_id}")
    tok = tf.AutoTokenizer.from_pretrained(model_id)
    # an ordinary processor computes in 32 bits. If the whole model does not fit that way, its numbers stay on the disk
    # in the form they were published in, and only the block that is being worked on is converted
    large = device == "cpu" and dtype == torch.float32 and \
        4 * sum(p.numel() for p in _skeleton(tf, config, torch.bfloat16).parameters()) > 0.65 * free_memory()
    # old cards compute in 32 bits on the GPU, but a 32-bit copy of a big model does not fit in the computer's memory
    # (3B -> 12 GB): keep it in 16 bits while it waits on the CPU; the packed result is converted after compression
    load = torch.bfloat16 if device == "cuda" and dtype == torch.float32 else dtype
    model = cls.from_pretrained(model_id, low_cpu_mem_usage=True, **_dtype_kw("auto" if large else load)).eval()
    if large:
        log("   النموذج أكبر من ذاكرة جهازك: سنقرأه من القرص قطعة قطعة (أبطأ، لكنه يشتغل)، وبدون قياس الجودة")
        measure = 0
    experts.split_checked(model, lambda m: m(torch.arange(3, 35)[None], use_cache=False).logits)
    params = sum(p.numel() for p in model.parameters())
    before = params * 2                                               # as usually published: 16 bits per number
    whole = device == "cuda" and _fits(before * 1.5)
    if whole:
        model.to(device)
    if gigabytes:
        bits = bits_for_size(model, gigabytes)
    elif bits is None:
        bits = 4.0 if params < 2e9 else 8 / 3
    log(f"   {params / 1e9:.2f} مليار رقم، الحجم {before / 1e9:.2f} جيجا. الهدف: {bits:.2f} بت لكل رقم بدل 16")

    log("2) نصوص الأمثلة")
    writes = whole or (params < 2e9 and not large)                    # a large model on the processor writes too slowly
    samples, counts, name = textdata.load(tok, examples, languages, text, model=model if writes else None, log=log)
    log(f"   {len(samples)} مقطع من {name}")
    tests = {g: textdata.test_ids(tok, g, measure) for g in languages} if measure else {}
    first = {g: textdata.measure(model, ids) for g, ids in tests.items()}

    log("3) الضغط")
    rep = compress_lm(model, samples, Settings(bits=bits, beams=beams, lesson=lesson), counts, device=device, log=log,
                      work=dtype if large else None)
    info = {"model": model_id, "parameters": params, "bits": bits, "examples": len(samples), "text": name,
            "bytes_before": before, "quality": {}, "seconds": round(rep.seconds)}
    # save first: hours of compression must never be lost to a failure in the measurement below
    info["bytes_after"] = save_hf(model, _companion(tf, model_id) or tok, out, info)
    quality = {}
    try:
        if device == "cuda":
            model.to(dtype)                                            # what this card can really compute in
            model.to(device)
        for g, ids in tests.items():
            ppl, picks = textdata.measure(model, ids)
            quality[g] = {"before": first[g][0], "after": ppl,
                          "same_word": float((picks == first[g][1]).float().mean())}
    except Exception as exc:                                           # the packed model is already saved
        log(f"   تعذّر قياس الجودة بعد الضغط: {exc!r}")
    if quality:
        info["quality"] = quality
        (Path(out) / INFO).write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    log("4) النتيجة")
    log(f"   الحجم: {before / 1e6:.0f} ميجا ← {info['bytes_after'] / 1e6:.0f} ميجا  (أصغر {before / info['bytes_after']:.1f} مرة)")
    for g, q in quality.items():
        log(f"   على نص لم يره من قبل [{g}]: يختار نفس كلمة الأصلي {q['same_word'] * 100:.0f}% من المرات · "
            f"الحيرة (كل ما قلّت أحسن): {q['before']:.2f} ← {q['after']:.2f}")
    log(f"   المجلد: {out}")
    return dict(info, folder=str(out))


def save_hf(model, tok, folder, info: Optional[dict] = None) -> int:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(out)
    if getattr(model, "generation_config", None) is not None:
        try:
            model.generation_config.save_pretrained(out)
        except Exception:                                             # some published settings fail their own check
            pass
    if tok is not None:
        tok.save_pretrained(out)
    size = store.save(model, out / FILE, info)
    (out / INFO).write_text(json.dumps(dict(info or {}, bytes_after=size), indent=2, ensure_ascii=False), encoding="utf-8")
    return size


def load_hf(folder, device: Optional[str] = None) -> Tuple[torch.nn.Module, object]:
    """(the packed model, its tokenizer or processor)"""
    if painters.team(folder):
        return painters.load(folder, device), None
    tf = require_hf(folder)
    folder = Path(folder)
    if not (folder / FILE).exists():
        raise FileNotFoundError(f"لا يوجد ملف {FILE} في {folder}")
    device = device or best_device()
    config = _config(tf, folder)
    dtype = best_dtype(device) if model_class(tf, config)[1] else torch.float32      # pictures and sounds come in 32 bits
    model = _skeleton(tf, config, dtype)
    store.load(model, folder / FILE)
    empty = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t is not None and t.is_meta]
    if empty:
        raise RuntimeError(f"أجزاء من النموذج لم تُحمَّل: {empty[:5]}")
    from . import layers
    for p in model.parameters():                                       # what was not packed: norms and the like
        if p.is_floating_point() and p.dtype != dtype:
            p.data = p.data.to(dtype)
    for m in model.modules():
        if isinstance(m, layers.QEmbedding):
            m.out_dtype = dtype
    try:
        model.generation_config = tf.GenerationConfig.from_pretrained(folder)
    except Exception:
        pass
    return model.to(device).eval(), _companion(tf, folder)


def unpack_hf(folder, out) -> int:
    """A packed model back to the ordinary form that other programs read. Returns its size in bytes."""
    if painters.team(folder):
        return painters.unpack(folder, out)
    tf = require_hf()
    folder, out = Path(folder), Path(out)
    model = _skeleton(tf, _config(tf, folder), torch.bfloat16)
    unknown = model.load_state_dict(store.unpack(folder / FILE, torch.bfloat16), strict=False, assign=True).unexpected_keys
    model.tie_weights()
    empty = [n for n, p in model.named_parameters() if p.is_meta]
    if empty or unknown:
        raise RuntimeError(f"الملف لا يطابق هذا النموذج. ناقص: {empty[:4]}  زائد: {unknown[:4]}")
    try:
        model.generation_config = tf.GenerationConfig.from_pretrained(folder)
    except Exception:
        pass
    model.save_pretrained(out)
    for f in folder.iterdir():                                         # its words, and how pictures and sounds are prepared
        if f.is_file() and f.name not in (FILE, INFO) and not (out / f.name).exists():
            shutil.copy(f, out / f.name)
    return sum(f.stat().st_size for f in out.glob("*.safetensors"))


# ---------------------------------------------------------------------------
# talking
# ---------------------------------------------------------------------------
class Talker:
    """Keeps a conversation going. Uses the C engine when it can run this model, else PyTorch."""

    def __init__(self, model, tok, temperature: float = 0.0, system: Optional[str] = None, max_new: int = 400):
        tok = tokenizer_of(tok)
        self.model, self.tok, self.temperature, self.max_new = model, tok, temperature, max_new
        self.turns: List[dict] = [{"role": "system", "content": system}] if system else []
        self.fast, self.reason = None, "اختياري"
        self.fed: List[int] = []
        if not os.environ.get("Q5_NO_FASTCHAT"):
            from . import fastchat
            self.reason = fastchat.why_not(model) or ""
            if not self.reason:
                fast = fastchat.FastChat(model)
                d = fast.difference(tok("سؤال وجواب. One question and one answer: 1 2 3").input_ids)
                if d < 0.15:
                    self.fast = fast
                else:                                                  # never trust it blindly
                    self.reason = f"self-check failed ({d:.3f})"
        g = getattr(model, "generation_config", None)
        stop = getattr(g, "eos_token_id", None)
        stop = [stop] if isinstance(stop, int) else list(stop or [])
        self.stop = {x for x in stop + [tok.eos_token_id] if x is not None}
        self.repetition = float(getattr(g, "repetition_penalty", None) or 1.0)
        self.speed = self.first = 0.0

    def _ids(self) -> List[int]:
        if getattr(self.tok, "chat_template", None):
            text = self.tok.apply_chat_template(self.turns, tokenize=False, add_generation_prompt=True)
            return list(self.tok(text, add_special_tokens=False).input_ids)
        return list(self.tok("\n".join(t["content"] for t in self.turns)).input_ids)

    @torch.no_grad()
    def ask(self, question: str, show: Optional[Callable[[str], None]] = None) -> str:
        self.turns.append({"role": "user", "content": question})
        ids = self._ids()
        words: List[int] = []
        times: List[float] = []
        shown = 0

        def on_word(w: int) -> None:
            nonlocal shown
            times.append(time.time())
            words.append(w)
            if show:
                text = self.tok.decode(words, skip_special_tokens=True)
                if not text.endswith("\ufffd"):                       # one letter can be spread over several words
                    show(text[shown:])
                    shown = len(text)

        t0 = time.time()
        if self.fast is not None:
            same = 0                                                   # the part of the conversation it still remembers
            while same < min(len(self.fed), len(ids) - 1) and self.fed[same] == ids[same]:
                same += 1
            self.fast.pos = same
            self.fast.generate(ids[same:], self.max_new, self.stop, self.temperature, repetition=self.repetition,
                               on_word=on_word, history=ids[:same])
            self.fed = (ids + words)[:self.fast.pos]
        else:
            self._with_torch(ids, on_word)
        self.first = times[0] - t0 if times else 0.0
        self.speed = (len(times) - 1) / max(1e-9, times[-1] - times[0]) if len(times) > 1 else 0.0
        text = self.tok.decode(words, skip_special_tokens=True).strip()
        self.turns.append({"role": "assistant", "content": text})
        return text

    def _with_torch(self, ids: List[int], on_word: Callable[[int], None]) -> None:
        import numpy as np

        from .fastchat import pick
        dev = next(iter(self.model.parameters())).device
        rng = np.random.default_rng()
        x, past, seen = torch.tensor([ids], device=dev), None, list(ids)
        for _ in range(self.max_new):
            out = self.model(x, past_key_values=past, use_cache=True)
            past = out.past_key_values
            w = pick(out.logits[0, -1].float().cpu().numpy(), self.temperature, 0.9, 40, self.repetition, seen, rng)
            if w in self.stop:
                break
            seen.append(w)
            on_word(w)
            x = torch.tensor([[w]], device=dev)

    def forget(self) -> None:
        self.turns = [t for t in self.turns if t["role"] == "system"]


def chat(folder, device: Optional[str] = None, temperature: float = 0.0) -> None:
    if painters.team(folder):
        return painters.talk(folder, device)
    t0 = time.time()
    model, tok = load_hf(folder, device)
    if getattr(model.config, "is_encoder_decoder", False) or not model.can_generate() or model.main_input_name != "input_ids":
        from .anyhf import try_out
        if not try_out(model, tok):
            raise ValueError(f"هذا نموذج {type(model).__name__}، ولا توجد له تجربة جاهزة هنا. استعمله من بايثون:  "
                             f"model, tok = q5.load_hf({str(folder)!r})")
        return
    talk = Talker(model, tok, temperature)
    size = (Path(folder) / FILE).stat().st_size
    print(f"جاهز خلال {time.time() - t0:.1f} ثانية · حجم الملف {size / 1e6:.0f} ميجا · "
          + ("المحرّك السريع (C) يعمل" if talk.fast is not None else f"مسار PyTorch العادي ({talk.reason})"))
    print("اكتب سؤالك.  «جديد» = محادثة جديدة ، «خروج» = إنهاء")
    while True:
        try:
            q = input("\nأنت: ").strip()
        except EOFError:
            break
        if q in ("خروج", "exit", "quit"):
            break
        if not q:
            continue
        if q in ("جديد", "new"):
            talk.forget()
            print("بدأنا من جديد.")
            continue
        print("النموذج: ", end="", flush=True)
        try:
            talk.ask(q, lambda s: print(s, end="", flush=True))
        except KeyboardInterrupt:
            talk.turns.pop()
            talk.fed = []
            print(" [أُوقف]")
            continue
        print(f"\n[{talk.speed:.1f} كلمة/ثانية، أول كلمة بعد {talk.first:.2f} ثانية]")
