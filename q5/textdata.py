"""Example text for compressing (calibration) and for measuring quality.

Three sources, mixed evenly:
1. Wikipedia articles in every wanted language, read directly from the Hugging
   Face Hub (only the needed part of the files, a few MB);
2. the same articles dressed up as conversations in the model's own chat format;
3. what the model itself answers to everyday questions, written by the original
   model just before it is compressed: exactly the kind of text it will write
   later. Works without internet and for any language the model speaks.
Any UTF-8 .txt file can take the place of Wikipedia.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from . import native

WIKI = "datasets/wikimedia/wikipedia/20231101.{lang}"
ASK = {"ar": ["حدثني عن {t}", "ما هو {t}؟", "اكتب فقرة قصيرة عن {t}.", "أعطني معلومات عن {t}", "اشرح لي {t} بطريقة بسيطة"],
       "en": ["Tell me about {t}", "What is {t}?", "Write a short paragraph about {t}.", "Give me some facts about {t}",
              "Explain {t} in simple words"]}
EVERYDAY = {
    "ar": ["مرحبا، كيف حالك اليوم؟", "ما هي عاصمة مصر؟", "اكتب رسالة قصيرة أعتذر فيها لصديقي عن التأخير.",
           "كيف أتعلم البرمجة من الصفر؟", "اشرح لي ما هي الجاذبية لطفل عمره عشر سنوات.", "أعطني وصفة سهلة لعمل الخبز في البيت.",
           "كم يساوي 25 ضرب 4؟ اشرح الخطوات.", "ما الفرق بين الفيروس والبكتيريا؟", "اكتب قصة قصيرة عن صياد وسمكة.",
           "كيف أنظم وقتي بين العمل والدراسة؟", "ترجم إلى الإنجليزية: أنا أحب قراءة الكتب في المساء.",
           "ما هي فوائد شرب الماء؟", "اكتب برنامج بايثون يطبع الأعداد من 1 إلى 10.", "لماذا السماء زرقاء؟",
           "أعطني خمس أفكار لمشروع تجاري صغير.", "كيف أكتب سيرة ذاتية جيدة؟", "ما هي أعراض نزلة البرد وكيف أتعامل معها؟",
           "لخص لي فكرة عن تاريخ السودان.", "ما الأفضل للمبتدئ: الجري أم المشي؟", "اكتب بيتين من الشعر عن الوطن.",
           "كيف يعمل محرك السيارة؟", "إزيك، عندي امتحان بكرة وخايف، أعمل شنو؟", "عايز أتعلم الإنجليزي بسرعة، أبدأ من وين؟",
           "ما هي أركان الإسلام؟", "اذكر ثلاث دول في أمريكا الجنوبية مع عواصمها.", "كيف أحفظ الطعام بدون ثلاجة؟"],
    "en": ["Hi! How are you today?", "What is the capital of Japan?", "Write a short email asking my boss for a day off.",
           "How do I learn programming from zero?", "Explain gravity to a ten year old child.", "Give me an easy recipe for bread.",
           "What is 17 times 6? Show the steps.", "What is the difference between a virus and a bacterium?",
           "Write a short story about a fisherman and a talking fish.", "How can I organise my time between work and study?",
           "Translate to French: I like reading books in the evening.", "Write a Python function that reverses a string.",
           "Why is the sky blue?", "Give me five ideas for a small business.", "How do I write a good CV?",
           "Write an SQL query that counts the customers of every city.", "Summarise the causes of the first world war.",
           "What are the symptoms of a cold and what helps?", "Is it better to rent or to buy a house?",
           "Write a poem of four lines about the sea.", "How does a car engine work?", "Give me three tips to sleep better.",
           "Explain what machine learning is in two sentences.", "List three countries in Africa with their capitals.",
           "A train travels 120 km in 2 hours. What is its speed?", "Write a polite answer to an angry customer."]}
# used when there is no internet
OFFLINE = {
    "ar": [("النيل", "النيل أطول أنهار أفريقيا. يلتقي النيل الأبيض والنيل الأزرق في مدينة الخرطوم، ثم يمضي النهر شمالاً "
            "عبر الصحراء حتى يصل إلى البحر المتوسط. عاش الناس على ضفافه آلاف السنين، يزرعون القمح والذرة والبصل، "
            "ويصطادون السمك، وينقلون بضائعهم بالمراكب من مدينة إلى أخرى."),
           ("الماء", "الماء ضروري لكل كائن حي. يتبخر من البحار ثم يصير سحاباً، ثم ينزل مطراً على الأرض، فيسقي الزرع "
            "ويملأ الآبار والأنهار. إذا سخن الماء إلى مئة درجة صار بخاراً، وإذا برد إلى الصفر صار جليداً."),
           ("المدرسة", "المدرسة مكان يتعلم فيه الأطفال القراءة والكتابة والحساب. يشرح المعلم الدرس، ويسأل التلاميذ، "
            "ثم يحلون التمارين معاً. وفي الفسحة يلعبون كرة القدم ويتحدثون مع أصدقائهم.")],
    "en": [("the river", "The river town woke slowly. Fishermen pushed their boats into the brown water while the market "
            "traders laid out onions, dates and bright cloth under wide umbrellas. A teacher walked past the bakery and "
            "bought bread for her students, who would arrive soon with questions about numbers and stars."),
           ("water", "Water is necessary for every living thing. It evaporates from the sea, becomes clouds and falls as "
            "rain, which feeds the fields, the wells and the rivers. At one hundred degrees it turns into steam, and at "
            "zero degrees it becomes ice."),
           ("computers", "A computer follows instructions one after another, very quickly. A program is a list of such "
            "instructions. The memory keeps the numbers the program works with, and the processor adds, compares and "
            "moves them. Without electricity the memory forgets everything, so files are kept on a disk.")]}


def articles(lang: str, groups: int = 1, last: bool = False, min_chars: int = 600) -> List[Tuple[str, str]]:
    """(title, text) of Wikipedia articles; last=True reads another part of the collection (for tests).
    Downloaded once (a few MB), then kept on this computer."""
    kept = native.cache_dir() / f"wiki_{lang}_{'last' if last else 'middle'}_{groups}.json.gz"
    try:
        with gzip.open(kept, "rt", encoding="utf-8") as f:
            found = json.load(f)
    except (OSError, ValueError, EOFError):
        found = _download_articles(lang, groups, last)
        try:
            tmp = kept.with_suffix(f".{os.getpid()}")
            with gzip.open(tmp, "wt", encoding="utf-8") as f:
                json.dump(found, f, ensure_ascii=False)
            os.replace(tmp, kept)
        except OSError:                                                # no room on the disk: download again next time
            pass
    return [(a, b) for a, b in found if len(b) >= min_chars]


def _download_articles(lang: str, groups: int, last: bool) -> List[Tuple[str, str]]:
    from .bootstrap import ensure_extra
    if not ensure_extra(["huggingface_hub", "pyarrow"], ["huggingface_hub", "pyarrow"]):
        raise RuntimeError("pyarrow is missing")
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = sorted(fs.glob(WIKI.format(lang=lang) + "/*.parquet"))
    if not files:
        raise ValueError(f"no text for language {lang!r}")
    out: List[Tuple[str, str]] = []
    with fs.open(files[len(files) // 2], block_size=2 ** 20) as f:
        p = pq.ParquetFile(f)
        n = p.num_row_groups
        for g in range(groups):
            i = n - 1 - g if last else n // 2 + g
            t = p.read_row_group(max(0, min(n - 1, i)), columns=["title", "text"]).to_pydict()
            out += list(zip(t["title"], t["text"]))
    return out


def from_file(path: str) -> List[Tuple[str, str]]:
    """A .txt file, cut into parts at empty lines."""
    text = Path(path).read_text(encoding="utf-8")
    parts, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        cur += para.strip() + "\n\n"
        if len(cur) > 1500:
            parts.append(cur)
            cur = ""
    if cur.strip():
        parts.append(cur)
    return [(" ".join(p.split()[:5]), p) for p in parts]


def _ids(tok, text: str) -> List[int]:
    return list(tok(text, verbose=False).input_ids)


def as_chat(tok, lang: str, items: Sequence[Tuple[str, str]], rng: random.Random, chars: int = 900) -> str:
    """Articles turned into a conversation in the model's own format."""
    turns = []
    for title, text in items:
        cut = text[:chars]
        cut = cut[:max(cut.rfind("."), cut.rfind("\n"), cut.rfind("؟"), chars // 2) + 1]
        turns += [{"role": "user", "content": rng.choice(ASK.get(lang, ASK["en"])).format(t=title)},
                  {"role": "assistant", "content": cut.strip()}]
    return tok.apply_chat_template(turns, tokenize=False)


@torch.no_grad()
def own_answers(model, tok, titles: Dict[str, List[str]], tokens: int, batch: int = 16, new: int = 256, seed: int = 0) -> List[int]:
    """Conversations written by the model itself, about `tokens` words long."""
    rng = random.Random(seed)
    asks = []
    for i in range(-(-tokens // new)):
        g = list(titles)[i % len(titles)]
        t = rng.choice(titles[g]) if titles[g] else ""
        about = ASK.get(g) or ASK["en"]
        asks.append(rng.choice(about).format(t=t) if t and i % 4 == 3 else rng.choice(EVERYDAY.get(g) or EVERYDAY["en"]))
    side, pad = tok.padding_side, tok.pad_token
    dev = next(model.parameters()).device
    out: List[int] = []
    state = torch.get_rng_state()
    torch.manual_seed(seed)
    try:
        tok.padding_side = "left"
        if pad is None:
            tok.pad_token = tok.eos_token
        for a in range(0, len(asks), batch):
            texts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
                     for q in asks[a:a + batch]]
            x = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            y = model.generate(**x, max_new_tokens=new, do_sample=True, temperature=0.8, top_k=40,
                               top_p=1.0, pad_token_id=tok.pad_token_id)   # (top_p would sort the whole dictionary: slow)
            end = {tok.pad_token_id, tok.eos_token_id}
            for used, r in zip(x.attention_mask, y):
                words = r[int((used == 0).sum()):].tolist()            # without the padding on the left
                while words and words[-1] in end:
                    words.pop()
                out += words + [tok.eos_token_id] + _ids_plain(tok, "\n")
    finally:
        tok.padding_side = side
        if pad is None:
            tok.pad_token = None
        torch.set_rng_state(state)
    return out


def _ids_plain(tok, text: str) -> List[int]:
    return list(tok(text, add_special_tokens=False).input_ids)


def build(tok, texts: Dict[str, List[Tuple[str, str]]], n: int, length: int = 512, seed: int = 0, model=None) \
        -> Tuple[List[torch.Tensor], torch.Tensor]:
    """n pieces of `length` tokens, taken in turn from every source and language,
    and how often every word occurs in all of the text."""
    rng = random.Random(seed)
    chat = bool(getattr(tok, "chat_template", None))
    streams = []
    for lang, arts in texts.items():
        arts = list(arts)
        rng.shuffle(arts)
        half = len(arts) // 2 if chat else 0
        if chat:
            ids: List[int] = []
            for a in range(0, max(1, half), 3):
                ids += _ids(tok, as_chat(tok, lang, arts[a:a + 3], rng))
            streams.append(ids)
        streams.append(_ids(tok, "\n\n".join(f"{t}\n\n{x}" for t, x in arts[half:])))
    if chat and model is not None:
        streams.append(own_answers(model, tok, {g: [t for t, _ in a] for g, a in texts.items()},
                                   -(-n // (len(streams) + 1)) * length, seed=seed))
    size = max(len(tok), 1 + max(max(s) for s in streams if s))
    counts = torch.zeros(size, dtype=torch.long)
    for s in streams:                                                  # every stream weighs the same
        c = torch.bincount(torch.tensor(s), minlength=size).double()
        counts += (c / c.sum() * 1_000_000).round().long()
    out = []
    streams = [s for s in streams if len(s) >= 32]
    for i in range(n):
        s = streams[i % len(streams)]
        k = min(length, len(s))
        a = rng.randrange(0, len(s) - k + 1)
        out.append(torch.tensor(s[a:a + k])[None])
    return out, counts


def load(tok, n: int, languages: Sequence[str] = ("ar", "en"), text_file: Optional[str] = None, length: int = 512,
         model=None, log=print) -> Tuple[List[torch.Tensor], torch.Tensor, str]:
    """(samples, word counts, where the text came from). model: also use its own answers."""
    if text_file:
        texts, name = {languages[0]: from_file(text_file)}, Path(text_file).name
    else:
        try:
            texts = {g: articles(g) for g in languages}
            name = "ويكيبيديا (" + "، ".join(languages) + ")"
        except Exception as exc:
            log(f"  تعذّر تحميل النصوص ({type(exc).__name__}: {exc}). سنستخدم نصوصاً قصيرة مدمجة: النتيجة أضعف.")
            texts, name = {g: OFFLINE.get(g, OFFLINE["en"]) for g in languages}, "نصوص مدمجة"
    samples, counts = build(tok, texts, n, length, model=model)
    if model is not None and getattr(tok, "chat_template", None):
        name += " + إجابات النموذج نفسه"
    return samples, counts, name


def test_ids(tok, lang: str, tokens: int) -> torch.Tensor:
    """Text the compressor has never seen."""
    try:
        arts = articles(lang, last=True)
    except Exception:
        arts = OFFLINE.get(lang, OFFLINE["en"])
    ids: List[int] = []
    for t, x in arts:
        ids += _ids(tok, f"{t}\n\n{x[:2000]}\n\n")                     # the beginning of many articles, not all of one
        if len(ids) >= tokens:
            break
    return torch.tensor(ids[:tokens])


@torch.no_grad()
def measure(model, ids: torch.Tensor, length: int = 512) -> Tuple[float, torch.Tensor]:
    """(perplexity = exp(mean loss of the next word): lower is better, the next word the model would choose everywhere)"""
    dev = next(iter(model.parameters())).device
    total, picks = 0.0, []
    for w in ids.split(length):
        if w.numel() < 2:
            break
        lg = model(w[None].to(dev), use_cache=False).logits[0, :-1].float()
        total += float(torch.nn.functional.cross_entropy(lg, w[1:].to(dev), reduction="sum"))
        picks.append(lg.argmax(-1).cpu())
    out = torch.cat(picks) if picks else torch.zeros(0, dtype=torch.long)
    return math.exp(total / max(1, out.numel())), out
