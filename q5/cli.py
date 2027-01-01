"""Commands and the Arabic menu. Imported only after the dependency check passed."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

HERE = Path(__file__).resolve().parent.parent
RUN = "python الملف_التشغيلي.py"
LEVELS = {"دقيق": 4.0, "متوازن": 8 / 3, "صغير": 2.0, "accurate": 4.0, "balanced": 8 / 3, "small": 2.0}


def _level(text: str) -> float:
    if text in LEVELS:
        return LEVELS[text]
    v = float(text)
    if not 1.4 <= v <= 8:
        raise argparse.ArgumentTypeError("بين 1.4 و 8")
    return v


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="الملف_التشغيلي.py", description="Q5 — يصغّر النماذج الجاهزة ويشغّلها وهي مضغوطة")
    p.add_argument("--no-install", action="store_true")
    p.add_argument("--install-cuda", action="store_true")
    sub = p.add_subparsers(dest="command")
    sub.add_parser("test", help="اختبارات الصحة")
    sub.add_parser("info", help="الجهاز وحالة القارئ")
    sub.add_parser("demo", help="تجربة سريعة: يدرّب 7 أنواع شبكات صغيرة ويضغطها أمامك")
    b = sub.add_parser("bench", help="سرعة القارئ على جهازك")
    b.add_argument("--out", default="")

    level = dict(type=_level, default=None, metavar="المستوى", help="دقيق / متوازن / صغير، أو عدد البتات (1.4 إلى 8)")
    c = sub.add_parser("compress", help="ضغط نموذج جاهز من Hugging Face أو من مجلد (محادثة، ترجمة، تصنيف، صوت، رسم صور ...)")
    c.add_argument("model", help="مثال: Qwen/Qwen2.5-0.5B-Instruct")
    c.add_argument("folder", nargs="?", default=None, help="مجلد الناتج")
    c.add_argument("--out", default=None, help="مجلد الناتج")
    c.add_argument("--level", **level)
    c.add_argument("--gb", type=float, default=None, help="حجم الملف المطلوب بالجيجا (بدل المستوى)")
    c.add_argument("--text", default=None, help="ملف .txt فيه نصوص تشبه استعمالك (الافتراضي: ويكيبيديا عربي وإنجليزي)")
    c.add_argument("--languages", default="ar,en")
    c.add_argument("--examples", type=int, default=128, help="عدد مقاطع الأمثلة (أكثر = أدق وأبطأ)")
    c.add_argument("--lesson", type=int, default=0, help="خطوات التعليم بالتقليد في النهاية (0 = بدون)")
    c.add_argument("--beams", type=int, default=32, help="جهد البحث (4 = أسرع، 32 = أدق)")
    c.add_argument("--no-measure", action="store_true", help="لا تقس الجودة قبل وبعد")
    c.add_argument("--images", default=None, help="مجلد صور، لنماذج الصور فقط (بدونه: صور عامة تُنزَّل تلقائياً)")
    c.add_argument("--device", default=None)

    t = sub.add_parser("chat", help="محادثة مع نموذج مضغوط، أو رسم صور لو هو رسّام")
    t.add_argument("folder", nargs="?", default=None)
    t.add_argument("--temperature", type=float, default=0.0)
    t.add_argument("--device", default=None)

    def pictures(q):
        q.add_argument("--images", default=None, help="مجلد فيه صور من نوع صور النموذج. أو photos أو cifar10 أو mnist "
                                                      "(تُنزَّل تلقائياً). بدونه: يختار البرنامج صوراً عامة")
        q.add_argument("--out", default=None, help="اسم الملف الناتج (.q5)")
        q.add_argument("--level", **level)
        q.add_argument("--size", type=int, default=None, help="طول ضلع الصورة")
        q.add_argument("--channels", type=int, default=None)
        q.add_argument("--mean", default=None, help="مثال: 0.485,0.456,0.406")
        q.add_argument("--std", default=None)
        q.add_argument("--examples", type=int, default=512)
        q.add_argument("--lesson", type=int, default=None)
        q.add_argument("--device", default=None)

    u = sub.add_parser("unpack", help="إرجاع نموذج مضغوط إلى ملف عادي يشتغل في أي برنامج")
    u.add_argument("file", help="ملف .q5، أو مجلد نموذج محادثة مضغوط")
    u.add_argument("out", nargs="?", default=None, help="اسم الناتج")
    u.add_argument("--code", default=None, help="ملف AFNN (بايثون) أو مجلد مشروع FAN، لهذين النوعين فقط")

    a = sub.add_parser("afnn", help="ضغط نموذج AFNN المحفوظ من برنامجك")
    a.add_argument("code", help="ملف AFNN (بايثون)")
    a.add_argument("weights", help="ملف النموذج المحفوظ (.pt)")
    pictures(a)
    f = sub.add_parser("fan", help="ضغط نموذج FAN المحفوظ من مشروعك")
    f.add_argument("code", help="مجلد مشروع FAN")
    f.add_argument("weights", help="ملف النموذج المحفوظ (model.pt)")
    pictures(f)
    o = sub.add_parser("own", help="ضغط أي نموذج PyTorch بنيته أنت، أو جاهز من torchvision و timm")
    o.add_argument("--code", default=None, help="ملف بايثون الذي فيه النموذج (لا يُشغَّل التدريب الذي فيه)")
    o.add_argument("--weights", default=None, help="ملف الأوزان المحفوظ (.pt أو .pth أو .safetensors)")
    o.add_argument("--make", default=None, help="العبارة التي تبني النموذج، مثال: \"Net(10)\" أو "
                                                "\"torchvision.models.resnet18(weights='DEFAULT')\". بدونها يبحث البرنامج عنها في --code")
    o.add_argument("--data", default=None, help="ملف مدخلات لنموذج لا يستقبل صوراً: npy أو pt أو csv، كل مدخل في صف")
    o.add_argument("--trust", action="store_true", help="افتح ملف الأوزان حتى لو فيه أوامر بايثون (لملفاتك أنت فقط)")
    pictures(o)
    return p


def cmd_test(a) -> int:
    from .tests import run_all
    return 0 if run_all() else 1


def cmd_info(a=None) -> int:
    import torch

    from . import gpu, layers, native
    lib = layers.reader()
    simd = {512: "AVX-512", 256: "AVX2", 128: "NEON", 0: "عام"}.get(lib.q5_simd() if lib else 0)
    print(f"torch {torch.__version__}")
    print(f"قارئ المعالج: {f'يعمل ✓ ({simd}، {native.n_threads()} خيوط)' if lib else 'غير متاح (لا يوجد مترجم C) — سيُستخدم PyTorch، أبطأ'}")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"كارت الشاشة: {torch.cuda.get_device_name(0)} · الذاكرة {total / 1e9:.1f} جيجا (متاح {free / 1e9:.1f})")
        print(f"قارئ الكارت: {'يعمل ✓' if gpu.available() else 'غير متاح (Triton غير مثبّت): سيُستخدم الفك العادي'}")
        room = total / 1e9 - 1.5
        print("أكبر نموذج محادثة تقريباً يدخل في الكارت (مع ترك 1.5 جيجا للمحادثة):")
        for name, bits in (("بدون ضغط", 16), ("Q5 دقيق", 4.1), ("Q5 متوازن", 2.75), ("Q5 صغير", 2.1)):
            print(f"  {name:<12} {max(0.0, room * 8 / bits):6.1f} مليار رقم")
    else:
        print("كارت الشاشة: لا يوجد كارت NVIDIA — كل شيء يعمل على المعالج")
    return 0


def cmd_demo(a=None) -> int:
    from .engine import Settings
    from .pipeline import compress
    from .tests import accuracy, shapes_data, small_networks, train_small
    x, y = shapes_data(2000, 2)
    data = list(shapes_data(512, 3)[0].split(64))
    print("7 أنواع من الشبكات تتعلّم تمييز 6 أشكال، ثم نضغط كل واحدة:\n")
    print(f"{'الشبكة':<22}{'الحجم قبل':>12}{'بعد':>10}{'أصغر':>8}{'الدقة قبل':>12}{'بعد':>8}")
    for name, m in small_networks().items():
        import torch
        torch.manual_seed(0)
        train_small(m, 150)
        before = accuracy(m, x, y)
        r = compress(m, data, Settings(lesson=32), log=lambda s: None)
        print(f"{name:<22}{r.bytes_before / 1e3:>9.0f} KB{r.bytes_after / 1e3:>7.0f} KB{r.bytes_before / r.bytes_after:>7.1f}x"
              f"{before * 100:>11.1f}%{accuracy(m, x, y) * 100:>7.1f}%", flush=True)
    return 0


def cmd_bench(a) -> int:
    from .bench import run_bench
    run_bench(a.out)
    return 0


def cmd_compress(a) -> int:
    from .hf import compress_hf
    langs = [x.strip() for x in a.languages.split(",") if x.strip()]
    if a.text:
        langs = langs[:1] or ["ar"]
    info = compress_hf(a.model, a.out or a.folder, a.level, a.gb, a.text, langs, a.examples, a.lesson, a.beams,
                       0 if a.no_measure else 4096, a.device, a.images)
    if info.get("kind") == "painter":
        print(f"\nليرسم لك:\n  {RUN} chat \"{info['folder']}\"")
    elif info.get("kind") == "other":
        print(f"\nلاستعماله من بايثون:\n  import q5; model, tok = q5.load_hf(\"{info['folder']}\")")
    else:
        print(f"\nللمحادثة معه:\n  {RUN} chat \"{info['folder']}\"")
    return 0


def saved_models() -> List[Path]:
    from .hf import FILE, MODELS
    found = [p.parent for name in (FILE, "model_index.json") for p in MODELS.glob(f"*/{name}")] if MODELS.exists() else []
    return sorted((p for p in found if not p.name.endswith("-full")), key=lambda p: p.stat().st_mtime)


def cmd_chat(a) -> int:
    from .hf import chat
    folder = a.folder or (saved_models() or [None])[-1]
    if folder is None:
        print(f"لا يوجد نموذج مضغوط بعد. ابدأ بـ:  {RUN} compress Qwen/Qwen2.5-0.5B-Instruct")
        return 1
    chat(folder, a.device, a.temperature)
    return 0


def _numbers(text: Optional[str]):
    return None if not text else tuple(float(x) for x in text.split(","))


def _picture_settings(a) -> dict:
    return dict(bits=a.level or 8 / 3, size=a.size, channels=a.channels, mean=_numbers(a.mean), std=_numbers(a.std),
                examples=a.examples, lesson=a.lesson, device=a.device)


def cmd_own(a) -> int:
    from .images import compress_own
    out = a.out or str(HERE / "models" / "my_model.q5")
    compress_own(a.make, a.images, out, a.code, a.weights, a.trust, data=a.data, **_picture_settings(a))
    print(f"\nلإرجاعه ملفاً عادياً:\n  {RUN} unpack \"{out}\"")
    return 0


def cmd_afnn(a) -> int:
    from .images import compress_afnn
    out = a.out or str(HERE / "models" / (Path(a.weights).stem + ".q5"))
    compress_afnn(a.code, a.weights, a.images, out, **_picture_settings(a))
    print(f"\nلإرجاعه ملفاً عادياً يفتحه برنامج AFNN:\n  {RUN} unpack \"{out}\" --code \"{a.code}\"")
    return 0


def cmd_fan(a) -> int:
    from .images import compress_fan
    out = a.out or str(HERE / "models" / (Path(a.weights).stem + "-fan.q5"))
    compress_fan(a.code, a.weights, a.images, out, **_picture_settings(a))
    print(f"\nلإرجاعه ملفاً عادياً يفتحه مشروع FAN:\n  {RUN} unpack \"{out}\" --code \"{a.code}\"")
    return 0


def cmd_unpack(a) -> int:
    from . import hf, store
    path = Path(a.file)
    if path.is_dir() or (path.name == hf.FILE and (path.parent / "config.json").exists()):
        folder = path if path.is_dir() else path.parent
        name = folder.name[:-3] if folder.name.endswith("-q5") else folder.name
        out = Path(a.out) if a.out else folder.parent / f"{name}-full"
        size = hf.unpack_hf(folder, out)
    else:
        out = Path(a.out) if a.out else path.with_name(path.stem + "-full.pt")
        out.parent.mkdir(parents=True, exist_ok=True)
        kind = store.read_info(path)["info"].get("kind")
        if kind in ("afnn", "fan"):
            if not a.code:
                raise ValueError("هذا نموذج AFNN: أضف ملف برنامجك  --code AFNN0.py" if kind == "afnn" else
                                 "هذا نموذج FAN: أضف مجلد المشروع  --code مجلد_FAN")
            from . import images
            size = getattr(images, f"unpack_{kind}")(str(path), a.code, str(out))
        else:
            import torch
            torch.save(store.unpack(path), out)
            size = out.stat().st_size
    print(f"تم ✓  ملف عادي حجمه {size / 1e6:.1f} ميجا: {out}")
    return 0


COMMANDS = {"test": cmd_test, "info": cmd_info, "demo": cmd_demo, "bench": cmd_bench, "compress": cmd_compress,
            "chat": cmd_chat, "own": cmd_own, "afnn": cmd_afnn, "fan": cmd_fan, "unpack": cmd_unpack}


def _ask(prompt: str, default: str = "") -> str:
    try:
        v = input(prompt + (f" [{default}]" if default else "") + ": ").strip()
    except EOFError:
        v = ""
    return v or default


def _ask_images(any_input: bool = False) -> list:
    where = _ask("مجلد فيه صور من نوع صور النموذج" + ("، أو ملف مدخلات (npy / csv)" if any_input else "")
                 + "  (Enter = صور عامة ننزّلها نحن)")
    if any_input and where and Path(where).is_file():
        return ["--data", where]
    return ["--images", where] if where else []


MENU = """
==================== Q5 ====================
 1) اضغط نموذج جاهز (محادثة، ترجمة، صوت، رسم صور ...)
 2) اتكلم مع نموذج مضغوط، أو خلّيه يرسم
 3) اضغط شبكة صور أو أي شبكة بنيتها انت
 4) اضغط نموذج AFNN أو FAN بتاعك
 5) تجربة سريعة: 7 أنواع شبكات قبل وبعد
 6) سرعة القارئ على جهازك
 7) معلومات الجهاز
 8) اختبار: هل كل شيء سليم؟
 9) رجّع نموذج مضغوط لملف عادي (يشتغل في أي برنامج)
 0) خروج
============================================"""


def interactive() -> int:
    parse = build_parser().parse_args
    while True:
        print(MENU)
        c = _ask("اختيارك", "0")
        try:
            if c == "0":
                return 0
            if c == "1":
                name = _ask("اسم النموذج", "Qwen/Qwen2.5-0.5B-Instruct")
                level = _ask("المستوى: دقيق / متوازن / صغير (اضغط Enter وسيختار البرنامج المناسب)")
                cmd_compress(parse(["compress", name] + (["--level", level] if level else [])))
            elif c == "2":
                have = saved_models()
                for i, m in enumerate(have):
                    print(f"  {i + 1}) {m.name}")
                k = _ask("رقم النموذج أو مجلده", str(len(have)) if have else "")
                cmd_chat(parse(["chat"] + ([str(have[int(k) - 1])] if k.isdigit() and 0 < int(k) <= len(have) else [k] if k else [])))
            elif c == "4":
                code = _ask("ملف AFNN (بايثون)، أو مجلد مشروع FAN")
                kind = "fan" if Path(code).is_dir() else "afnn"
                COMMANDS[kind](parse([kind, code, _ask("ملف النموذج المحفوظ (.pt)")] + _ask_images()))
            elif c == "3":
                code = _ask("ملف بايثون الذي فيه نموذجك (Enter = نموذج جاهز من torchvision)")
                if code:
                    more = ["--code", code, "--weights", _ask("ملف الأوزان المحفوظ (.pt)")]
                    make = _ask("كيف يُبنى؟ مثال: Net(10)  (Enter = يكتشفها البرنامج)")
                else:
                    more, make = [], _ask("العبارة التي تبني النموذج", "torchvision.models.resnet18(weights='DEFAULT')")
                cmd_own(parse(["own"] + more + (["--make", make] if make else []) + _ask_images(True)))
            elif c == "5":
                cmd_demo()
            elif c == "6":
                cmd_bench(parse(["bench"]))
            elif c == "7":
                cmd_info()
            elif c == "8":
                cmd_test(None)
            elif c == "9":
                file = _ask("الملف المضغوط (.q5) أو مجلد نموذج المحادثة", str((saved_models() or [""])[-1]))
                code = "" if Path(file).is_dir() else _ask("ملف AFNN بايثون أو مجلد FAN (اتركه فارغاً لو النموذج نوع آخر)")
                cmd_unpack(parse(["unpack", file] + (["--code", code] if code else [])))
            else:
                print("اختيار غير معروف.")
        except SystemExit:
            pass
        except KeyboardInterrupt:
            print("\nأُوقف.")
        except Exception as exc:
            print(f"\n✗ خطأ: {type(exc).__name__}: {exc}")


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.command:
        return interactive()
    try:
        return COMMANDS[args.command](args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"\n✗ {exc}")
        return 1
