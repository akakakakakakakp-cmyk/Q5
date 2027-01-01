"""Automatic dependency check + install. Standard library only (runs before torch exists).

Order of decisions (each step only happens if the previous one did not solve it):
  1. The current Python already has working torch + torchvision + numpy  -> run.
  2. The project's own .venv has them                                    -> re-run inside it.
  3. Another Python on this machine has them (conda, PATH, ...)          -> re-run with it.
  4. Install automatically:
       - into the current environment if it is a venv/conda env we may write to,
       - otherwise into a project-local .venv (never with --break-system-packages),
       - the right PyTorch build for the machine (CUDA by driver version, CPU-only
         when there is no NVIDIA GPU, which saves ~2 GB on Linux),
       - with uv when available (much faster), else pip, keeping pip's cache,
       - torch and torchvision always from the same source; a missing torchvision
         is matched to the torch already installed instead of re-downloading torch.
     Then re-run in a fresh process and verify.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_DIR = Path(__file__).resolve().parent.parent
VENV_DIR = PROJECT_DIR / ".venv"
DEPTH_ENV = "_Q5_BOOTSTRAP_DEPTH"
MIN_PY = (3, 9)
MIN_TORCH = (2, 1)          # register_post_accumulate_grad_hook
PT_INDEX = "https://download.pytorch.org/whl/"

VC_LINK = "https://aka.ms/vs/17/release/vc_redist.x64.exe"

LIBRARY_CODE = r"""
import os, site, sys
if os.name == "nt":                      # where the package msvc-runtime puts Microsoft's own libraries
    for d in (sys.prefix, sys.base_prefix, site.getuserbase()):
        try:
            os.add_dll_directory(d)
        except OSError:
            pass
"""
PROBE_CODE = LIBRARY_CODE + r"""
import importlib, json
out = {"mods": {}, "compat": None, "cuda": None, "torch_cuda": None, "mps": None, "error": None, "broken": []}
for m in ("torch", "torchvision", "numpy"):
    try:
        out["mods"][m] = getattr(importlib.import_module(m), "__version__", "?")
    except Exception as e:
        out["mods"][m] = None
        text = f"{m}: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
        if isinstance(e, ModuleNotFoundError) and e.name == m:       # simply not there
            out["error"] = out["error"] or text
        else:                                                        # there, but it does not work
            out["error"] = text if not out["broken"] else out["error"]
            out["broken"].append(m)
if out["mods"].get("torch"):
    import torch
    out["cuda"] = bool(torch.cuda.is_available())
    out["torch_cuda"] = torch.version.cuda
    try:
        out["mps"] = bool(torch.backends.mps.is_available())
    except Exception:
        out["mps"] = False
if out["mods"].get("torch") and out["mods"].get("torchvision"):
    try:
        import torch, torchvision
        torchvision.ops.nms(torch.tensor([[0., 0., 1., 1.]]), torch.tensor([0.9]), 0.5)
        out["compat"] = True
    except Exception as e:
        out["compat"] = False
        out["error"] = f"torchvision ops: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
        out["broken"].append("torchvision")
print("Q5PROBE" + json.dumps(out))
"""
QUICK_CODE = ("import importlib.util as u, sys; "
              "sys.exit(0 if all(u.find_spec(m) for m in ('torch', 'torchvision', 'numpy')) else 1)")


def say(msg: str = "") -> None:
    print(msg, flush=True)


def setup_console() -> None:
    """Arabic text must not crash old Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    try:
        if not sys.stdin.isatty():                                     # questions from a file: always UTF-8
            sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# facts about the machine
# ---------------------------------------------------------------------------
def _version_tuple(text: Optional[str], n: int = 2) -> Optional[Tuple[int, ...]]:
    if not text:
        return None
    nums = re.findall(r"\d+", text.split("+")[0])
    if len(nums) < n:
        return None
    return tuple(int(x) for x in nums[:n])


def system_info() -> Dict[str, object]:
    info: Dict[str, object] = {
        "os": platform.system(), "os_release": platform.release(), "arch": platform.machine(),
        "python": platform.python_version(), "executable": sys.executable,
        "gpu": None, "driver": None, "vram": None, "cuda_driver": None,
    }
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            q = subprocess.run([smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=10)
            line = q.stdout.strip().splitlines()[0] if q.stdout.strip() else ""
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                info["gpu"], info["driver"], info["vram"] = parts[:3]
            full = subprocess.run([smi], capture_output=True, text=True, timeout=10).stdout
            m = re.search(r"CUDA Version:\s*([\d.]+)", full)
            if m:
                info["cuda_driver"] = m.group(1)
        except Exception:
            pass
    return info


def print_report(info: Dict[str, object]) -> None:
    say("=" * 70)
    say("Q5 — فحص المكتبات والجهاز")
    say("=" * 70)
    say(f"النظام        : {info['os']} {info['os_release']} ({info['arch']})")
    say(f"Python        : {info['python']}  ←  {info['executable']}")
    if info["gpu"]:
        say(f"كارت الشاشة   : {info['gpu']}  (VRAM {info['vram']}, تعريف {info['driver']}, "
            f"CUDA يدعم حتى {info['cuda_driver'] or '?'})")
    elif info["os"] == "Darwin" and info["arch"] == "arm64":
        say("كارت الشاشة   : Apple Silicon (سيُستخدم MPS لو متاح)")
    else:
        say("كارت الشاشة   : لا يوجد كارت NVIDIA (الحساب سيكون على المعالج CPU)")


# ---------------------------------------------------------------------------
# probing interpreters
# ---------------------------------------------------------------------------
def probe(python: str, timeout: int = 120) -> Optional[Dict[str, object]]:
    try:
        r = subprocess.run([python, "-c", PROBE_CODE], capture_output=True, text=True, timeout=timeout,
                           cwd=str(Path.home()))
    except Exception:
        return None
    for line in r.stdout.splitlines():
        if line.startswith("Q5PROBE"):
            try:
                return json.loads(line[len("Q5PROBE"):])
            except json.JSONDecodeError:
                return None
    return None


def is_good(p: Optional[Dict[str, object]]) -> bool:
    if not p or not all(p["mods"].get(m) for m in ("torch", "torchvision", "numpy")) or not p["compat"]:
        return False
    v = _version_tuple(p["mods"]["torch"])
    return v is not None and v >= MIN_TORCH


def lacks_windows_runtime(p: Optional[Dict[str, object]]) -> bool:
    """Windows: a library is installed, but one of Microsoft's own files that it needs is missing or too old."""
    return bool(os.name == "nt" and p and p.get("broken")
                and any(w in (p.get("error") or "") for w in ("DLL", ".dll", "WinError")))


def describe(p: Optional[Dict[str, object]]) -> None:
    if p is None:
        say("  ✗ تعذّر تشغيل فحص المكتبات على هذا المفسّر")
        return
    for m in ("torch", "torchvision", "numpy"):
        v = p["mods"].get(m)
        say(f"  {'✓' if v else '✗'} {m:<12} {v or 'غير مثبت أو لا يعمل'}")
    if p["mods"].get("torch"):
        v = _version_tuple(p["mods"]["torch"])
        if v is not None and v < MIN_TORCH:
            say(f"  ✗ إصدار torch قديم ({p['mods']['torch']})، المطلوب {MIN_TORCH[0]}.{MIN_TORCH[1]} أو أحدث")
        say(f"    CUDA متاحة في torch: {p['cuda']}" + (f" (مبني على CUDA {p['torch_cuda']})" if p["cuda"] else ""))
    if p["compat"] is False:
        say("  ✗ torch و torchvision غير متوافقين مع بعض")
    if p.get("error"):
        say(f"    تفاصيل: {p['error']}")


def _venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _same(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.realpath(a) == os.path.realpath(b)


def candidate_pythons() -> List[str]:
    home = Path.home()
    roots = [os.environ.get("CONDA_PREFIX", "")]
    for name in ("anaconda3", "miniconda3", "miniforge3", "mambaforge", "micromamba", ".conda"):
        roots.append(str(home / name))
    roots += ["/opt/conda", "/opt/anaconda3", "/opt/miniconda3", "/opt/miniforge3"]
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA", "")
        roots += [str(Path(local) / "anaconda3"), str(Path(local) / "miniconda3"), r"C:\ProgramData\anaconda3",
                  r"C:\ProgramData\miniconda3"]
    exes: List[str] = []
    for r in filter(None, roots):
        rp = Path(r)
        if not rp.is_dir():
            continue
        exes.append(str(rp / ("python.exe" if os.name == "nt" else "bin/python")))
        envs = rp / "envs"
        if envs.is_dir():
            for e in sorted(envs.iterdir()):
                exes.append(str(e / ("python.exe" if os.name == "nt" else "bin/python")))
    for d in os.environ.get("PATH", "").split(os.pathsep):
        for name in ("python3", "python", "python.exe", "python3.exe"):
            exes.append(os.path.join(d, name))
    seen, out = set(), []
    for e in exes:
        if not (os.path.isfile(e) and os.access(e, os.X_OK)):
            continue
        real = os.path.realpath(e)
        if real in seen or _same(e, sys.executable):
            continue
        seen.add(real)
        out.append(e)
    return out


def find_other_python(want_cuda: bool) -> Optional[Tuple[str, Dict[str, object]]]:
    """First interpreter with a working install (one with CUDA preferred when there is a GPU)."""
    fallback = None
    for exe in candidate_pythons():
        try:
            if subprocess.run([exe, "-c", QUICK_CODE], capture_output=True, timeout=20).returncode != 0:
                continue
        except Exception:
            continue
        p = probe(exe)
        if not is_good(p):
            continue
        if not want_cuda or p["cuda"]:
            return exe, p
        fallback = fallback or (exe, p)
    return fallback if not want_cuda else None


# ---------------------------------------------------------------------------
# installing
# ---------------------------------------------------------------------------
def torch_index_candidates(info: Dict[str, object]) -> List[Optional[str]]:
    """Where to get torch for this machine, best first. None means PyPI."""
    system = info["os"]
    if system == "Darwin":
        return [None]
    cuda = _version_tuple(info.get("cuda_driver")) if info.get("gpu") else None
    if cuda is None:
        # Linux PyPI wheels bundle ~2 GB of CUDA libraries; the CPU index avoids that.
        return [PT_INDEX + "cpu", None] if system == "Linux" else [None, PT_INDEX + "cpu"]
    table = [((13, 2), "cu132"), ((13, 0), "cu130"), ((12, 9), "cu129"), ((12, 8), "cu128"), ((12, 6), "cu126"),
             ((12, 4), "cu124"), ((12, 1), "cu121"), ((11, 8), "cu118")]
    tags = [tag for need, tag in table if cuda >= need][:3]
    if not tags:
        say(f"  تنبيه: تعريف كارت الشاشة قديم (CUDA {info.get('cuda_driver')}). سيُثبَّت torch للمعالج فقط. "
            "حدّث التعريف لاستخدام كارت الشاشة.")
        return [PT_INDEX + "cpu", None] if system == "Linux" else [None, PT_INDEX + "cpu"]
    return [PT_INDEX + t for t in tags] + [None]


def _torch_build_index(torch_version: str) -> Optional[str]:
    local = torch_version.split("+")[1] if "+" in torch_version else ""
    if local.startswith("cu") or local == "cpu" or local.startswith("rocm"):
        return PT_INDEX + local
    return None


def matching_torchvision(torch_version: str) -> Optional[str]:
    """Up to 2.13 every torch has its own torchvision: 2.x.y needs 0.(x+15).y. One torchvision (0.29 or newer)
    serves every torch from 2.14 on."""
    nums = re.findall(r"\d+", torch_version.split("+")[0])
    if len(nums) < 3 or int(nums[0]) != 2 or int(nums[1]) < 1:
        return None
    if int(nums[1]) >= 14:
        return "torchvision>=0.29"
    return f"torchvision==0.{int(nums[1]) + 15}.{int(nums[2])}"


def can_install_into_current() -> bool:
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    in_conda = (Path(sys.prefix) / "conda-meta").exists()
    managed = (Path(sysconfig.get_path("stdlib")) / "EXTERNALLY-MANAGED").exists()
    target = sysconfig.get_paths().get("purelib", "")
    writable = bool(target) and os.access(target, os.W_OK)
    if (in_venv or in_conda) and writable:
        return True
    return writable and not managed


def _has_pip(python: str) -> bool:
    try:
        return subprocess.run([python, "-m", "pip", "--version"], capture_output=True, timeout=60).returncode == 0
    except Exception:
        return False


def ensure_venv() -> str:
    py = _venv_python(VENV_DIR)
    if py.exists():
        return str(py)
    say(f"\nإنشاء بيئة افتراضية خاصة بالمشروع: {VENV_DIR}")
    uv = shutil.which("uv")
    attempts = []
    if uv:
        attempts.append([uv, "venv", "--python", sys.executable, str(VENV_DIR)])
    attempts.append([sys.executable, "-m", "venv", str(VENV_DIR)])
    for cmd in attempts:
        if subprocess.run(cmd).returncode == 0 and py.exists():
            return str(py)
        shutil.rmtree(VENV_DIR, ignore_errors=True)
    raise SystemExit(
        "تعذّر إنشاء بيئة افتراضية (venv).\n"
        "  على Ubuntu/Debian:  sudo apt install python3-venv\n"
        "  أو ثبّت uv (أسرع):  https://docs.astral.sh/uv/  ثم أعد التشغيل.")


def _installers(python: str) -> List[List[str]]:
    out = []
    uv = None if os.environ.get("Q5_NO_UV") else shutil.which("uv")
    if uv:
        out.append([uv, "pip", "install", "--python", python])
    if _has_pip(python):
        out.append([python, "-m", "pip", "install", "--disable-pip-version-check", "--no-warn-script-location", "--retries", "2"])
    return out


def run_install(python: str, packages: List[str], indexes: List[Optional[str]],
                force: Tuple[str, ...] = ()) -> bool:
    installers = _installers(python)
    if not installers:
        say("  ✗ لا يوجد pip ولا uv لهذا المفسّر.")
        return False
    for index in indexes:
        for base in installers:
            extra: List[str] = []
            if force:
                if base[0].endswith(("uv", "uv.exe")):
                    for name in force:
                        extra += ["--reinstall-package", name]
                else:
                    extra.append("--force-reinstall")
                    if "torch" not in force:
                        extra.append("--no-deps")
            cmd = list(base) + extra + (["--index-url", index] if index else []) + packages
            say(f"\n$ {' '.join(cmd)}")
            if subprocess.run(cmd).returncode == 0:
                return True
            say("  ✗ فشلت هذه المحاولة، تجربة البديل التالي ...")
    return False


def build_plan(p: Optional[Dict[str, object]], info: Dict[str, object], want_cuda: bool):
    """Returns a list of (packages, index_candidates, packages_to_force_reinstall) steps."""
    mods = (p or {}).get("mods", {}) if p else {}
    broken = (p or {}).get("broken") or []
    tv, np_ = mods.get("torch"), mods.get("numpy")
    torch_ok = bool(tv) and (_version_tuple(tv) or (0, 0)) >= MIN_TORCH
    torch_ok = torch_ok and not (want_cuda and p and not p.get("cuda"))
    steps = []
    if not torch_ok:
        # installed-but-broken or wrong build: pip would say "already satisfied" without forcing
        force = ("torch", "torchvision") if (want_cuda or "torch" in broken) else ()
        steps.append((["torch>=2.1", "torchvision"], torch_index_candidates(info), force))
    elif not mods.get("torchvision") or p.get("compat") is False:
        spec = matching_torchvision(tv)
        force = ("torchvision",) if mods.get("torchvision") or "torchvision" in broken else ()
        if spec:
            build = _torch_build_index(tv)
            steps.append(([spec], [build] + ([None] if build else []), force))
        else:
            steps.append((["torch>=2.1", "torchvision"], torch_index_candidates(info), ("torch", "torchvision")))
    if not np_:
        old = _version_tuple(tv) if torch_ok else None
        steps.append((["numpy<2"] if old and old < (2, 3) else ["numpy"], [None], ()))
    return steps


def _rerun(python: str, depth: int) -> None:
    env = dict(os.environ)
    env[DEPTH_ENV] = str(depth + 1)
    script = os.path.abspath(sys.argv[0])
    say(f"\nإعادة التشغيل باستخدام: {python}\n")
    code = subprocess.call([python, script] + sys.argv[1:], env=env)
    raise SystemExit(code)


def ensure_dependencies(allow_install: bool = True, install_cuda: bool = False) -> Dict[str, object]:
    exec(LIBRARY_CODE, {})
    depth = int(os.environ.get(DEPTH_ENV, "0") or 0)
    info = system_info()
    print_report(info)
    if sys.version_info < MIN_PY:
        raise SystemExit(f"Python {platform.python_version()} قديم. المطلوب {MIN_PY[0]}.{MIN_PY[1]} أو أحدث.")

    say("\nفحص المكتبات:")
    current = probe(sys.executable)
    describe(current)
    gpu = bool(info["gpu"])

    if lacks_windows_runtime(current):
        if allow_install:
            say("\nملف من مايكروسوفت (Visual C++ Runtime) ناقص أو قديم في جهازك، والمكتبات تحتاجه. تنزيله تلقائياً ...")
            run_install(sys.executable, ["msvc-runtime"], [None])
            current = probe(sys.executable)
            describe(current)
        if lacks_windows_runtime(current):
            raise SystemExit("\n✗ نزّل هذا الملف من موقع مايكروسوفت وثبّته، ثم أعد تشغيل الجهاز والبرنامج:\n  " + VC_LINK)

    if is_good(current):
        if gpu and not current["cuda"]:
            if install_cuda:
                say("\nطلبت تثبيت نسخة CUDA من torch (--install-cuda).")
                return _install_and_rerun(current, info, depth, want_cuda=True)
            if depth == 0:
                found = find_other_python(want_cuda=True)
                if found:
                    say("\nيوجد كارت NVIDIA لكن torch الحالي بدون CUDA. وُجد مفسّر آخر فيه torch مع CUDA:")
                    describe(found[1])
                    _rerun(found[0], depth)
            say("\n⚠ يوجد كارت NVIDIA لكن torch الحالي لا يدعم CUDA، فالحساب سيكون على المعالج (أبطأ).\n"
                "  لتثبيت نسخة CUDA تلقائياً شغّل البرنامج مع:  --install-cuda")
        say("\n✓ كل المكتبات سليمة. لن يُنزَّل أي شيء.")
        say("=" * 70)
        return {**info, "probe": current}

    if depth >= 2:
        raise SystemExit("\n✗ المكتبات ما زالت لا تعمل بعد محاولة الإصلاح. راجع الرسائل أعلاه.")

    venv_py = _venv_python(VENV_DIR)
    if venv_py.exists() and not _same(str(venv_py), sys.executable):
        vp = probe(str(venv_py))
        if is_good(vp):
            say(f"\n✓ بيئة المشروع {VENV_DIR} فيها كل المكتبات.")
            _rerun(str(venv_py), depth)

    if depth == 0:
        say("\nالبحث عن Python آخر في الجهاز فيه المكتبات (conda وغيره) ...")
        found = find_other_python(want_cuda=gpu)
        if found:
            say(f"✓ وُجد: {found[0]}")
            describe(found[1])
            _rerun(found[0], depth)
        say("  لم يُوجد.")

    if not allow_install:
        steps = build_plan(current, info, want_cuda=False)
        say("\nالتثبيت التلقائي معطّل (--no-install). الخطة كانت:")
        for pkgs, idx, _ in steps:
            say(f"  {' '.join(pkgs)}  من  {idx[0] or 'PyPI'}")
        raise SystemExit(1)
    return _install_and_rerun(current, info, depth, want_cuda=False)


def _install_and_rerun(current, info, depth: int, want_cuda: bool):
    if can_install_into_current():
        target, target_probe = sys.executable, current
    else:
        say("\nالمفسّر الحالي مُدار من النظام أو غير قابل للكتابة، لذلك سيُثبَّت داخل بيئة خاصة بالمشروع.")
        target = ensure_venv()
        target_probe = probe(target)
    steps = build_plan(target_probe, info, want_cuda=want_cuda)
    if not steps:
        say("\nلا توجد حزم ناقصة، لكن الفحص فشل. تفاصيل الخطأ أعلاه.")
        raise SystemExit(1)
    say("\n" + "-" * 70)
    say("خطة التثبيت التلقائي:")
    say(f"  داخل : {target}")
    for pkgs, idx, force in steps:
        say(f"  {' '.join(pkgs)}   ← المصدر: {idx[0] or 'PyPI'}" + ("  (إعادة تثبيت إجبارية)" if force else "")
            + (f"  (بدائل: {', '.join(i or 'PyPI' for i in idx[1:])})" if len(idx) > 1 else ""))
    say(f"  الأداة: {'uv (سريع)' if shutil.which('uv') and not os.environ.get('Q5_NO_UV') else 'pip'}")
    say("-" * 70)
    for pkgs, idx, force in steps:
        if not run_install(target, pkgs, idx, force):
            raise SystemExit(
                "\n✗ فشل تثبيت: " + " ".join(pkgs) + "\n"
                "  أسباب شائعة: لا يوجد إنترنت، أو إصدار Python جديد جداً ولا توجد له نسخ torch بعد "
                "(جرّب Python 3.11 أو 3.12)، أو المساحة ممتلئة.")
    say("\n✓ انتهى التثبيت. التحقق في عملية جديدة ...")
    _rerun(target, depth)


def has(module: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:                                        # "a.b" when there is no "a"
        return False


def ensure_extra(packages: List[str], modules: List[str]) -> bool:
    """Install optional libraries only when a command needs them (e.g. transformers for language models)."""
    import importlib
    missing = [p for p, m in zip(packages, modules) if not has(m)]
    if not missing:
        return True
    say(f"\nهذا الأمر يحتاج مكتبات إضافية، تثبيتها تلقائياً: {' '.join(missing)}")
    ok = run_install(sys.executable, missing, [None])
    importlib.invalidate_caches()
    return ok and all(has(m) for m in modules)
