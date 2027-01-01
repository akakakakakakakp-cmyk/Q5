"""Builds and loads the C parts (encoder, CPU reader).

Compiled on the user's machine, once, for its own processor. Uses the first
compiler found: gcc / clang / cc, otherwise the `ziglang` package from PyPI
(a full C compiler for Windows, macOS and Linux that pip can install).
Without any compiler everything still works through PyTorch, only slower.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

SRC = Path(__file__).resolve().parent / "csrc"
_LIBS = {}


def cache_dir() -> Path:
    for d in (Path(__file__).resolve().parent / "_build", Path.home() / ".cache" / "q5",
              Path(tempfile.gettempdir()) / "q5"):
        try:
            d.mkdir(parents=True, exist_ok=True)
            probe = d / ".w"
            probe.write_text("")
            probe.unlink()
            return d
        except OSError:
            continue
    raise RuntimeError("no writable directory for the compiled reader")


def _compilers(allow_install: bool) -> List[List[str]]:
    found = [[c] for c in ("gcc", "clang", "cc") if shutil.which(c)]
    import importlib.util
    if importlib.util.find_spec("ziglang") is None and not found and allow_install:
        from .bootstrap import ensure_extra
        ensure_extra(["ziglang"], ["ziglang"])
    if importlib.util.find_spec("ziglang") is not None:
        found.append([sys.executable, "-m", "ziglang", "cc"])
    return found


def load(name: str, allow_install: bool = True) -> Optional[ctypes.CDLL]:
    """csrc/<name>.c -> loaded library, or None when it cannot be built."""
    if os.environ.get("Q5_NO_NATIVE"):
        return None
    if name in _LIBS:
        return _LIBS[name]
    src = SRC / f"{name}.c"
    cpu = platform.processor() or platform.machine()
    try:
        cpu += Path("/proc/cpuinfo").read_text().split("flags", 1)[1].split("\n", 1)[0]
    except (OSError, IndexError):
        pass
    tag = hashlib.sha256(b"".join(f.read_bytes() for f in sorted(SRC.glob("*.[ch]"))) + cpu.encode() + sys.platform.encode()).hexdigest()[:16]
    ext = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    lib = None
    try:
        out = cache_dir() / f"{name}-{tag}{ext}"
        if not out.exists():
            for cc in _compilers(allow_install):
                tmp = out.with_name(f"{out.stem}.{os.getpid()}{ext}")
                cmd = cc + ["-O3", "-march=native", "-ffast-math", "-shared", str(src), "-o", str(tmp)]
                if sys.platform != "win32":
                    cmd += ["-fPIC", "-lm", "-lpthread"]
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode == 0:
                    os.replace(tmp, out)
                    break
        if out.exists():
            lib = ctypes.CDLL(str(out))
    except Exception:
        lib = None
    _LIBS[name] = lib
    return lib


def n_threads() -> int:
    if os.environ.get("Q5_THREADS"):
        return max(1, int(os.environ["Q5_THREADS"]))
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


_POOL: Optional[ThreadPoolExecutor] = None


def parallel_rows(fn, n: int, chunk: int) -> None:
    """fn(start, end) over [0, n) from several threads (the C code releases the GIL)."""
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(n_threads())
    list(_POOL.map(lambda a: fn(a, min(n, a + chunk)), range(0, n, chunk)))
