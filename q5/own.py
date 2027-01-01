"""A network of your own: the Python file it is written in, the file with its trained numbers, and what it receives.

    build(code="net.py", weights="best.pt")             finds the class that fits the numbers
    build("Net(10)", "net.py", "best.pt")
    build("torchvision.models.resnet18(weights='DEFAULT')")

A training script is not run, only read: its classes, functions, imports and simple constants are taken over.
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import re
import sys
import types
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

HARMLESS = re.compile(r"(torch\.(device|cuda\.is_available|Size|float\w*|bfloat16)|nn\.\w+|math\.\w+|os\.(path\.\w+|environ\.get|getenv)"
                      r"|int|float|str|bool|len|range|list|tuple|dict|set|max|min|sum|round|abs|sorted|Path|partial|namedtuple)$")


class _NoWindows(types.ModuleType):
    """Stands in for tkinter on computers that do not have it: a program's windows are not needed here."""
    __path__: list = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (), {})


_PROGRAMS: Dict[Tuple[Path, bool], types.ModuleType] = {}


def _defines(node: ast.stmt) -> bool:
    """Does this line only define something (and not start any work)?"""
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return True
    if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
        return all(HARMLESS.match(ast.unparse(c.func)) for c in ast.walk(node.value) if isinstance(c, ast.Call))
    if isinstance(node, ast.Try):
        return all(isinstance(n, (ast.Import, ast.ImportFrom)) for n in node.body)
    return False


def user_code(path: str, only_definitions: bool = False) -> types.ModuleType:
    """The user's own Python file as a module. Its `if __name__ == "__main__"` part does not run; with only_definitions
    nothing runs that is not a definition (many training scripts start training at once)."""
    file = Path(path).resolve()
    if (file, only_definitions) in _PROGRAMS:
        return _PROGRAMS[file, only_definitions]
    if not file.is_file():
        raise FileNotFoundError(f"لا يوجد ملف {path}")
    if "tkinter" not in sys.modules and importlib.util.find_spec("tkinter") is None:
        for n in ("", ".ttk", ".filedialog", ".messagebox", ".simpledialog", ".scrolledtext", ".font"):
            sys.modules.setdefault("tkinter" + n, _NoWindows("tkinter" + n))
    if (file.parent / "__init__.py").is_file():                        # part of a larger program: load it as such
        root, name = file.parent, [file.stem]
        while (root / "__init__.py").is_file():
            root, name = root.parent, [root.name] + name
        sys.path.insert(0, str(root))
        mod = importlib.import_module(".".join(name))
    else:
        spec = importlib.util.spec_from_file_location("q5_user_code", file)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["q5_user_code"] = mod                              # dataclasses look themselves up here
        sys.path.insert(0, str(file.parent))
        try:
            if only_definitions:
                tree = ast.parse(file.read_bytes(), str(file))
                tree.body = [n for n in tree.body if _defines(n)]
                exec(compile(tree, str(file), "exec"), mod.__dict__)
            else:
                spec.loader.exec_module(mod)
        finally:
            sys.path.remove(str(file.parent))
    _PROGRAMS[file, only_definitions] = mod
    return mod


# ---------------------------------------------------------------------------
# the trained numbers
# ---------------------------------------------------------------------------
def _is_state(x) -> bool:
    return isinstance(x, dict) and bool(x) and all(isinstance(k, str) and torch.is_tensor(v) for k, v in x.items())


def read_weights(file: str, trust: bool = False, code: Optional[str] = None) -> Union[nn.Module, Dict[str, torch.Tensor]]:
    """{name: numbers} from a .pt / .pth / .safetensors file, wherever they are inside it; or a complete saved network."""
    if not Path(file).is_file():
        raise FileNotFoundError(f"لا يوجد ملف {file}")
    if str(file).endswith(".safetensors"):
        from .store import _safetensors
        return _safetensors().torch.load_file(str(file))
    try:
        saved = torch.load(file, map_location="cpu", weights_only=True)
    except Exception as e:
        if not trust:
            raise ValueError(f"الملف {file} فيه أوامر بايثون وليس أرقاماً فقط، وفتحه يشغّلها. لو هو ملفك أنت وتثق فيه أضف  --trust") from e
        if code:                                                       # a complete network, saved by the script itself
            for k, v in vars(user_code(code, True)).items():
                if isinstance(v, type) and not hasattr(sys.modules["__main__"], k):
                    setattr(sys.modules["__main__"], k, v)
        saved = torch.load(file, map_location="cpu", weights_only=False)
    for _ in range(4):                                                 # {"epoch": 7, "model": {...}, "optimizer": {...}}
        if isinstance(saved, nn.Module) or _is_state(saved):
            return saved
        if not isinstance(saved, dict):
            break
        inside = {str(k): v for k, v in saved.items() if isinstance(v, (nn.Module, dict)) and "optim" not in str(k).lower()}
        usual = [k for k in ("ema", "model_ema", "state_dict", "model_state_dict", "model_state", "model", "net", "network", "weights",
                             "params", "module") if k in inside]
        states = sorted((k for k, v in inside.items() if _is_state(v)), key=lambda k: -sum(t.numel() for t in inside[k].values()))
        if not usual + states:
            break
        saved = inside[(usual + states)[0]]
    raise ValueError(f"لم أجد أوزان نموذج داخل {file}")


def _named_like(model: nn.Module, state: Dict[str, torch.Tensor]) -> Optional[Dict[str, torch.Tensor]]:
    """The numbers under the names this network uses, or None if they do not fit."""
    have = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    for _ in range(3):
        if all(have.get(k) == tuple(v.shape) for k, v in state.items()) and \
                all(k in state or k.endswith("num_batches_tracked") for k in have):
            return state
        if len({k.split(".", 1)[0] for k in state}) != 1 or not all("." in k for k in state):
            return None
        state = {k.split(".", 1)[1]: v for k, v in state.items()}      # "module." (several GPUs), "_orig_mod." (torch.compile)
    return None


def fill(model: nn.Module, state: Dict[str, torch.Tensor]) -> nn.Module:
    named = _named_like(model, state)
    if named is None:
        have = {k: tuple(v.shape) for k, v in model.state_dict().items()}
        wrong = [f"{k} {tuple(v.shape)}≠{have.get(k, 'غير موجود')}" for k, v in state.items() if have.get(k) != tuple(v.shape)][:3]
        gone = [k for k in have if k not in state][:3]
        raise ValueError(f"الأوزان لا تناسب هذا النموذج. مختلف: {wrong}  ناقص: {gone}")
    model.load_state_dict(named, strict=False)
    return model.eval()


# ---------------------------------------------------------------------------
# the network
# ---------------------------------------------------------------------------
def _fitting(code: str, state: Dict[str, torch.Tensor]) -> nn.Module:
    """The class (or the function that builds a model) in this file whose numbers have the same names and shapes."""
    mod = user_code(code, True)
    mine = [v for v in vars(mod).values() if getattr(v, "__module__", None) == mod.__name__]
    nets = [v for v in mine if isinstance(v, type) and issubclass(v, nn.Module)][::-1]     # the whole network usually comes last
    makers = [v for v in mine if inspect.isfunction(v) and re.match(r"(build|make|create|get)\w*(model|net)", v.__name__, re.I)]
    ends = {v.shape[0] for k, v in list(state.items())[-4:] if v.dim()}
    for make in nets + makers:
        try:
            takes = inspect.signature(make).parameters
        except (TypeError, ValueError):
            takes = {}
        classes = [p for p in takes if re.fullmatch(r"(num|n)_?(class|classes|labels|outputs?)|classes|out_(dim|features|channels)", p)]
        for how in [{}] + [{p: n} for p in classes for n in ends]:
            try:
                model = make(**how)
            except Exception:                                          # it needs settings that only its owner knows
                continue
            if isinstance(model, nn.Module) and _named_like(model, state) is not None:
                return fill(model, state)
    raise ValueError(f"لم أعرف كيف يُبنى النموذج من {Path(code).name}. اكتب العبارة التي تبنيه:  --make \"اسم_الكلاس(...)\"   "
                     f"والموجود في الملف: {[v.__name__ for v in nets + makers][:8]}")


def build(make: Optional[str] = None, code: Optional[str] = None, weights: Optional[str] = None, trust: bool = False) -> nn.Module:
    """The trained network. make: the Python expression that builds it. code: the file it is written in.
    weights: the file with its trained numbers. Without `make`, the fitting class is looked for in `code`."""
    state = read_weights(weights, trust, code) if weights else None
    if isinstance(state, nn.Module):
        return state.float().eval()
    if not make:
        if not code or state is None:
            raise ValueError("اكتب العبارة التي تبني النموذج (--make)، أو أعط ملف البايثون مع ملف الأوزان (--code و --weights)")
        return _fitting(code, state)
    names = {"torch": torch, "nn": nn}
    for lib in ("torchvision", "timm", "transformers"):
        if lib in make:
            from .bootstrap import ensure_extra
            ensure_extra([lib], [lib])
            names[lib] = __import__(lib)
            if lib == "torchvision":
                __import__("torchvision.models")
    try:                                                               # the user's own command about the user's own file
        model = eval(make, {**names, **(vars(user_code(code, True)) if code else {})})
    except NameError:
        if not code:
            raise
        model = eval(make, {**names, **vars(user_code(code))})         # it needs something the file only makes when it runs
    if not isinstance(model, nn.Module):
        raise TypeError(f"العبارة make أعطت {type(model).__name__} وليس نموذجاً (nn.Module)")
    return model.eval() if state is None else fill(model, state)


# ---------------------------------------------------------------------------
# what it receives
# ---------------------------------------------------------------------------
@torch.no_grad()
def picture_shape(model: nn.Module) -> Tuple[int, int]:
    """(side, channels) of the pictures a network wants, found out by trying."""
    first = next((m for m in model.modules() if isinstance(m, nn.Conv2d)), None)
    small = first is not None and first.stride[0] == 1 and first.kernel_size[0] <= 5
    sizes = [32, 28, 64, 48, 96, 128, 224, 256, 299, 384, 512]
    channels = [first.in_channels] if first is not None else [3, 1]
    one = next(model.parameters(), torch.empty(0))
    for size in sizes if small or first is None else sizes[6:] + sizes[:6]:
        for c in channels:
            try:
                model(torch.zeros(2, c, size, size, device=one.device))
                return size, c
            except Exception:
                continue
    raise ValueError("لم أعرف مقاس الصور التي يستقبلها هذا النموذج. أضف مثلاً:  --size 64 --channels 3\n"
                     "  ولو هو لا يستقبل صوراً، أعطه ملف مدخلات:  --data inputs.npy")


@torch.no_grad()
def read_data(file: str, model: Optional[nn.Module] = None) -> torch.Tensor:
    """Example inputs of any kind, one per row, exactly as the network receives them: .npy, .npz, .pt or .csv."""
    import numpy as np
    path, end = Path(file), Path(file).suffix.lower()
    if not path.is_file():
        raise FileNotFoundError(f"لا يوجد ملف {file}")
    if end in (".npy", ".npz"):
        x = np.load(path, allow_pickle=False)
        x = torch.from_numpy(np.array(x if end == ".npy" else x[x.files[0]]))
    elif end in (".pt", ".pth"):
        x = torch.load(path, map_location="cpu", weights_only=True)
        while isinstance(x, (dict, list, tuple)) and x:
            x = next(iter(x.values())) if isinstance(x, dict) else x[0]
    elif end in (".csv", ".txt", ".tsv"):
        first = path.read_text(encoding="utf-8", errors="replace").split("\n", 1)[0]
        mark = next((m for m in ("\t", ";", ",") if m in first), None)
        x = torch.from_numpy(np.genfromtxt(path, delimiter=mark, encoding="utf-8", ndmin=2))
        x = x[:, ~x.isnan().all(0)] if len(x) else x                   # columns of words
        x = x[~x.isnan().any(1)]                                       # the line with the titles, and incomplete lines
    else:
        raise ValueError(f"نوع ملف المدخلات غير معروف: {path.name}. المقبول: npy أو npz أو pt أو csv")
    if not torch.is_tensor(x) or x.dim() < 1 or len(x) < 3:
        raise ValueError(f"محتاج 3 مدخلات على الأقل في {path.name} (والأحسن 200 أو أكثر)، كل واحد في صف")
    x = x if not x.is_floating_point() else x.float()
    if model is None:
        return x
    dev, why = next(model.parameters(), torch.empty(0)).device, None
    for y in ([x] if x.is_floating_point() else [x.long(), x.float()]):
        try:
            model(y[:2].to(dev))
            return y
        except Exception as e:
            why = why or e
    raise ValueError(f"كل مدخل في الملف شكله {tuple(x.shape[1:])} والنموذج لم يقبله: {str(why).splitlines()[0][:160]}") from why
