"""Q5 — makes ready-made neural networks several times smaller, and runs them packed.

    import q5
    q5.compress(model, data)          any PyTorch model (CNN, ViT, AFNN, FAN, MLP ...), in place
    q5.save(model, "model.q5")        one small file
    q5.load(empty_model, "model.q5")  same architecture, ready to use
    q5.unpack("model.q5")             the file as ordinary weights, for any other program
    q5.compress_hf("Qwen/...")        chat models; q5.chat(folder) to talk to them

Nothing heavy is imported until it is used (the installer runs before torch exists).
"""
__version__ = "0.2.0"

_WHERE = {"compress": "pipeline", "Settings": "engine", "save": "store", "load": "store", "read_info": "store",
          "unpack": "store", "compress_lm": "lm", "compress_hf": "hf", "load_hf": "hf", "save_hf": "hf", "unpack_hf": "hf",
          "chat": "hf", "Talker": "hf", "compress_own": "images", "load_own": "images", "compress_afnn": "images",
          "load_afnn": "images", "unpack_afnn": "images", "compress_fan": "images", "load_fan": "images", "unpack_fan": "images"}
__all__ = list(_WHERE)


def __getattr__(name):
    if name in _WHERE:
        import importlib
        value = getattr(importlib.import_module("." + _WHERE[name], __name__), name)
        globals()[name] = value                                       # q5.compress is the function, not the module
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
