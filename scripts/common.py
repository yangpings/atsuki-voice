"""Shared helpers: where GPT-SoVITS lives and the environment its scripts expect."""

import os
import sys

VERSION = "v2Pro"
PRETRAINED = "GPT_SoVITS/pretrained_models"


def utf8_stdout() -> None:
    # Japanese text in the console. PYTHONIOENCODING is ignored under `python -I`, so set it here.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


def gsv_root(path: str | None) -> str:
    root = os.path.abspath(path or os.environ.get("GPT_SOVITS_ROOT", ""))
    if not os.path.isfile(os.path.join(root, "GPT_SoVITS", "s2_train.py")):
        sys.exit(f"Not a GPT-SoVITS folder: {root!r}. Pass --root or set GPT_SOVITS_ROOT.")
    return root


def gsv_python(root: str) -> str:
    exe = "python.exe" if os.name == "nt" else "python"
    sub = "Scripts" if os.name == "nt" else "bin"
    return os.path.join(root, ".venv", sub, exe)


def gsv_env(root: str, **extra: str) -> dict[str, str]:
    """GPT-SoVITS imports `text`, `module` and friends as top-level packages, and finds ffmpeg on PATH."""
    return dict(
        os.environ,
        _CUDA_VISIBLE_DEVICES="0",
        is_half="True",
        version=VERSION,
        PYTHONIOENCODING="utf-8",
        PYTHONPATH=os.pathsep.join([root, os.path.join(root, "GPT_SoVITS")]),
        PATH=root + os.pathsep + os.environ["PATH"],
        **extra,
    )
