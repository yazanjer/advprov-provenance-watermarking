"""Local storage of results and weights: $WORK/results/<tag> and $WORK/weights."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

WORK = Path(os.environ.get("WORK", "/workspace"))


def save_weights(path: Path, name: str | None = None) -> bool:
    dst = WORK / "weights" / (name or path.name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(path, dst)
    return True


def fetch_weights(name: str, dst: Path) -> bool:
    src = WORK / "weights" / name
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dst)
    return True


def save_results(tag: str, src: Path, message: str) -> bool:
    shutil.copytree(src, WORK / "results" / tag, dirs_exist_ok=True)
    return True
