"""Checkpoints of the base watermarking model (four seeds), the starting point of the fine-tuning."""
from __future__ import annotations

import os
import re
from pathlib import Path

import torch

V2_ARCHIVES = {0: "pilot_p1_i4_s0_v2", 1: "pilot_p1_i4_s1_v2", 2: "i4_s2_v2", 3: "i4_s3_v2"}


def _finite(p: Path) -> bool:
    st = torch.load(p, map_location="cpu", weights_only=False)
    return all(torch.isfinite(v).all() for v in st["net"].values() if torch.is_tensor(v) and v.is_floating_point())


def fetch_v2(seed: int, dest: Path) -> Path:
    """Last finite checkpoint of base-model seed ``seed``, read from $BASE_CKPT_DIR/<archive name>/ (default ``dest``)."""
    out = Path(os.environ.get("BASE_CKPT_DIR", dest)) / V2_ARCHIVES[seed]
    cks = sorted(out.rglob("epoch_*.pt"), key=lambda p: int(re.search(r"epoch_(\d+)", p.name).group(1)))
    for ck in reversed(cks):
        if _finite(ck):
            return ck
    raise RuntimeError(f"no finite checkpoint in {out}")
