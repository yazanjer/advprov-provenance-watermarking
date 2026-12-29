"""Data preparation: Paper I's COCO splits (SHA-256 verified, 128 x 128 PNG) and DIV2K validation tiles.

  COCO 2017 train (10,000 train + 1,000 val, Paper I split files) and val2017 (1,000 test images).
  DIV2K validation: 10 non-overlapping native 128 x 128 tiles per image (Paper I protocol, seed 0) -> 1,000 tiles.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from trackd_wm import data as D

COCO = {"train": "http://images.cocodataset.org/zips/train2017.zip",
        "val": "http://images.cocodataset.org/zips/val2017.zip"}
DIV2K = "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
SIZE = 128


def _dl(url: str, dst: Path):
    if dst.exists():
        return
    import shutil
    if not shutil.which("aria2c"):
        subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-delay", "5", "-o", str(dst), url], check=True)
        return
    subprocess.run(["aria2c", "-q", "-x", "16", "-s", "16", "--retry-wait=5", "--max-tries=10",
                    "-d", str(dst.parent), "-o", dst.name, url], check=True)


def prepare_coco(root: Path) -> dict:
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    need = {"train": [e.name for s in ("train", "val") for e in D.read_split(D.SPLIT_DIR / f"coco_{s}.txt")],
            "val": [e.name for e in D.read_split(D.SPLIT_DIR / "coco_test.txt")]}
    rep = {}
    for k in ("train", "val"):
        out_ok = all((root / f"png{SIZE}" / s).exists() for s in ("train", "val", "test"))
        if out_ok:
            break
        z = raw / f"{k}2017.zip"
        t0 = time.time()
        _dl(COCO[k], z)
        rep[f"download_{k}_s"] = time.time() - t0
        lst = raw / f"extract_{k}.txt"
        lst.write_text("\n".join(f"{k}2017/{n}" for n in need[k]) + "\n")
        subprocess.run(f"cat {lst} | xargs -n 500 unzip -q -n -j {z} -d {raw / k}", shell=True, check=True)
        z.unlink(missing_ok=True)
    for s, src in (("train", "train"), ("val", "train"), ("test", "val")):
        entries = D.read_split(D.SPLIT_DIR / f"coco_{s}.txt")
        dst = root / f"png{SIZE}" / s
        if not (dst.exists() and len(list(dst.glob("*.png"))) == len(entries)):
            D.verify_split(entries, raw / src)
            D.prepare(entries, raw / src, dst, SIZE)
        rep[s] = len(entries)
    return rep


def prepare_div2k(root: Path, tiles_per_image: int = 10, seed: int = 0) -> dict:
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    dst = root / f"div2k_tiles{SIZE}"
    if dst.exists() and len(list(dst.glob("*.png"))) == 100 * tiles_per_image:
        return {"n_tiles": 100 * tiles_per_image}
    z, src = raw / "DIV2K_valid_HR.zip", raw / "DIV2K_valid_HR"
    if not src.exists():
        _dl(DIV2K, z)
        subprocess.run(["unzip", "-q", "-n", str(z), "-d", str(raw)], check=True)
    files = sorted(src.glob("*.png"))
    assert len(files) == 100, len(files)
    rng = np.random.default_rng(seed)
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in files:
        with Image.open(f) as im:
            im = im.convert("RGB")
            grid = [(x, y) for y in range(0, im.height - SIZE + 1, SIZE) for x in range(0, im.width - SIZE + 1, SIZE)]
            for i in sorted(rng.choice(len(grid), size=tiles_per_image, replace=False)):
                x, y = grid[i]
                im.crop((x, y, x + SIZE, y + SIZE)).save(dst / f"{f.stem}_{x:04d}_{y:04d}.png")
                n += 1
    return {"n_tiles": n}


def files(root: Path, which: str):
    if which == "div2k":
        return sorted((root / f"div2k_tiles{SIZE}").glob("*.png"))
    return [root / f"png{SIZE}" / which / (Path(e.name).stem + ".png")
            for e in D.read_split(D.SPLIT_DIR / f"coco_{which}.txt")]


def load_tensor(paths, n=None):
    import torch

    paths = list(paths)[:n] if n else list(paths)
    arr = np.stack([np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in paths])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(255.0)


if __name__ == "__main__":
    import sys

    r = Path(sys.argv[1])
    print(json.dumps({"coco": prepare_coco(r), "div2k": prepare_div2k(r)}))
