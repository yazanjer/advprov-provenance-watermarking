"""Experiment entry point (settings through environment variables, see README.md).

grid: for one fine-tuning seed, fine-tune every configuration in CONFIGS from the Paper I V2 checkpoint of
seed SEED % 4, then evaluate them (and, if INCLUDE_BASE=1, the unchanged Paper I model; if TRUSTMARK=1, the
TrustMark-Q baseline) with the common harness on COCO test (all attacks incl. diffusion and adaptive removal)
and DIV2K tiles (distortion, platform, regeneration, composed attacks). Results are saved to $WORK/results/<RUN_TAG>.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import torch

from . import data as DATA
from .ckpt import fetch_v2
from .evaluate import Attacks, TrustMarkMethod, WMNetMethod, payloads, run_eval, train_adaptive_remover
from .store import fetch_weights, save_results, save_weights
from .train_ft import finetune

WORK = Path(os.environ.get("WORK", "/workspace"))
REPO = Path(__file__).resolve().parents[2]
PROFILES = str(REPO / "configs" / "platforms.json")
TAG = os.environ.get("RUN_TAG", "local")
OUT = WORK / "out" / TAG


def log(msg):
    line = f"[{time.strftime('%H:%M:%S', time.gmtime())}] {msg}"
    print(line, flush=True)
    with open(OUT / "log.txt", "a") as fh:
        fh.write(line + "\n")


def push(msg):
    ok = save_results(TAG, OUT, f"{TAG}: {msg} (commit {os.environ.get('GIT_COMMIT', '?')[:7]})")
    log(f"push {msg}: {ok}")


EX_ATTACKS = ["plat_whatsapp", "plat_instagram", "vae_seen", "vae_sdxl", "bmshj_q3", "diff_025", "adapt_32"]


def save_examples(methods, X, bits, atk, path):
    """Images for the figures (kept out of git)."""
    import numpy as np
    dev = atk.dev
    q = lambda t: (t.clamp(0, 1) * 255).round().byte().cpu().numpy()
    out = {"orig": q(X)}
    for mname, m in methods.items():
        xw = m.embed(X.to(dev), bits.to(dev))
        out[f"{mname}__wm"] = q(xw)
        for a in EX_ATTACKS:
            if a.startswith("adapt"):
                continue
            try:
                y = atk(a, xw, seed=0)
                out[f"{mname}__{a}"] = q(y)
                out[f"{mname}__{a}__bits"] = ((m.logits(y) > 0).cpu().numpy() == bits.numpy()).astype(np.uint8)
            except Exception:  # noqa: BLE001
                pass
    np.savez_compressed(path, **out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode = os.environ.get("MODE", "grid")
    seed = int(os.environ.get("SEED", "0"))
    steps = int(os.environ.get("STEPS", "6250"))
    n_eval = int(os.environ.get("EVAL_N", "1000"))
    target = float(os.environ.get("TARGET_PSNR", "40"))
    meta = {"tag": TAG, "mode": mode, "seed": seed, "steps": steps, "commit": os.environ.get("GIT_COMMIT"),
            "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "t_start": time.time()}
    t0 = time.time()
    data_root = WORK / "data"
    meta["data"] = {"coco": DATA.prepare_coco(data_root), "div2k": DATA.prepare_div2k(data_root)}
    meta["data_s"] = time.time() - t0
    log(f"data ready {meta['data_s']:.0f}s")
    base_seed = seed % 4
    base = fetch_v2(base_seed, WORK / "p1")
    meta["base"] = {"seed": base_seed, "ckpt": str(base.relative_to(WORK))}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    train_files = DATA.files(data_root, "train")
    configs = [c for c in os.environ.get("CONFIGS", "advprov,control").split(",") if c]
    methods = {}
    if os.environ.get("INCLUDE_BASE", "1") == "1":
        methods[f"p1v2-s{base_seed}"] = WMNetMethod(base, dev, psnr=target)
    for c in configs:
        name = f"{c}-s{seed}"
        ft_dir = WORK / "ft" / name
        wname = f"advprov_{TAG}_{name}.pt"
        src_w = os.environ.get("FETCH_WEIGHTS_FROM")   # re-evaluate weights of an earlier run tag
        if src_w and not (ft_dir / "final.pt").exists():
            ft_dir.mkdir(parents=True, exist_ok=True)
            fetch_weights(f"advprov_{src_w}_{name}.pt" if src_w != "legacy" else f"advprov_{name}.pt", ft_dir / "final.pt")
        if not (ft_dir / "final.pt").exists():
            cfg = {"pool": c, "seed": seed, "steps": steps, "target_psnr": target, "profiles": PROFILES,
                   "lr": float(os.environ.get("LR", "1e-4")), "remover_db": float(os.environ.get("REMOVER_DB", "32")),
                   "batch_size": 16}
            info = finetune(cfg, base, train_files, ft_dir, dev, log=lambda s: log(f"{name} {s}"))
            (OUT / "train").mkdir(exist_ok=True)
            (OUT / "train" / f"{name}.json").write_text(json.dumps(info, indent=1))
            meta.setdefault("weights", {})[wname] = save_weights(ft_dir / "final.pt", wname)
            (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
            push(f"trained {name}")
        methods[name] = WMNetMethod(ft_dir / "final.pt", dev, psnr=target)
    atk = Attacks(dev, PROFILES)
    sets = {"coco": DATA.files(data_root, "test")[:n_eval], "div2k": DATA.files(data_root, "div2k")[:n_eval]}
    light = Attacks.LIGHT + Attacks.PLATFORM + Attacks.REGEN + Attacks.COMPOSED
    heavy = Attacks.HEAVY if os.environ.get("HEAVY", "1") == "1" else []
    if os.environ.get("TRUSTMARK", "0") == "1":
        tm = TrustMarkMethod(dev)
        vx = DATA.load_tensor(DATA.files(data_root, "val"), 200)
        _, vb = payloads(len(vx), 999)
        meta["trustmark_strength"] = tm.calibrate(vx, vb, target)
        log(f"trustmark strength {meta['trustmark_strength']:.4f}")
        methods["trustmark_q"] = tm
    adapt = [float(b) for b in os.environ.get("ADAPT_DB", "32,38").split(",") if b]
    adapt_steps = int(os.environ.get("ADAPT_STEPS", "1500"))
    trainX = DATA.load_tensor(train_files, 4000) if adapt else None
    for ds, paths in sets.items():
        X = DATA.load_tensor(paths)
        ids, bits = payloads(len(X), {"coco": 1, "div2k": 2}[ds])
        names = light + (heavy if ds == "coco" else [])
        neg = {}
        for mname, m in methods.items():
            npz = OUT / "eval" / f"{ds}__{mname}.npz"
            if npz.exists():
                continue
            try:
                t1 = time.time()
                run_eval(m, mname, X, ids, bits, atk, names, npz, neg, log=log)
                if ds == "coco" and adapt and isinstance(m, WMNetMethod):
                    extra = []
                    for b in adapt:
                        rem = train_adaptive_remover(m, trainX, b, adapt_steps, dev, seed=seed)
                        atk.custom[f"adapt_{int(b)}"] = rem
                        extra.append(f"adapt_{int(b)}")
                    run_eval(m, mname, X, ids, bits, atk, extra, OUT / "eval" / f"{ds}__{mname}__adapt.npz", {},
                             log=log)
                    for e in extra:
                        atk.custom.pop(e, None)
                meta.setdefault("eval_s", {})[f"{ds}__{mname}"] = time.time() - t1
            except Exception:  # noqa: BLE001
                log(f"EVAL FAILED {ds} {mname}\n{traceback.format_exc()}")
            (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
        if ds == "coco":
            try:
                save_examples(methods, X[:8], bits[:8], atk, OUT / f"examples_{TAG}.npz")
                save_weights(OUT / f"examples_{TAG}.npz")
                (OUT / f"examples_{TAG}.npz").unlink()
            except Exception:  # noqa: BLE001
                log("examples failed\n" + traceback.format_exc())
        push(f"evaluated {ds}")
        del neg
    meta["t_end"] = time.time()
    meta["done"] = True
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    push("done")


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        OUT.mkdir(parents=True, exist_ok=True)
        log("FATAL\n" + traceback.format_exc())
        try:
            push("fatal")
        except Exception:  # noqa: BLE001
            pass
        raise
