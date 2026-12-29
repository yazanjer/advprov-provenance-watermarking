"""Threat-aware fine-tuning of the Paper I watermarker (V2, learned decoder-side lifting).

Every configuration starts from a Paper I V2 checkpoint and is fine-tuned for the same number of steps
with the same optimiser, data, fidelity constraint (residual projected to the target PSNR, as in
Paper I's I-4 objective) and loss (BCE on the 64 bits). Configurations differ ONLY in the attack pool
from which one attack is drawn per mini-batch:

  control   : Paper I training-noise pool (identity, JPEG 50, JPEG 30-90, blur, noise, dropout)
  advprov   : control pool + calibrated platform channels + KL-VAE regeneration + learned remover
  no_vae / no_remover / no_platform : advprov minus one component (ablations)

The learned remover (budget ``remover_db``) is updated on every step to drive the decoder's logits
towards zero (bit accuracy 0.5) on the current watermarked batch, after a short warm-up against the
initial decoder.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from trackd_wm.noise import apply_training_noise
from trackd_wm.seed import set_seed
from trackd_wm.train import load_wmnet, project_to_psnr

from .removers import TRAIN_VAE, LearnedRemover, VAERegen, ste_quantize
from .simulator import PLATFORMS, DiffChannel, load_profiles

POOLS = {
    # amended 2026-12-20 after the training-length pilot (docs/PREREG_GRID.md, Amendment 1): regeneration weight 0.4
    "control": {"p1": 1.0},
    "advprov": {"p1": 0.2, "platform": 0.2, "vae": 0.4, "remover": 0.2},
    "advprov_vae": {"p1": 0.2, "platform": 0.2, "vae": 0.4, "remover": 0.2},   # pilot name, same pool
    "advprov_v0": {"p1": 0.4, "platform": 0.2, "vae": 0.2, "remover": 0.2},    # original pre-registered pool
    "no_vae": {"p1": 1 / 3, "platform": 1 / 3, "remover": 1 / 3},
    "no_remover": {"p1": 0.25, "platform": 0.25, "vae": 0.5},
    "no_platform": {"p1": 0.25, "vae": 0.5, "remover": 0.25},
}


class PNGDataset(torch.utils.data.Dataset):
    def __init__(self, files):
        from PIL import Image
        import numpy as np

        self.x = torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
                                  ).permute(0, 3, 1, 2).contiguous()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i].float().div(255.0)


def finetune(cfg: dict, base_ckpt: Path, train_files, out: Path, device, log=print) -> dict:
    seed = int(cfg["seed"])
    set_seed(seed, strict=False)
    out.mkdir(parents=True, exist_ok=True)
    wm = load_wmnet(base_ckpt, device)
    net = wm.net.train()
    target = float(cfg.get("target_psnr", 40.0))
    pool = POOLS[cfg["pool"]]
    names, weights = list(pool), list(pool.values())
    rng = random.Random(seed)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=float(cfg.get("lr", 1e-4)))
    vae = VAERegen(TRAIN_VAE).to(device) if "vae" in pool else None
    chans = None
    if "platform" in pool:
        prof = load_profiles(cfg["profiles"])
        chans = [DiffChannel(prof[p], upload_scales=(1, 2, 4), seed=seed + i) for i, p in enumerate(PLATFORMS)]
    rem = ropt = None
    if "remover" in pool:
        rem = LearnedRemover(float(cfg.get("remover_db", 32.0))).to(device)
        ropt = torch.optim.Adam(rem.parameters(), lr=float(cfg.get("remover_lr", 2e-4)))
    ds = PNGDataset(train_files)
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(ds, batch_size=int(cfg.get("batch_size", 16)), shuffle=True, drop_last=True, generator=g,
                    num_workers=2)
    msg_gen = torch.Generator().manual_seed(seed + 1)
    steps_total = int(cfg["steps"])
    half = 0.5 * torch.ones(1, device=device)

    def embed(x, m):
        return project_to_psnr(x, net.encoder.residual(x, m), target)

    def remover_step(x, m):
        with torch.no_grad():
            xw = ste_quantize(embed(x, m)).detach()
        y = rem(xw)
        logits = net.decoder(y)
        lr_ = F.binary_cross_entropy_with_logits(logits, half.expand_as(logits))  # minimal at logits == 0
        ropt.zero_grad(set_to_none=True)
        lr_.backward()
        ropt.step()
        return float(lr_.detach())

    info = {"cfg": cfg, "base": str(base_ckpt), "log": []}
    t0 = time.time()
    if rem is not None:  # warm-up of the remover against the initial model
        net.eval()
        it = iter(dl)
        for _ in range(int(cfg.get("remover_warmup", 300))):
            try:
                x = next(it)
            except StopIteration:
                it = iter(dl)
                x = next(it)
            x = x.to(device)
            m = torch.randint(0, 2, (x.shape[0], 64), generator=msg_gen).float().to(device)
            remover_step(x, m)
        net.train()
    step, stats = 0, {}
    while step < steps_total:
        for x in dl:
            x = x.to(device, non_blocking=True)
            m = torch.randint(0, 2, (x.shape[0], 64), generator=msg_gen).float().to(device)
            kind = rng.choices(names, weights)[0]
            xw = embed(x, m)
            if kind == "p1":
                y, _ = apply_training_noise(xw, x, rng)
            elif kind == "platform":
                y = rng.choice(chans)(xw)
            elif kind == "vae":
                y = ste_quantize(vae(xw.clamp(0, 1)))
            else:
                rem.eval()
                y = ste_quantize(rem(xw.clamp(0, 1)))
                rem.train()
            logits = net.decoder(y)
            loss = F.binary_cross_entropy_with_logits(logits, m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if rem is not None:
                remover_step(x, m)
            with torch.no_grad():
                acc = float(((logits > 0).float() == m).float().mean())
            s = stats.setdefault(kind, [0, 0.0, 0.0])
            s[0] += 1
            s[1] += float(loss)
            s[2] += acc
            step += 1
            if step % 250 == 0 or step == steps_total:
                rec = {"step": step, "sec": round(time.time() - t0, 1),
                       **{k: {"n": v[0], "loss": round(v[1] / v[0], 4), "acc": round(v[2] / v[0], 4)}
                          for k, v in stats.items()}}
                info["log"].append(rec)
                log(json.dumps(rec))
                stats = {}
            if step >= steps_total:
                break
    st = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    st["net"] = net.state_dict()
    st["advprov"] = {"cfg": cfg, "steps": steps_total}
    st["objective"] = {**(st.get("objective") or {}), "kind": "psnr_projection", "target_psnr": target}
    torch.save(st, out / "final.pt")
    if rem is not None:
        torch.save(rem.state_dict(), out / "remover.pt")
    info["seconds"] = time.time() - t0
    if device.type == "cuda":
        info["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
    (out / "train_info.json").write_text(json.dumps(info, indent=1))
    return info
