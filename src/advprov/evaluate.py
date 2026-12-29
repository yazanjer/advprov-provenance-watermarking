"""Common evaluation harness (every method, every attack, same images, same payloads).

Per image and attack it stores: bit accuracy over the 64 embedded bits, number of matching bits
(verification score), exact identifier recovery after BCH decoding, and the attacker's output quality
(PSNR of the attacked image w.r.t. the watermarked one). The same attack applied to the UNMARKED image
gives the negatives used for TPR at a fixed FPR and for the false-binding rate.
"""
from __future__ import annotations

import os
import io
import json
import random
import time
from pathlib import Path
from typing import Callable, Dict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from trackd_wm.attacks import blur, gaussian_noise, jpeg, quantize_8bit
from trackd_wm.train import load_wmnet

from . import ecc
from .removers import TRAIN_VAE, CodecRegen, LearnedRemover, TAESDRegen, VAERegen, ste_quantize
from .simulator import PLATFORMS, load_profiles, real_channel

# -------------------------------------------------------------------------------------------- attacks
def _pil_each(x, fn):
    out = []
    for img in x:
        a = (quantize_8bit(img).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        b = fn(a)
        out.append(torch.from_numpy(np.ascontiguousarray(b)).permute(2, 0, 1).float().div(255))
    return torch.stack(out).to(x.device)


def webp(x, q=50):
    def f(a):
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, format="WEBP", quality=q)
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB"))
    return _pil_each(x, f)


def resize(x, f=0.5):
    h, w = x.shape[-2:]
    y = F.interpolate(x, scale_factor=f, mode="bilinear", align_corners=False, antialias=True)
    return quantize_8bit(F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False))


def platform(x, profile, seed, scale=int(os.environ.get("PLAT_SCALE", "1"))):
    """Treat the image as an upload of ``scale`` x its size (bicubic), pass it through the calibrated real
    pipeline (libjpeg with the platform's tables, chroma subsampling, resize rule, tone/sharpen), and bring
    the served image back to the network resolution."""
    h, w = x.shape[-2:]
    rng = random.Random(seed)

    def f(a):
        im = Image.fromarray(a).resize((w * scale, h * scale), Image.BICUBIC)
        b = real_channel(np.asarray(im), profile, rng)
        return np.asarray(Image.fromarray(b).resize((w, h), Image.BICUBIC))
    return _pil_each(x, f)


class Attacks:
    """Registry built lazily on a device; heavy models are loaded on first use."""

    LIGHT = ["clean", "jpeg90", "jpeg70", "jpeg50", "jpeg30", "webp50", "blur1", "noise02", "resize05"]
    PLATFORM = [f"plat_{p}" for p in PLATFORMS]
    REGEN = ["vae_seen", "vae_sdxl", "vae_ema", "taesd", "bmshj_q3", "bmshj_q1", "cheng_q3"]
    COMPOSED = ["comp_sdxl_whatsapp", "comp_instagram_bmshj3", "comp_whatsapp_vae_sdxl"]
    HEAVY = ["diff_025", "diff_050", "tm_remover"]

    def __init__(self, device, profiles_path):
        self.dev = device
        self.prof = load_profiles(profiles_path)
        self._m = {}
        self.custom: Dict[str, Callable] = {}

    def _get(self, key, ctor):
        if key not in self._m:
            self._m[key] = ctor()
        return self._m[key]

    @torch.no_grad()
    def __call__(self, name: str, x: torch.Tensor, seed: int = 0) -> torch.Tensor:
        d = self.dev
        x = quantize_8bit(x.to(d))
        if name in self.custom:
            return quantize_8bit(self.custom[name](x))
        if name == "clean":
            return x
        if name.startswith("jpeg"):
            return jpeg(x, int(name[4:]))
        if name == "webp50":
            return webp(x, 50)
        if name == "blur1":
            return blur(x, 1.0)
        if name == "noise02":
            return gaussian_noise(x, 0.02)
        if name == "resize05":
            return resize(x, 0.5)
        if name.startswith("plat_"):
            return platform(x, self.prof[name[5:]], seed)
        if name == "vae_seen":
            return quantize_8bit(self._get(name, lambda: VAERegen(TRAIN_VAE).to(d))(x))
        if name == "vae_sdxl":
            return quantize_8bit(self._get(name, lambda: VAERegen("madebyollin/sdxl-vae-fp16-fix").to(d))(x))
        if name == "vae_ema":
            return quantize_8bit(self._get(name, lambda: VAERegen("stabilityai/sd-vae-ft-ema").to(d))(x))
        if name == "taesd":
            return quantize_8bit(self._get(name, lambda: TAESDRegen().to(d))(x))
        if name.startswith("bmshj_q"):
            q = int(name[-1])
            return quantize_8bit(self._get(name, lambda: CodecRegen("bmshj2018-factorized", q).to(d))(x))
        if name == "cheng_q3":
            return quantize_8bit(self._get(name, lambda: CodecRegen("cheng2020-anchor", 3).to(d))(x))
        if name == "comp_sdxl_whatsapp":
            return self("plat_whatsapp", self("vae_sdxl", x), seed)
        if name == "comp_whatsapp_vae_sdxl":
            return self("vae_sdxl", self("plat_whatsapp", x, seed))
        if name == "comp_instagram_bmshj3":
            return self("bmshj_q3", self("plat_instagram", x, seed))
        if name.startswith("diff_"):
            from .removers import DiffusionRegen
            pipe = self._get("diff", lambda: DiffusionRegen(d))
            return quantize_8bit(pipe(x, int(name[5:]) / 100.0, seed=seed))
        if name == "tm_remover":
            tm = self._get("tm", lambda: _trustmark(d))
            return _pil_each(x, lambda a: np.asarray(tm.remove_watermark(Image.fromarray(a)).convert("RGB")))
        raise KeyError(name)


# -------------------------------------------------------------------------------------------- methods
class WMNetMethod:
    def __init__(self, ckpt, device, psnr=None):
        self.wm = load_wmnet(Path(ckpt), device)
        if psnr is not None:          # evaluate every model at the same matched fidelity
            self.wm.project_psnr = float(psnr)

    def embed(self, x, bits):
        return quantize_8bit(self.wm.embed(x, bits))

    @torch.no_grad()
    def logits(self, y):
        return self.wm.net.decoder(y.to(self.wm.device))


def _trustmark(device, model_type="Q"):
    from trustmark import TrustMark
    return TrustMark(verbose=False, model_type=model_type, use_ECC=False, device=str(device), loadRemover=True)


class TrustMarkMethod:
    """TrustMark (Bui et al. 2025, Adobe; released checkpoint) carrying the SAME 64-bit BCH payload: raw mode
    (no TrustMark ECC), 100 bits = our 64 bits + the first 36 repeated; decoding reads the first 64 bits.
    Strength is set once on the validation split to reach the target PSNR."""

    def __init__(self, device, model_type="Q", strength=1.0):
        self.tm = _trustmark(device, model_type)
        self.dev, self.s = device, strength

    def embed(self, x, bits):
        out = []
        for img, b in zip(x, bits):
            sec = "".join(str(int(v)) for v in b.tolist()) + "".join(str(int(v)) for v in b[:36].tolist())
            a = (quantize_8bit(img).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            st = self.tm.encode(Image.fromarray(a), sec, MODE="binary", WM_STRENGTH=self.s)
            out.append(torch.from_numpy(np.asarray(st.convert("RGB")).copy()).permute(2, 0, 1).float().div(255))
        return torch.stack(out).to(x.device)

    @torch.no_grad()
    def logits(self, y):
        res = self.tm.model_resolution_dec
        z = F.interpolate(y.to(self.dev), size=(res, res), mode="bilinear", align_corners=False) * 2 - 1
        return self.tm.decoder.decoder(z)[:, :64].float()

    def calibrate(self, x, bits, target=40.0):
        lo, hi = 0.05, 4.0
        for _ in range(14):
            self.s = (lo + hi) / 2
            p = psnr(self.embed(x, bits), x).mean().item()
            lo, hi = (self.s, hi) if p > target else (lo, self.s)
        return self.s


# -------------------------------------------------------------------------------------------- metrics
def psnr(a, b):
    mse = (a - b).pow(2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
    return -10 * torch.log10(mse)


def decode_ids(hard: np.ndarray):
    ids = np.full(len(hard), -1, dtype=np.int64)
    for i, b in enumerate(hard):
        d, _ = ecc.decode_bits(b)
        if d is not None:
            ids[i] = d
    return ids


def payloads(n, seed):
    ids = ecc.random_ids(n, seed)
    return ids.astype(np.int64), torch.from_numpy(np.stack([ecc.encode_id(int(i)) for i in ids])).float()


@torch.no_grad()
def fidelity(xw, x, lp=None):
    from pytorch_msssim import ssim
    out = {"psnr": psnr(xw, x).cpu().numpy(), "ssim": ssim(xw, x, data_range=1.0, size_average=False).cpu().numpy()}
    if lp is not None:
        out["lpips"] = lp(xw * 2 - 1, x * 2 - 1).flatten().cpu().numpy()
    return out


def run_eval(method, name, X: torch.Tensor, ids, bits, attacks: Attacks, attack_names, out_npz: Path,
             neg_cache: Dict, batch: int = 50, log=print):
    """Evaluate one method on one image set. ``neg_cache[attack]`` holds the attacked unmarked images
    (uint8, shared across methods)."""
    dev = attacks.dev
    res = {"ids": ids}
    xw_all = []
    for i in range(0, len(X), batch):
        xw_all.append(method.embed(X[i:i + batch].to(dev), bits[i:i + batch].to(dev)).cpu())
    XW = torch.cat(xw_all)
    try:
        import lpips
        lp = attacks._get("lpips", lambda: lpips.LPIPS(net="alex", verbose=False).to(dev))
    except Exception:  # noqa: BLE001  (weights unreachable: LPIPS omitted)
        lp = None
    fid = {k: [] for k in (("psnr", "ssim", "lpips") if lp is not None else ("psnr", "ssim"))}
    for i in range(0, len(X), batch):
        f = fidelity(XW[i:i + batch].to(dev), X[i:i + batch].to(dev), lp)
        for k in fid:
            fid[k].append(f[k])
    for k in fid:
        res[f"fid_{k}"] = np.concatenate(fid[k])
    B = bits.numpy().astype(np.uint8)
    for a in attack_names:
        t0 = time.time()
        acc, match, idok, qa, nmatch, nid = [], [], [], [], [], []
        if a not in neg_cache:
            neg_cache[a] = torch.cat([(attacks(a, X[i:i + batch], seed=1000 + i) * 255).round().byte().cpu()
                                      for i in range(0, len(X), batch)])
        for i in range(0, len(X), batch):
            xw = XW[i:i + batch].to(dev)
            y = attacks(a, xw, seed=i)
            hard = (method.logits(y) > 0).cpu().numpy().astype(np.uint8)
            b = B[i:i + batch]
            match.append((hard == b).sum(1))
            idok.append(decode_ids(hard) == ids[i:i + batch])
            qa.append(psnr(y, xw).cpu().numpy())
            y0 = neg_cache[a][i:i + batch].float().div(255).to(dev)
            h0 = (method.logits(y0) > 0).cpu().numpy().astype(np.uint8)
            nmatch.append((h0 == b).sum(1))
            nid.append(decode_ids(h0))
        res[f"{a}__match"] = np.concatenate(match).astype(np.int16)
        res[f"{a}__idok"] = np.concatenate(idok)
        res[f"{a}__qpsnr"] = np.concatenate(qa).astype(np.float32)
        res[f"{a}__negmatch"] = np.concatenate(nmatch).astype(np.int16)
        res[f"{a}__negid"] = np.concatenate(nid)
        log(json.dumps({"method": name, "attack": a, "acc": round(float(res[f"{a}__match"].mean() / 64), 4),
                        "idok": round(float(res[f"{a}__idok"].mean()), 4), "sec": round(time.time() - t0, 1)}))
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **res)
    return res


def train_adaptive_remover(method: WMNetMethod, train_X: torch.Tensor, budget_db: float, steps: int, device,
                           seed: int = 0, batch: int = 16) -> LearnedRemover:
    """White-box adaptive attacker: a fresh remover trained against the FROZEN final model (encoder used only
    to produce watermarked training images, decoder gradients used to remove)."""
    torch.manual_seed(seed)
    rem = LearnedRemover(budget_db).to(device)
    opt = torch.optim.Adam(rem.parameters(), lr=2e-4)
    net = method.wm.net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    g = torch.Generator().manual_seed(seed)
    for s in range(steps):
        idx = torch.randint(0, len(train_X), (batch,), generator=g)
        x = train_X[idx].to(device)
        m = torch.randint(0, 2, (batch, 64), generator=g).float().to(device)
        with torch.no_grad():
            xw = method.embed(x, m)
        logits = net.decoder(ste_quantize(rem(xw)))
        loss = F.binary_cross_entropy_with_logits(logits, 0.5 * torch.ones_like(logits))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    rem.eval()
    return rem
