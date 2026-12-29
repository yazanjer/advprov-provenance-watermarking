"""Removal operators: regeneration through pretrained autoencoders / codecs / a diffusion model, and a
learned remover network with a hard image-quality budget.

All operators take and return float tensors in [0, 1], shape (B, 3, H, W), on the module's device.
Training uses ``VAERegen(TRAIN_VAE)`` (differentiable) and ``LearnedRemover``; every other operator is
held out for testing.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN_VAE = "stabilityai/sd-vae-ft-mse"          # seen in training
HELDOUT_VAES = {"vae_sdxl": "madebyollin/sdxl-vae-fp16-fix", "vae_sd2": "stabilityai/sd-vae-ft-ema"}


def project_residual(x: torch.Tensor, r: torch.Tensor, psnr: float, eps: float = 1e-12) -> torch.Tensor:
    """x + r rescaled per image so that PSNR(x + r, x) == psnr (before clamping)."""
    mse_t = 10.0 ** (-psnr / 10.0)
    cur = r.pow(2).mean(dim=(1, 2, 3), keepdim=True)
    return x + r * torch.sqrt(mse_t / (cur + eps))


class VAERegen(nn.Module):
    """Encode-decode through a pretrained KL autoencoder (posterior mean; deterministic)."""

    def __init__(self, repo: str = TRAIN_VAE, scale: int = 1, dtype=torch.float32):
        super().__init__()
        from diffusers import AutoencoderKL

        self.vae = AutoencoderKL.from_pretrained(repo, torch_dtype=dtype).eval()
        self.vae.requires_grad_(False)
        self.scale, self.dtype = scale, dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        z = x if self.scale == 1 else F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        z = (z * 2 - 1).to(self.dtype)
        lat = self.vae.encode(z).latent_dist.mean
        y = self.vae.decode(lat).sample.float()
        y = ((y + 1) / 2).clamp(0, 1)
        if self.scale != 1:
            y = F.interpolate(y, size=(h, w), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        return y


class TAESDRegen(nn.Module):
    def __init__(self, repo: str = "madebyollin/taesd"):
        super().__init__()
        from diffusers import AutoencoderTiny

        self.ae = AutoencoderTiny.from_pretrained(repo).eval()
        self.ae.requires_grad_(False)

    def forward(self, x):
        y = self.ae.decode(self.ae.encode(x * 2 - 1).latents).sample
        return ((y + 1) / 2).clamp(0, 1)


class CodecRegen(nn.Module):
    """Learned image codecs (CompressAI zoo, pretrained; WAVES-style regeneration). Quantised latents (forward pass)."""

    def __init__(self, arch: str = "bmshj2018-factorized", quality: int = 3):
        super().__init__()
        from compressai.zoo import models

        self.net = models[arch](quality=quality, pretrained=True).eval()
        self.net.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):
        h, w = x.shape[-2:]
        p = 64
        ph, pw = (p - h % p) % p, (p - w % p) % p
        xp = F.pad(x, (0, pw, 0, ph), mode="replicate")
        # eval-mode forward = rounded latents decoded (same x_hat as compress/decompress, no entropy coding)
        y = self.net(xp)["x_hat"]
        return y[..., :h, :w].clamp(0, 1)


class DiffusionRegen:
    """Img2img regeneration with SD-Turbo (Stability AI) at a given strength; images are upsampled to 512."""

    def __init__(self, device, repo: str = "stabilityai/sd-turbo", steps: int = 4):
        from diffusers import AutoPipelineForImage2Image

        self.pipe = AutoPipelineForImage2Image.from_pretrained(repo, torch_dtype=torch.float16).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.steps, self.device = steps, device

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, strength: float, seed: int = 0) -> torch.Tensor:
        h, w = x.shape[-2:]
        up = F.interpolate(x, size=(512, 512), mode="bicubic", align_corners=False).clamp(0, 1)
        g = torch.Generator(device=self.device).manual_seed(seed)
        out = self.pipe(prompt=[""] * x.shape[0], image=up.half(), strength=strength, guidance_scale=0.0,
                        num_inference_steps=self.steps, generator=g, output_type="pt").images
        y = F.interpolate(out.float(), size=(h, w), mode="bicubic", align_corners=False, antialias=True)
        return y.clamp(0, 1).to(x.device)


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())


class LearnedRemover(nn.Module):
    """Small U-Net predicting an additive residual that is projected to a fixed PSNR budget w.r.t. its
    input (the watermarked image): the attacker spends exactly ``budget_db`` of distortion."""

    def __init__(self, budget_db: float = 32.0, ch: int = 32):
        super().__init__()
        self.budget = budget_db
        self.e1, self.e2, self.e3 = _block(3, ch), _block(ch, 2 * ch), _block(2 * ch, 4 * ch)
        self.d2, self.d1 = _block(6 * ch, 2 * ch), _block(3 * ch, ch)
        self.out = nn.Conv2d(ch, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.e1(x * 2 - 1)
        b = self.e2(F.avg_pool2d(a, 2))
        c = self.e3(F.avg_pool2d(b, 2))
        d = self.d2(torch.cat([F.interpolate(c, scale_factor=2), b], 1))
        e = self.d1(torch.cat([F.interpolate(d, scale_factor=2), a], 1))
        r = self.out(e)
        return project_residual(x, r, self.budget).clamp(0, 1)


def ste_quantize(y: torch.Tensor) -> torch.Tensor:
    """8-bit rounding with a straight-through gradient."""
    return y + (torch.round(y.clamp(0, 1) * 255) / 255 - y).detach()
