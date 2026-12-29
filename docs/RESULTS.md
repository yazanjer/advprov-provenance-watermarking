# RESULTS - (AdvProv)

Source of every number in the manuscript (manuscript/ijies/paper.md).

## Provenance
- Grid code: commit 56b8a7c (Amendment 1 in docs/PREREG_GRID.md: 35 dB, pool {P1 .2, platform .2, SD-VAE .4, remover .2}, lr 3e-4, 10,000 steps, batch 16, platform eval upload scale 1, codec forward pass).
- Result branches: r/main-s0 ... r/main-s4 (Paper 1 re-projected, Control, AdvProv, TrustMark-Q; seed s, Paper 1 checkpoint s mod 4), r/abl-s0 ... r/abl-s2 (no_vae, no_remover, no_platform). Per-image files: results/<tag>/eval/<ds>__<model>-s<seed>.npz (+ __adapt.npz).
- Weights: archive (advprov_<tag>_<model>-s<seed>.pt), Zenodo record 23534239.
- Test data: COCO 2017 test list of Paper 1 (1,000 images, 128 px), DIV2K validation (1,000 crops).

## Derived files (all committed)
| File | Script | Content |
|:--|:--|:--|
| docs/results/summary.json | scripts/analyze.py | mean/SD/n over seeds per model x attack x metric; fidelity |
| docs/results/tests.json | scripts/analyze.py | paired Wilcoxon + Holm + two-level bootstrap CI (AdvProv vs each comparator) |
| docs/results/per_seed.json | scripts/per_seed.py | exact-ID recovery per seed |
| docs/results/c2pa.json | scripts/c2pa_eval.py | C2PA manifest recovery, false binding (seed 0, 1,000 manifests) |
| manuscript/ijies/out/tables.md | manuscript/figs/paper_assets.py | manuscript tables and figure checks |

## Headline (COCO, exact-identifier recovery, AdvProv vs Control, 5 seeds)
- SDXL autoencoder 20.4 vs 3.2 (+17.2, CI +9.7..+24.6, Holm p<0.001); Cheng q3 14.4 vs 0.2; TAESD 4.7 vs 0.0; Balle q3 4.5 vs 0.0; composed chains +14.2..+16.3.
- Diffusion 0.25: 23.9 vs 23.1 (n.s., p_Holm 0.069). Diffusion 0.50 and Balle q1: ~0 for all.
- Platforms: 90.1-93.2 vs 100 (all sig. worse). Pre-registered non-inferiority (-2 pp) FAILED on clean, JPEG 50, platforms.
- Resize 0.5: 48.5 +- 42.3 vs 99.7; JPEG 30: 64.6 +- 39.4 vs 96.2 (seeds 2 and 3 collapse).
- Adaptive remover: AdvProv 0.0 at 32 and 38 dB (Control 4.7 / 36.9).
- Detection TPR (45/64 bits): SDXL 84.4 vs 27.6; empirical FPR <= 0.27 %.
- DIV2K: SDXL 54.0 vs 22.0; TAESD 30.3 vs 0.9.
- Ablations: no_vae = Control on regeneration (VAE term drives the gain); no_remover numerically higher everywhere, matched-seed CIs on regeneration reach 0.
- C2PA: false binding 0 everywhere; 3.6-7.7 % of unmarked images decode to a syntactically valid (unregistered) ID.
- Fidelity COCO: AdvProv 35.18 dB / SSIM 0.940 / LPIPS 0.037; Control 35.25 / 0.949 / 0.020.
