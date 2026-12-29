# Pre-registration of the Paper III grid (written 2026-12-20 ~14:30 UTC, before any grid result)

Design: fine-tuning from Paper I V2 (seed s mod 4), 6,250 steps, batch 16, Adam 1e-4, residual projected to 40 dB.
Configurations: advprov, control (5 seeds each, s = 0..4); ablations no_vae, no_remover, no_platform (seeds 0..2).
References: unchanged Paper I V2 (seeds 0..3), TrustMark-Q (released, same 64-bit payload, strength set to 40 dB on 200 validation images).
Payload: 32-bit identifier + BCH(t = 5) parity + 5 sync bits. Detection: >= 45 of 64 bits match (analytic FPR 7.8e-4 <= 0.1 %).

## Primary family (confirmatory): advprov - control, exact-identifier recovery, COCO test (1,000 images)
Held-out removal and platform conditions: vae_sdxl, taesd, bmshj_q3, cheng_q3, diff_025, tm_remover, adapt_32,
comp_sdxl_whatsapp, comp_whatsapp_vae_sdxl, comp_instagram_bmshj3, plat_instagram, plat_twitter, plat_whatsapp,
plat_facebook, plat_telegram (15 tests). Unit = image; per-image recovery averaged over the 5 seeds; two-sided
Wilcoxon signed-rank; Holm over the 15 tests; 95 % two-level bootstrap CI (seeds, then images; 10,000 resamples).
Claim supported if advprov > control after Holm on the regeneration conditions (vae_sdxl, taesd, bmshj_q3, cheng_q3)
and is not lower (CI lower bound > -2 pp) on clean, JPEG 50 and the five platforms.

## Secondary (descriptive, Holm within family)
Bit accuracy and TPR@0.1 % FPR on the same conditions; DIV2K transfer; seen conditions (vae_seen, adapt_38,
bmshj_q1, diff_050); ablations vs advprov (seeds 0..2); TrustMark-Q and Paper I V2 as references; fidelity
(PSNR, SSIM, LPIPS) of the watermarked images; C2PA manifest recovery and false-binding rate.

## Amendment 1 (2026-12-20 ~15:20 UTC, before any grid result; only pilot runs on 100-200 images existed)
Reason: training-length pilots (r/dyn-a, r/dyn-c35, r/dyn-d38). At 40 dB the bit accuracy after the training VAE stayed
flat near 0.60 for 6,000 steps (lr 1e-4 and 3e-4), and TrustMark-Q and Paper I V2 were also at chance under every
regeneration operator (r/pilot2). At 35 dB the training-VAE bit accuracy rose steadily (0.60 -> 0.77 by step 3,000).
Changes (chosen by the authors before any grid result):
1. Matched fidelity P = 35 dB for every model (fine-tuned, control, ablations, Paper I V2 re-projected, TrustMark
   strength re-calibrated on validation). Fine-tuned checkpoints record P; evaluation projects every WMNet model to P.
2. Pool of the proposed model: P1 0.2, platform 0.2, VAE 0.4, remover 0.2; ablations remove one component and
   renormalise (no_vae 1/3 each; no_remover P1 .25, platform .25, VAE .5; no_platform P1 .25, VAE .5, remover .25).
3. Adam lr 3e-4 for every fine-tuned configuration (control included); steps N = 10,000 for every configuration.
4. Evaluation: platform channels at upload scale 1 (the scale-4 upload was at ceiling for every model in the pilot);
   learned codecs evaluated with their quantised forward pass (same x_hat as entropy coding, 50x faster).
Endpoints, conditions, statistics and the decision rule are unchanged.
