"""Aggregate r/<tag> results into tables and the pre-registered tests (docs/PREREG_GRID.md).
  python scripts/analyze.py --root <dir with results/<tag>/eval/*.npz> --out docs/results"""
import argparse, glob, json, os, re
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

K = 45
PRIMARY = ["vae_sdxl", "taesd", "bmshj_q3", "cheng_q3", "diff_025", "tm_remover", "adapt_32", "comp_sdxl_whatsapp",
           "comp_whatsapp_vae_sdxl", "comp_instagram_bmshj3", "plat_instagram", "plat_twitter", "plat_whatsapp",
           "plat_facebook", "plat_telegram"]
NONINF = ["clean", "jpeg50", "plat_instagram", "plat_twitter", "plat_whatsapp", "plat_facebook", "plat_telegram"]


def load(root):
    data = defaultdict(dict)  # (ds, method) -> dict of arrays
    for f in glob.glob(os.path.join(root, "results", "*", "eval", "*.npz")):
        if "/pilot" in f:
            continue
        b = os.path.basename(f)[:-4].split("__")
        ds, m = b[0], b[1]
        z = np.load(f)
        data[(ds, m)].update({k: z[k] for k in z.files})
    return data


def family(m):
    return re.sub(r"-s\d+$", "", m)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def hboot(A, B, reps=10000, seed=0):
    """A, B: (seeds, images) per-image metric; paired by seed index and image. Two-level bootstrap of mean(A-B)."""
    rng = np.random.default_rng(seed)
    D = A - B
    s, n = D.shape
    out = np.empty(reps)
    for r in range(reps):
        si = rng.integers(0, s, s)
        ii = rng.integers(0, n, n)
        out[r] = D[si][:, ii].mean()
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    data = load(a.root)
    attacks = sorted({k.split("__")[0] for v in data.values() for k in v if k.endswith("__idok")})
    fams = defaultdict(lambda: defaultdict(list))
    for (ds, m), d in data.items():
        fams[(ds, family(m))]["members"].append(m)
    table = {}
    for (ds, fam), info in sorted(fams.items()):
        rows = {}
        mem = sorted(info["members"])
        ids_reg = None
        for at in attacks + ["fidelity"]:
            vals = defaultdict(list)
            for m in mem:
                d = data[(ds, m)]
                if at == "fidelity":
                    for q in ("psnr", "ssim", "lpips"):
                        if f"fid_{q}" in d:
                            vals[q].append(float(d[f"fid_{q}"].mean()))
                    continue
                if f"{at}__idok" not in d:
                    continue
                reg = set(d["ids"].tolist())
                vals["acc"].append(float(d[f"{at}__match"].mean() / 64))
                vals["idok"].append(float(d[f"{at}__idok"].mean()))
                vals["tpr"].append(float((d[f"{at}__match"] >= K).mean()))
                vals["fpr"].append(float((d[f"{at}__negmatch"] >= K).mean()))
                vals["false_bind"].append(float(np.isin(d[f"{at}__negid"], list(reg)).mean()))
                vals["att_psnr"].append(float(d[f"{at}__qpsnr"].mean()))
            if vals:
                rows[at] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                                "n": len(v)} for k, v in vals.items()}
        table[f"{ds}/{fam}"] = rows
    json.dump(table, open(os.path.join(a.out, "summary.json"), "w"), indent=1)

    def mat(ds, fam, at, key="idok"):
        mem = sorted(m for (d, m) in data if d == ds and family(m) == fam and f"{at}__{key}" in data[(d, m)])
        mem = sorted(mem, key=lambda m: int(m.split("-s")[-1]))
        X = [data[(ds, m)][f"{at}__{key}"].astype(float) / (64 if key == "match" else 1) for m in mem]
        return np.stack(X) if X else None, mem

    tests = {}
    for ds in ("coco", "div2k"):
        for other in ("control", "p1v2", "no_vae", "no_remover", "no_platform"):
            res = {}
            for key in ("idok", "match"):
                ps, rows = [], []
                for at in (PRIMARY if ds == "coco" else [p for p in PRIMARY if p not in ("diff_025", "tm_remover", "adapt_32")]) + ["clean", "jpeg50", "vae_seen", "bmshj_q1", "diff_050", "adapt_38", "webp50", "resize05"]:
                    A, ma = mat(ds, "advprov", at, key); B, mb = mat(ds, other, at, key)
                    if A is None or B is None:
                        continue
                    s = min(len(A), len(B)); A2, B2 = A[:s], B[:s]
                    a_img, b_img = A2.mean(0), B2.mean(0)
                    diff = a_img - b_img
                    p = float(wilcoxon(a_img, b_img, zero_method="zsplit").pvalue) if np.any(diff != 0) else 1.0
                    rows.append({"attack": at, "advprov": float(a_img.mean()), other: float(b_img.mean()),
                                 "diff": float(diff.mean()), "ci95": hboot(A2, B2, reps=2000 if key == "match" else 10000),
                                 "p": p, "seeds": s, "primary": at in PRIMARY})
                prim = [r for r in rows if r["primary"]]
                if prim:
                    for r, ph in zip(prim, holm([r["p"] for r in prim])):
                        r["p_holm"] = float(ph)
                res[key] = rows
            tests[f"{ds}/advprov_vs_{other}"] = res
    json.dump(tests, open(os.path.join(a.out, "tests.json"), "w"), indent=1)
    print(json.dumps({k: [(r["attack"], round(r["diff"], 3), [round(c, 3) for c in r["ci95"]], r.get("p_holm"))
                          for r in v.get("idok", [])] for k, v in tests.items() if "control" in k}, indent=0)[:4000])


if __name__ == "__main__":
    main()
