"""End-to-end C2PA soft-binding check on the grid outputs (CPU).
For each test image a manifest with its identifier is signed and registered; after each attack the decoded identifier
(the embedded one when Eq. (3) recovered it, otherwise a rejection) is resolved and validated. Attacked unmarked images
use the identifier they actually decoded to (negid). Writes docs/results/c2pa.json.
  python scripts/c2pa_eval.py --root . --tag main-s0 --seed 0"""
import argparse, io, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "src")
from advprov.c2pa_layer import LocalResolver, make_test_chain

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="."); ap.add_argument("--tag", default="main-s0"); ap.add_argument("--seed", default="0")
a = ap.parse_args()
ev = Path(a.root) / "results" / a.tag / "eval"
chain = make_test_chain(Path("/tmp/c2pa_chain"))
R = LocalResolver(chain["chain"], chain["key"], chain["ca"])
z0 = np.load(ev / f"coco__advprov-s{a.seed}.npz")
ids = z0["ids"]
rng = np.random.default_rng(0)
t0 = time.time()
for i, ident in enumerate(ids):           # stand-in pixels: the manifest binds to the identifier, not to these bytes
    buf = io.BytesIO(); Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)).save(buf, "PNG")
    R.register(int(ident), buf.getvalue())
t_sign = (time.time() - t0) / len(ids)
out = {"n": int(len(ids)), "sign_ms_per_image": round(1000 * t_sign, 2), "methods": {}}
ATT = ["clean", "jpeg50", "plat_instagram", "plat_whatsapp", "vae_sdxl", "taesd", "cheng_q3", "comp_whatsapp_vae_sdxl", "diff_025"]
t1 = time.time(); nres = 0
for m in [f"advprov-s{a.seed}", f"control-s{a.seed}", f"p1v2-s{a.seed}"]:
    z = np.load(ev / f"coco__{m}.npz"); res = {}
    for at in ATT:
        ok = z[f"{at}__idok"]
        rec = 0
        for i in range(len(ids)):
            r = R.resolve_and_validate(int(ids[i]) if ok[i] else None); nres += 1
            rec += int(r["found"] and r["signature_ok"] and r["binding_matches"])
        neg = z[f"{at}__negid"]
        fb = 0
        for d in neg:
            r = R.resolve_and_validate(None if d < 0 else int(d)); nres += 1
            fb += int(r["found"] and r["signature_ok"])
        res[at] = {"manifest_recovery": rec / len(ids), "false_binding": fb / len(ids),
                   "neg_syntactically_valid_id": float((neg >= 0).mean())}
    out["methods"][m] = res
out["resolve_ms"] = round(1000 * (time.time() - t1) / nres, 3)
st = R.c2pa.Reader("image/png", io.BytesIO(R.store[int(ids[0])])).get_validation_state()
out["example_validation_state"] = st
Path("docs/results").mkdir(parents=True, exist_ok=True)
json.dump(out, open("docs/results/c2pa.json", "w"), indent=1)
print(json.dumps(out, indent=1)[:2500])
