"""Per-seed exact-identifier recovery (idok) for every model, attack and dataset -> docs/results/per_seed.json.
Source: results/<tag>/eval/<ds>__<model>-s<seed>.npz extracted from the r/<tag> result branches."""
import json, glob, re
from pathlib import Path
import numpy as np
out = {}
for f in sorted(glob.glob("results/*/eval/*.npz")):
    if "__adapt" in f:
        continue
    tag = Path(f).parts[1]
    ds, model = Path(f).stem.split("__")
    z = np.load(f)
    for k in z.files:
        if k.endswith("__idok"):
            out.setdefault(f"{ds}/{model}", {}).setdefault(k[:-6], {})[tag] = round(float(z[k].mean()), 4)
for f in sorted(glob.glob("results/*/eval/*__adapt.npz")):
    tag = Path(f).parts[1]; ds, model, _ = Path(f).stem.split("__")
    z = np.load(f)
    for k in z.files:
        if k.endswith("__idok"):
            out.setdefault(f"{ds}/{model}", {}).setdefault(k[:-6], {})[tag] = round(float(z[k].mean()), 4)
json.dump(out, open("docs/results/per_seed.json", "w"), indent=1)
print(len(out))
