"""Paired per-subject gains for the timing-free MEG-XL cross-subject run (kaggle/megxl_shortcut with XSUB_SUBJECTS).

Usage: python scripts/analyze_megxl_xsub.py results/<run>/shortcut_result.json [more seeds ...]
Seeds are averaged per subject first, then 95 % bootstrap CI over subjects (same as analyze_calibration.py).
"""
import json, sys

import numpy as np

from analyze_calibration import summarise


def main(paths):
    runs = [json.load(open(p))["xsub"]["per_subject"] for p in paths]
    subs = sorted(set.intersection(*(set(r) for r in runs)), key=lambda s: int(s.split("-")[1]))
    val = lambda key: {s: float(np.mean([r[s][key] for r in runs])) for s in subs}
    fmt = lambda d: f"{100 * d['mean']:+6.2f} [{100 * d['lo']:+6.2f}, {100 * d['hi']:+6.2f}] {d['improved']}/{d['n']}"
    print(f"{len(subs)} subjects, {len(runs)} seed(s)")
    conds = [c for c in ("zero", "align", "alignshuf", "lag5", "lag5shuf")  # lag5*: only in runs that have them
             if all(f"{c}_top10_50" in r[s] for r in runs for s in subs)]
    pairs = [(a, b) for a, b in (("align", "zero"), ("alignshuf", "zero"), ("align", "alignshuf"),
                                 ("lag5", "align"), ("lag5", "lag5shuf"), ("lag5", "zero")) if a in conds and b in conds]
    for n in (50, 250):
        v = {c: val(f"{c}_top10_{n}") for c in conds}
        print(f"top-10 @{n}: " + "  ".join(f"{c} {100 * np.mean(list(x.values())):.2f}" for c, x in v.items()))
        for a, b in pairs:
            print(f"  {a} - {b}: {fmt(summarise({s: v[a][s] - v[b][s] for s in subs}))}")


if __name__ == "__main__":
    main(sys.argv[1:])
