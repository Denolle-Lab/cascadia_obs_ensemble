"""P1 (track P): are the late picks a constant under the station or do they grow with distance (EXP-078 rule)?
PRIVATE run folder only.

Reads <out>/late_s/residuals_<STA>.csv (p05_late_s.py: pick minus v0.5.2 time at the v6.3 hypocentre, no term)
and writes <out>/late_s/residual_by_distance.csv: median residual and count per distance bin and phase, and the
Spearman correlation of residual with epicentral distance.

Usage: python p10_resid_distance.py --out <dir>
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BINS = [0, 50, 100, 150, 250, 1000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.out, "late_s", "residuals_*.csv"))):
        sta = os.path.basename(f)[10:-4]
        e = pd.read_csv(f)
        for ph in ("P", "S"):
            d = e[e[f"res_{ph}"].notna()]
            r = dict(sta=sta, phase=ph, n=len(d))
            if len(d) >= 5:
                rho = spearmanr(d.dist_km, d[f"res_{ph}"])
                r.update(rho_dist=rho.correlation, p_dist=rho.pvalue)
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                x = d[(d.dist_km > lo) & (d.dist_km <= hi)][f"res_{ph}"]
                r[f"med_{lo}_{hi}km"] = x.median() if len(x) else np.nan
                r[f"n_{lo}_{hi}km"] = len(x)
            rows.append(r)
    O = pd.DataFrame(rows)
    O.to_csv(os.path.join(a.out, "late_s", "residual_by_distance.csv"), index=False, float_format="%.3f")
    print(O.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
