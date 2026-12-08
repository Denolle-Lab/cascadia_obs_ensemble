"""Interpretation stage, post hoc additions to e1_lit_checks.py (written after its first run; labelled post hoc).

Study 20261207-v4b-downstream, plan EL-036. Label: exploratory (v4B), not gated. PRIVATE outputs (interpret/ on /wd1).
No v4B-derived number in this file.

1. Axial counts: the magnitude threshold at which each catalog's count equals the published count (Wilcock et al.
   2016: 31 events above Mw 2.5 on 2015-04-24; 35 at or above Mw 2 from about 2015-01-24 to 2015-04-23). The
   difference between that threshold and the published Mw is the catalog's apparent Axial level against the
   cabled-array Mw (at the count's own b; no offset is applied to the catalog).
2. Nootka 2014: aftershocks of the 2014-04-24 family at or above M 4.0 on each catalog's own scale (the reading where
   the published Antelope ML is taken as close to the catalog's scale).
Writes interpret/tables/lit_checks_posthoc.csv.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_characterize as C2  # noqa: E402

OUT = C2.STUDY / "interpret"
RUNS = ["v61", "main", "ctl_noimp", "ctl_nonew"]


def t(s):
    return pd.Timestamp(s, tz="UTC")


def thr_for_count(m, n_target):
    """Smallest threshold (0.01 grid) at which the count of m >= threshold is <= n_target."""
    m = np.sort(m[np.isfinite(m)])[::-1]
    if len(m) <= n_target:
        return np.nan
    return float(m[n_target])  # the (n_target+1)-th largest: thresholds just above it keep n_target events


def main():
    rows = []
    for run in RUNS:
        e, f = C2.load_run(run)
        E = e[e.is_eq & e.M.notna()]
        for cid, d0, d1, mw, npub in (("CK-SEQ-AX-n25", "2015-04-24", "2015-04-25", 2.5, 31),
                                      ("CK-SEQ-AX-n2pre", "2015-01-24", "2015-04-24", 2.0, 35)):
            g = E[(E.seg == "AX") & (E.t >= t(d0)) & (E.t < t(d1))]
            th = thr_for_count(g.M.values, npub)
            rows.append(dict(label=C2.LABEL, check_id=cid, run=run,
                             reading=f"post hoc: catalog threshold that gives the published count {npub}",
                             value=round(th, 2), n=len(g),
                             detail=f"apparent level against Wilcock Mw: {th - mw:+.2f} (catalog scale minus Mw)"))
        t0 = t("2014-04-24 03:10:11")
        near = e[(e.t - t0).abs() < pd.Timedelta(seconds=60)]
        ev = near.sort_values("M", ascending=False).iloc[0]
        fam = e[e.family_id.eq(ev.family_id)]
        mem = fam[(fam.t > ev.t) & (fam.t <= t("2014-05-30 23:59:59")) & fam.M.notna()]
        for th in (4.0, 4.3):
            rows.append(dict(label=C2.LABEL, check_id="CK-SEQ-EXP-n4", run=run,
                             reading=f"post hoc: aftershocks at or above M {th} on the catalog's own scale",
                             value=int((mem.M >= th - 1e-9).sum()), n=len(mem),
                             detail=f"family {ev.family_id}; published 14 at Antelope ML >= 4 (Hutchinson 2020)"))
    pd.DataFrame(rows).to_csv(OUT / "tables/lit_checks_posthoc.csv", index=False)
    print(pd.DataFrame(rows)[["check_id", "run", "reading", "value", "n", "detail"]].to_string(index=False))


if __name__ == "__main__":
    main()
