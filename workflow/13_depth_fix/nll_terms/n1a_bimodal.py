"""N1a: two-mode depth PDFs at Nootka per arm, from the NLLoc scatter samples (PRIVATE; table to TAB, per-event to SCR).

  python n1a_bimodal.py

Main-session finding (depth_support_1208/nootka_full, shelf_regions): the Nootka misfit has minima near the seafloor
and below 15 km bsf with a barrier across 4.5-12.5 km bsf. For every arm whose per-event scatter files exist, each
LOCATED Nootka event's 2,000 oct-tree scatter samples (LOCSEARCH OCT ... 2000, NLLoc .scat: x, y, z' flattened, pdf) are
converted to true depth (Earth-flattening undone) and to km below the solid surface at the event's epicentre
(b4_catalog.surface_km, the same surface as the scoring), and split into shallow (bsf <= 4.5 km), middle and deep
(bsf >= 12.5 km). Two modes = both the shallow and the deep sample shares >= a threshold (0.05, 0.10, 0.20 reported).
Arms with scatter: production it0 (= N1a arm 0, reproduced exactly), production SSST it1 and it2, N1a SSST passes,
the widened-cap SSST arm, and any n1a run folder that kept its .scat (static final rerun with scatter, if present).
The n1a static, decomposition and jackknife runs deleted their .scat files after parsing (n1a_run.nll_run
prune_scat=True): those arms are listed as 'no scatter kept'.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from n1a_common import PROD_ROOT, SCR, TAB, log, surface_km, unflatten

SHALLOW, DEEP = 4.5, 12.5
THR = (0.05, 0.10, 0.20)


def read_scat(path):
    b = Path(path).read_bytes()
    n = int(np.frombuffer(b[:4], "<i4")[0])
    return np.frombuffer(b[16:16 + 16 * n], "<f4").reshape(-1, 4)


def arm_folders(sname):
    out = [("it0 (production it0 = arm 0)", PROD_ROOT / "it0", True),
           ("prod_ssst it1", PROD_ROOT / "it1", True), ("prod_ssst it2", PROD_ROOT / "it2", True)]
    for sd in sorted((SCR / "ssst").glob(f"{sname}*")):
        tag = sd.name.replace(sname, "ssst")
        for rd in sorted(sd.glob("it*"), key=lambda p: int(p.name[2:])):
            if int(rd.name[2:]) > 0 and (rd / "run.json").exists():
                out.append((f"{tag} it{rd.name[2:]}", rd, False))
    for rd in sorted((SCR / "runs").glob(f"*{sname}*")):
        if (rd / "run.json").exists() and not rd.name.startswith("prod_"):
            out.append((rd.name, rd, False))
    return out


def main():
    sname = "nootka"
    sets = pd.read_csv(SCR / "event_sets.csv")
    g = sets[sets.set == sname]
    jobs = g.set_index("ID").job
    P = pd.read_csv(SCR / "ref_pairs.csv")
    hutch = set(P.ID[(P.src == "Hutchinson") & P.seaward_hutch])
    rows, per = [], []
    for lab, rd, prod in arm_folders(sname):
        evf = rd / "events.parquet"
        if prod:
            k = rd.name
            evf = SCR / "runs" / (f"it0_{sname}" if k == "it0" else f"prod_ssst_{sname}_{k}") / "events.parquet"
        ev = pd.read_parquet(evf)
        ev = ev[ev.ID.isin(g.ID) & (ev.status == "LOCATED")].set_index("ID")
        recs = []
        srf_all = pd.Series(np.asarray(surface_km(ev.lat.values, ev.lon.values), float), index=ev.index)
        for i, e in ev.iterrows():
            d = rd / jobs[i] if prod else None
            fs = list(d.glob(f"loc.*_v4_{i}.grid0.loc.scat")) if prod else list(rd.glob(f"*/loc.*_v4_{i}.grid0.loc.scat"))
            if len(fs) != 1:
                continue
            a = read_scat(fs[0])
            if len(a) == 0:
                continue
            srf = float(srf_all[i])
            bsf = unflatten(a[:, 2].astype(float)) + srf
            ml_bsf = float(e.depth + srf)
            recs.append(dict(arm=lab, ID=i, n_samples=len(a), p_shallow=float(np.mean(bsf <= SHALLOW)),
                             p_deep=float(np.mean(bsf >= DEEP)), ml_bsf=ml_bsf, hutch_pair=i in hutch))
        if not recs:
            rows.append(dict(set=sname, arm=lab, located=len(ev), with_scatter=0, note="no scatter kept"))
            log(f"{lab}: no scatter")
            continue
        r = pd.DataFrame(recs)
        per.append(r)
        for grp, m in (("all located", np.ones(len(r), bool)), ("Hutchinson seaward pairs", r.hutch_pair.values)):
            x = r[m]
            if len(x) == 0:
                continue
            row = dict(set=sname, arm=lab, group=grp, located=len(ev) if grp == "all located" else np.nan,
                       with_scatter=len(x), median_p_shallow=float(x.p_shallow.median()),
                       median_p_deep=float(x.p_deep.median()), ml_deep_share=float((x.ml_bsf >= DEEP).mean()),
                       ml_shallow_share=float((x.ml_bsf <= SHALLOW).mean()))
            for t in THR:
                two = (x.p_shallow >= t) & (x.p_deep >= t)
                row[f"two_mode_share_t{t:.2f}"] = float(two.mean())
                row[f"two_mode_n_t{t:.2f}"] = int(two.sum())
            row["ml_deep_but_shallow_mass_ge_0.10"] = int(((x.ml_bsf >= DEEP) & (x.p_shallow >= 0.10)).sum())
            row["ml_shallow_but_deep_mass_ge_0.10"] = int(((x.ml_bsf <= SHALLOW) & (x.p_deep >= 0.10)).sum())
            rows.append(row)
        log(f"{lab}: {len(r)} events with scatter")
    pd.DataFrame(rows).to_csv(TAB / "n1a_nootka_bimodality.csv", index=False, float_format="%.3f")
    if per:
        pd.concat(per).to_parquet(SCR / "nootka_bimodality_per_event.parquet", index=False)
    log(f"table {TAB / 'n1a_nootka_bimodality.csv'}")


if __name__ == "__main__":
    main()
