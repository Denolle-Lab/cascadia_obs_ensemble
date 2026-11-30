#!/usr/bin/env python3
"""Gate test "Gorda depths": known-answer checks, RULES 13.1 (first stage of the driver; stops on failure).

(h)   code hashes, PB_AXES, segment-table md5
(i)   Q2 configuration `lange` through the (b) code path ("ngeo_ref"), Q2's seed 20261140 -> groups_lange.csv
(ii)  (a) transform: Q2 main at lit_med's seed 20261137 minus Q2's lit_med offsets -> groups_lit_med.csv seg:GP/MFZ
(iii) Q2 main at Q2's seed with the extended ISO keys -> draws_main.npz; gate b draws -> groups_main.csv bias_lo95/hi95
Also saves the Q2-main rerun (U, D, preds) used by (a): <BIG>/q2main_ext_K1000.{parquet,npz}.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import ngeo_gorda_common as C
import ngeo_gorda_iso as I

Q = C.Q
q2a = I.q2a
COLS = ["n_units", "n_units_all", "n_events", "bias", "rms", "bias_lo95", "bias_hi95", "P_sit", "P_far"]


def same(a, b):
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    a, b = float(a), float(b)
    return float(f"{a:.4g}") == b or np.isclose(a, b, rtol=5.1e-4, atol=1e-9)


def compare(G, ref_csv, groups=None):
    ref = pd.read_csv(Q.OUT / ref_csv)
    if groups is not None:
        ref = ref[ref.group.isin(groups)]
    mine = G.set_index(["group", "level"])
    bad, n = [], 0
    for _, r in ref.iterrows():
        k = (r.group, r.level)
        if k not in mine.index:
            bad.append(f"{k} missing")
            continue
        for col in COLS:
            if col in ref.columns:
                n += 1
                if not same(mine.loc[k, col], r[col]):
                    bad.append(f"{k} {col}: {mine.loc[k, col]!r} vs {r[col]!r}")
    return n, bad


def save_run(R, tag):
    R["U"].to_parquet(C.BIG / f"{tag}_U.parquet")
    np.savez_compressed(C.BIG / f"{tag}.npz", D=R["D"], **{f"p_{k}": v for k, v in R["preds"].items()})


def load_run(tag):
    U = pd.read_parquet(C.BIG / f"{tag}_U.parquet")
    z = np.load(C.BIG / f"{tag}.npz")
    return dict(U=U, D=z["D"], preds={k[2:]: z[k] for k in z.files if k.startswith("p_")}, E=None)


def main():
    C.BIG.mkdir(parents=True, exist_ok=True)
    rows = []
    meta = C.assert_inputs()
    rows.append(dict(check="h", item="hashes, PB_AXES, segments md5", n_compared=5, n_bad=0, passed=True,
                     detail=json.dumps(meta)))
    I.setup()
    I.set_ndraw(1000)
    c, E_all = I.main_events()

    # (iii) Q2 main at Q2's seed with the extended keys
    R = I.run("main", E_all, C.SEED["q2_main"])
    z = np.load(Q.BIG / "draws_main.npz")
    diffs = {k: float(np.nanmax(np.abs(np.nan_to_num(R["preds"][k] if k in R["preds"] else
                                                       (R["D"] if k == "D" else R["Dsf"]), nan=-999.0)
                                         - np.nan_to_num(z[k], nan=-999.0)))) for k in z.files}
    bad3 = [f"{k} max|diff| {v}" for k, v in diffs.items() if not v <= 1e-9]
    G = I.groups_rows(R)
    n3, bad3b = compare(G, "groups_main.csv", ["seg:GP", "seg:MFZ"])
    # gate b draws: linear 2.5/97.5 percentiles vs bias_lo95/hi95
    ref = pd.read_csv(Q.OUT / "groups_main.csv")
    ref = ref[ref.group.isin(["seg:GP", "seg:MFZ"])]
    nb = 0
    for _, r in ref.iterrows():
        if r.level not in R["preds"] or pd.isna(r.bias_lo95):
            continue
        b = I.bdraws(R, r.group.split(":")[1], r.level)
        b = b[np.isfinite(b)]
        lo, hi = np.percentile(b, [2.5, 97.5])
        nb += 2
        if not (same(lo, r.bias_lo95) and same(hi, r.bias_hi95)):
            bad3b.append(f"gate b {r.group} {r.level}: {lo:.4g}/{hi:.4g} vs {r.bias_lo95}/{r.bias_hi95}")
        if I.gate(R, r.group.split(":")[1], r.level)["P_far_plus"] > r.P_far + 1e-12:
            bad3b.append(f"P_far+ > P_far {r.group} {r.level}")
    rows.append(dict(check="iii", item="Q2 main rerun (seed 20261127, extended ISO keys) vs draws_main.npz, "
                     "groups_main.csv seg:GP/MFZ, gate b percentiles", n_compared=len(diffs) + n3 + nb,
                     n_bad=len(bad3) + len(bad3b), passed=not (bad3 or bad3b), detail="; ".join((bad3 + bad3b)[:20])))
    save_run(R, "q2main_ext_K1000")

    # (ii) (a) transform at lit_med's seed
    R2 = I.run("main", E_all, C.SEED["q2_lit_med"])
    Ev = R2["E"]
    off = q2a.lit_offsets(Ev, "med")
    op = {}
    for s in C.SEGS:
        v = np.unique(off[Ev.seg.eq(s).values])
        assert len(v) == 1, (s, v)
        op[s] = float(v[0])
    Ra = I.transform_a(R2, op, {s: np.full(R2["D"].shape[1], op[s]) for s in C.SEGS})
    n2, bad2 = compare(I.groups_rows(Ra), "groups_lit_med.csv", ["seg:GP", "seg:MFZ"])
    rows.append(dict(check="ii", item=f"(a) transform: Q2 main at seed 20261137 minus lit_med offsets {op} vs "
                     "groups_lit_med.csv seg:GP/MFZ", n_compared=n2, n_bad=len(bad2), passed=not bad2,
                     detail="; ".join(bad2[:20])))

    # (i) Q2 lange through the (b) path
    lp = pd.read_csv(q2a.LANGE_PAIRS, usecols=["ID", "ref_depth", "ref_ez"])
    Eb = E_all[E_all.seg.eq("BL")].merge(lp, on="ID", how="inner")
    R1 = I.run("ngeo_ref", Eb, C.SEED["q2_lange"])
    G1, _ = q2a.evaluate(R1["U"], R1["D"], R1["preds"])
    n1, bad1 = compare(G1, "groups_lange.csv")
    rows.append(dict(check="i", item="Q2 config lange via the (b) path (ngeo_ref, seed 20261140) vs groups_lange.csv",
                     n_compared=n1, n_bad=len(bad1), passed=not bad1, detail="; ".join(bad1[:20])))

    T = pd.DataFrame(rows)
    T["time"] = pd.Timestamp.now(tz="US/Pacific").strftime("%Y-%m-%d %H:%M:%S %Z")
    T.to_csv(C.OUT / "checks.csv", index=False)
    print(T.to_string())
    if not T.passed.all():
        print("KNOWN-ANSWER CHECK FAILED: stop; fix the code, log it in RULES section 14; read no gate number.")
        sys.exit(1)


if __name__ == "__main__":
    main()
