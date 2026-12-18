#!/usr/bin/env python3
"""D-B223 (RULES_minimal 10): final swarm shares after the Mendocino segment rule was corrected (MFZ = the Mendocino
transform's own trace). Reads the seg_rup labels of min_labels.py per arm, applies the D-B210 persistent-source box and
its bootstrap unit, and writes labels, clusters, shares and a comparison with FINAL_DB210.

  python min_final_db223.py --labels DIR(with <arm>/events_labels.parquet, clusters.csv, shares.csv) --out DIR
  check: the same function on the D-B207 seg_rup labels must give FINAL_DB210/final_shares.csv (written to check.csv).

Descriptive (D-B187): intervals and counts. Outputs private (v4B is McBrearty's, v6.3 unpublished): never into git.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

import min_db206 as D6
import min_final as MF
import min_final_db210 as F2
import min_labels as L
import s1_common as C

HERE = Path(__file__).resolve().parent
PS = MF.PS
CT = ("cluster_type", "cluster_type_r2")


def position_table(arm):
    c = C.load_events(D6.ARMS[arm][0])
    return c[["ID", "lon", "lat"]]


def final(arm, e, sh, pos):
    """Labels with the box applied, and the share rows (both rules) of every segment in sh."""
    e = e.merge(pos, on="ID", how="left", validate="one_to_one")
    if e.lon.isna().any():
        raise SystemExit(f"{arm}: labelled events without a position (join error)")
    inL_all = e.set.eq("L").values
    box = (inL_all & (D6.hav(F2.BOX_LON, F2.BOX_LAT, e.lon.values, e.lat.values) <= F2.BOX_R_KM)
           & (e.tday.values >= F2.tday(F2.BOX_T0)) & (e.tday.values < F2.tday(F2.BOX_T1)))
    for c in ("label", "label_r2", "role", "role_r2") + CT:
        e[f"{c}_before_box"] = e[c]
        e[c] = np.where(box, PS, e[c].values.astype(object))
    e["persistent_source"] = box
    e["unit_id"] = np.where(box, "PS-unit", e.cluster_id.astype(object).values)
    rows = []
    for s in sh.index:
        m = e.seg.eq(s).values
        g, ib = e[m], box[m]
        inL, cid = g.set.eq("L").values, F2.units(e[m], box[m])
        seed = L.SEED0[arm] + 1000 * C.SEG_ORDER.index(s)
        for name, use in [(s, inL)] + ([("GS_noFortuna", inL & ~ib)] if s == "GS" else []):
            r = F2.shares(cid, use, g.cluster_type.values, g.cluster_type_r2.values, seed)
            for rule in (1, 2):
                sfx = "" if rule == 1 else "_r2"
                lab = g[CT[rule - 1]].values
                d = dict(arm=arm, seg=name, role=sh.loc[s, "role"], rule=rule, n_L=int(use.sum()),
                         Mc_s=float(sh.loc[s, "Mc_s"]), threshold=float(sh.loc[s, "threshold_used"]),
                         flag_unstable=bool(use.sum() < 100))
                for k in ("swarm", "mainshock-aftershock", "background", "multiplet", PS):
                    for q in ("", "_lo", "_hi"):
                        d[f"{MF.COLNAME[k]}{q}"] = r[rule][f"share_{k}{q}"]
                for q in ("median", "lo", "hi"):
                    d[f"shuf_swarm_{q}"] = float(sh.loc[s, f"shuf_swarm{sfx}_{q}"])
                d["n_swarm_clusters"] = int(pd.Series(g.unit_id.values[use & (lab == "swarm")]).nunique())
                rows.append(d)
    return e, rows


def read(d):
    return (pd.read_parquet(d / "events_labels.parquet"), pd.read_csv(d / "clusters.csv"),
            pd.read_csv(d / "shares.csv", float_precision="round_trip").set_index("seg"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minimal", default=str(D6.STUDY / "minimal"))
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, lab, out = Path(a.minimal), Path(a.labels), Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; write to a new folder")
    out.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(root / "FINAL_DB210/final_shares.csv", float_precision="round_trip")
    key = ["arm", "seg", "rule"]
    rows, chk, moves = [], [], []
    for arm in MF.ARMS:
        pos = position_table(arm)
        e0, _, sh0 = read(root / "DB207" / arm / "seg_rup")
        _, r0 = final(arm, e0, sh0, pos)
        chk += r0
        e, cl, sh = read(lab / arm)
        e, r = final(arm, e, sh, pos)
        rows += r
        (out / arm).mkdir()
        e.to_parquet(out / arm / "events_labels.parquet", index=False)
        cl.to_csv(out / arm / "clusters.csv", index=False)
        q = e0[["ID", "seg", "set", "label", "label_r2"]].merge(e[["ID", "seg", "set", "label", "label_r2"]], on="ID",
                                                                how="outer", suffixes=("_old", "_new"))
        q = q[q.seg_old.astype(str).ne(q.seg_new.astype(str)) | q.set_old.astype(str).ne(q.set_new.astype(str))]
        for k, g in q.fillna("none").groupby(["seg_old", "set_old", "seg_new", "set_new"]):
            moves.append(dict(arm=arm, seg_old=k[0], set_old=k[1], seg_new=k[2], set_new=k[3], n=len(g),
                              swarm_old=int(g.label_old.eq("swarm").sum()), swarm_new=int(g.label_new.eq("swarm").sum())))
    num = [c for c in rows[0] if c not in key + ["role", "flag_unstable"]]
    o = old.set_index(key)
    K = pd.DataFrame(chk).set_index(key)
    F = pd.DataFrame(rows)
    f = F.set_index(key)
    chk_max = float(np.nanmax(np.abs(K[num].astype(float).values - o.loc[K.index, num].astype(float).values)))
    common = f.index.intersection(o.index)
    same = (f.loc[common, num].astype(float) - o.loc[common, num].astype(float)).abs().max(axis=1) < 1e-12
    diff = sorted({k[1] for k in common[~same.values]})
    F.to_csv(out / "final_shares.csv", index=False)
    pd.DataFrame(moves).to_csv(out / "moved_events.csv", index=False)
    t = f[["n_L", "swarm", "swarm_lo", "swarm_hi", "shuf_swarm_median", "n_swarm_clusters"]].join(
        o[["n_L", "swarm", "swarm_lo", "swarm_hi"]], rsuffix="_DB210")
    t.to_csv(out / "compare_DB210.csv")
    # the order of hot boundaries (GR, BL) over cold ones (GP, MFZ, MTJ) in every arm, rule and shared draw set
    order = [(arm, rule, h, c, float(f.loc[(arm, h, rule), "swarm"]) > float(f.loc[(arm, c, rule), "swarm"]))
             for arm in MF.ARMS for rule in (1, 2) for h in ("GR", "BL") for c in ("GP", "MFZ", "MTJ")]
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = dict(code_commit=sha, mfz_rule=C.PB.MFZ_RULE, check_vs_FINAL_DB210_max_abs_diff=chk_max,
                segments_that_differ=diff, order_true=sum(x[-1] for x in order), order_n=len(order),
                order_false=[x[:4] for x in order if not x[-1]], written=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    (out / "final_meta.json").write_text(json.dumps(meta, indent=1))
    for p in [out, *out.rglob("*")]:
        p.chmod(0o700 if p.is_dir() else 0o600)
    pd.set_option("display.width", 220)
    print(json.dumps(meta, indent=1))
    print((t * [1, 100, 100, 100, 100, 1, 1, 100, 100, 100]).round(1).to_string())
    print(pd.DataFrame(moves).to_string())


if __name__ == "__main__":
    main()
