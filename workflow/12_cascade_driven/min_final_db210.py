#!/usr/bin/env python3
"""D-B210 (RULES_minimal 10, amends the D-B208 persistent-source rule): the Fortuna stream as one unit. No new
clustering: the FINAL_DB208 labels (min_final.py) on four arms are post-processed.

  python min_final_db210.py [--minimal DIR] [--out DIR]

- Box (written before any D-B210 label was computed): every labelled event (set L) with epicentre within 5.0 km
  (great-circle, R = 6371 km) of 40.59 N, 124.09 W and origin time in [2014-02-01T00:00:00, 2015-02-01T00:00:00) UTC
  is "persistent source" (PS) under rule 1 and rule 2 (label, role, cluster_type), whatever its cluster, type or
  earlier label. tday is (t - 2010-01-01 UTC) / 86400 s as in s1_common.load_events; the bounds are computed the same
  way, and events within 1 s or 10 m of a bound are counted.
- A D-B208 PS event outside the box goes back to its D-B207 label (the *_db207 columns; the D-B208 cluster rule is
  replaced). Every other event keeps its D-B208 label, role, cluster ID and cluster type; clusters cut by the box keep
  their type for the members outside it. cluster_id is never changed.
- Bootstrap unit: the box events of a segment form one unit (unit_id_db210 "PS-unit"); every other labelled event
  keeps its D-B208 unit (its cluster, or itself if single). Same 1,000 draws and seeds as min_final (SEED0[arm] +
  1000 * SEG_ORDER index; rule 2 uses the rule 1 seed). Beside it, for GS only: the box events split by their D-B208
  cluster (box singles as singles).
- GS with the unit (own PS share) and without it (box events removed from L_s; row name GS_noFortuna kept).
- Literal reading printed beside: D-B208 PS events outside the box kept as PS (count per arm, GS shares).
- Shuffled level carried from FINAL_DB208 (= the D-B207 seg_rup shuffles), not rerun.
- Sanity: shares recomputed on the FINAL_DB208 labels unchanged equal FINAL_DB208/final_shares.csv exactly.
- Every row is compared with FINAL_DB208; rows that differ are named.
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
import min_labels as L
import s1_common as C

HERE = Path(__file__).resolve().parent
ARMS = MF.ARMS
PS = MF.PS
BOX_LAT, BOX_LON, BOX_R_KM = 40.59, -124.09, 5.0
BOX_T0, BOX_T1 = pd.Timestamp("2014-02-01", tz="UTC"), pd.Timestamp("2015-02-01", tz="UTC")   # [T0, T1)
PS_UNIT = 10 ** 6                       # bootstrap key of the box unit (non-negative: a cluster-like unit)
COLS = ("label", "label_r2", "role", "role_r2", "cluster_type", "cluster_type_r2")
NUM = None                              # share columns compared with FINAL_DB208 (set in main)


def tday(ts):
    return (ts - C.EPOCH).total_seconds() / 86400.0


def units(g, in_box, split_box=False):
    """Bootstrap keys: D-B208 cluster ids; box events one unit (or, split_box, the box part of each cluster)."""
    cid = MF.cid_int(g)
    if split_box:
        return np.where(in_box & (cid >= 0), PS_UNIT + cid, np.where(in_box, -1, cid))
    return np.where(in_box, PS_UNIT, cid)


def shares(cid, inL, ct1, ct2, seed):
    out = {}
    for rule, ct in ((1, ct1), (2, ct2)):
        out[rule] = dict(**MF.shares5(ct, inL), **MF.boot5(cid, ct, inL, np.random.default_rng(seed)))
    return out


def row_from(base, r, rule, inLv, lab, cidv):
    """A final_shares row: metadata and shuffled level from the FINAL_DB208 row, shares from r."""
    row = {k: base[k] for k in ("arm", "seg", "role", "rule", "Mc_s", "threshold", "shuf_swarm_median",
                                "shuf_swarm_lo", "shuf_swarm_hi")}
    row["n_L"], row["flag_unstable"] = int(inLv.sum()), bool(inLv.sum() < 100)
    for k in ("swarm", "mainshock-aftershock", "background", "multiplet", PS):
        for q in ("", "_lo", "_hi"):
            row[f"{MF.COLNAME[k]}{q}"] = r[rule][f"share_{k}{q}"]
    for k, nm in (("swarm", "n_swarm_clusters"), ("mainshock-aftershock", "n_ma_clusters"),
                  (PS, "n_persistent_clusters")):
        row[nm] = int(pd.Series(cidv[inLv & (lab == k)]).nunique())
    row["n_L_persistent"] = int((inLv & (lab == PS)).sum())
    row["shuffled_level_from"] = "DB207 seg_rup shuffles (20, carried via FINAL_DB208; not relabelled, not rerun)"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minimal", default=str(D6.STUDY / "minimal"))
    ap.add_argument("--out", default=None, help="default: <minimal>/FINAL_DB210")
    a = ap.parse_args()
    w0, c0, root = time.time(), time.process_time(), Path(a.minimal)
    src = root / "FINAL_DB208"
    out = Path(a.out) if a.out else root / "FINAL_DB210"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty; write to a new folder")
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)
    F208 = pd.read_csv(src / "final_shares.csv", float_precision="round_trip")
    num = [c for c in F208.columns if c not in ("arm", "seg", "role", "rule", "shuffled_level_from")]
    ka208 = pd.read_csv(src / "known_answers.csv")
    t0d, t1d = tday(BOX_T0), tday(BOX_T1)
    final, sane, boxsum, outside, lit, alt, kn, edge, leave = [], [], [], [], [], [], [], [], []
    for arm in ARMS:
        e = pd.read_parquet(src / arm / "events_labels.parquet")
        cl = pd.read_csv(src / arm / "clusters.csv")
        Lm = e.set.eq("L").values
        dist = D6.hav(BOX_LON, BOX_LAT, e.lon.values, e.lat.values)
        tt = e.tday.values
        in_box = Lm & (dist <= BOX_R_KM) & (tt >= t0d) & (tt < t1d)
        ps208 = e.persistent_source.values.astype(bool)
        if (ps208 & ~Lm).any():
            raise SystemExit(f"{arm}: a D-B208 persistent-source event outside set L (computation error)")
        edge.append(dict(arm=arm, n_L_within_10m_of_5km=int((Lm & (np.abs(dist - BOX_R_KM) < 0.01)).sum()),
                         n_L_within_1s_of_t0=int((Lm & (np.abs(tt - t0d) < 1 / 86400)).sum()),
                         n_L_within_1s_of_t1=int((Lm & (np.abs(tt - t1d) < 1 / 86400)).sum()),
                         n_history_in_box=int((~Lm & (dist <= BOX_R_KM) & (tt >= t0d) & (tt < t1d)).sum())))
        # sanity: the FINAL_DB208 labels unchanged give final_shares.csv
        for s in F208[F208.arm.eq(arm) & ~F208.seg.eq("GS_noFortuna")].seg.unique():
            g = e[e.seg.eq(s)]
            inL = g.set.eq("L").values
            seed = L.SEED0[arm] + 1000 * C.SEG_ORDER.index(s)
            variants = [(s, inL)]
            if s == "GS":
                variants.append(("GS_noFortuna", inL & ~g.persistent_source.values.astype(bool)))
            for name, inLv in variants:
                r = shares(MF.cid_int(g), inLv, g.cluster_type.values, g.cluster_type_r2.values, seed)
                for rule in (1, 2):
                    base = F208[(F208.arm == arm) & (F208.seg == name) & (F208.rule == rule)].iloc[0]
                    lab = (g.cluster_type if rule == 1 else g.cluster_type_r2).values
                    got = row_from(base, r, rule, inLv, lab, g.cluster_id.values)
                    for k in num:
                        sane.append(dict(arm=arm, seg=name, rule=rule, quantity=k, db208=base[k], recomputed=got[k],
                                         equal=bool(got[k] == base[k])))
        # D-B210 labels
        for c in COLS:
            e[f"{c}_db208"] = e[c]
        e["persistent_source_db208"] = ps208
        leave_m = ps208 & ~in_box
        for c in COLS:
            v = e[c].values.astype(object)
            v = np.where(leave_m, e[f"{c}_db207"].values.astype(object), v)
            v = np.where(in_box, PS, v)
            e[c] = v
        e["in_box_db210"] = in_box
        e["persistent_source"] = in_box
        e["changed_db210"] = np.zeros(len(e), bool)
        for c in COLS:
            e["changed_db210"] |= e[c].fillna("NA").values != e[f"{c}_db208"].fillna("NA").values
        e["unit_id_db210"] = np.where(in_box, "PS-unit", e.cluster_id.astype(object).values)
        if (e.label.eq(PS).values != in_box).any() or (e.cluster_type.eq(PS).values != in_box).any():
            raise SystemExit(f"{arm}: persistent-source labels do not match the box (computation error)")
        # leaving events: what they go back to
        for r_ in e[leave_m].itertuples():
            leave.append(dict(arm=arm, seg=r_.seg, cluster_id=r_.cluster_id, label=r_.label, label_r2=r_.label_r2,
                              dist_km=float(D6.hav(BOX_LON, BOX_LAT, r_.lon, r_.lat)),
                              t_utc=L.utc(np.array([r_.tday]))[0][:19]))
        # box summary per segment
        b = e[in_box]
        for s, gb in b.groupby("seg"):
            d = dict(arm=arm, seg=s, n_box=len(gb), n_was_ps_db208=int(gb.persistent_source_db208.sum()),
                     n_changed=int(gb.changed_db210.sum()))
            for rule, col in ((1, "label_db208"), (2, "label_r2_db208")):
                for k in L.LABELS + [PS]:
                    d[f"from_{MF.COLNAME[k]}_rule{rule}"] = int(gb[col].eq(k).sum())
            d["n_clusters_db208"] = int(gb.cluster_id.dropna().nunique())
            d["n_singles_db208"] = int(gb.cluster_id.isna().sum())
            boxsum.append(d)
        boxsum.append(dict(arm=arm, seg="ALL", n_box=int(in_box.sum()), n_was_ps_db208=int((in_box & ps208).sum()),
                           n_changed=int((in_box & e.changed_db210.values).sum()), n_left_unit=int(leave_m.sum()),
                           n_changed_all=int(e.changed_db210.sum())))
        for r_ in b[~b.seg.eq("GS")].itertuples():
            outside.append(dict(arm=arm, ID=r_.ID, seg=r_.seg, cluster_id=r_.cluster_id, label_db208=r_.label_db208,
                                label_r2_db208=r_.label_r2_db208, M=r_.M, lon=r_.lon, lat=r_.lat,
                                t_utc=L.utc(np.array([r_.tday]))[0][:19]))
        # clusters
        cb = e[Lm].groupby("cluster_id").agg(n_L_in_box_db210=("in_box_db210", "sum"))
        cl = cl.merge(cb, left_on="cluster_id", right_index=True, how="left")
        cl["n_L_in_box_db210"] = cl.n_L_in_box_db210.fillna(0).astype(int)
        cl["type_db208"], cl["type_r2_db208"] = cl["type"], cl["type_r2"]
        cl["persistent_source_db208"] = cl["persistent_source"]
        whole = cl.n_L_in_box_db210.eq(cl.n_L) & cl.n_L.gt(0)
        cut = cl.n_L_in_box_db210.gt(0) & ~whole
        cl["cut_by_box_db210"] = cut
        back = cl.persistent_source_db208 & ~whole            # D-B208 PS clusters not wholly in the box
        cl.loc[back, "type"], cl.loc[back, "type_r2"] = cl.loc[back, "type_db207"], cl.loc[back, "type_r2_db207"]
        cl.loc[whole, ["type", "type_r2"]] = PS
        cl["persistent_source"] = whole
        cl["type_note_db210"] = np.where(whole, "all L members in the box",
                                         np.where(cut, "type of the members outside the box", ""))
        (out / arm).mkdir(exist_ok=True)
        (out / arm).chmod(0o700)
        e.to_parquet(out / arm / "events_labels.parquet", index=False)
        cl.to_csv(out / arm / "clusters.csv", index=False)
        # shares, D-B210 and the literal reading
        lit_e = e.copy()
        for c in COLS:
            lit_e[c] = np.where(leave_m, PS, lit_e[c].values.astype(object))
        lit_unit = in_box | leave_m
        for s in F208[F208.arm.eq(arm) & ~F208.seg.eq("GS_noFortuna")].seg.unique():
            m = e.seg.eq(s).values
            g = e[m]
            inL, ib = g.set.eq("L").values, in_box[m]
            seed = L.SEED0[arm] + 1000 * C.SEG_ORDER.index(s)
            cid = units(g, ib)
            variants = [(s, inL)]
            if s == "GS":
                variants.append(("GS_noFortuna", inL & ~ib))
            for name, inLv in variants:
                r = shares(cid, inLv, g.cluster_type.values, g.cluster_type_r2.values, seed)
                for rule in (1, 2):
                    base = F208[(F208.arm == arm) & (F208.seg == name) & (F208.rule == rule)].iloc[0]
                    lab = (g.cluster_type if rule == 1 else g.cluster_type_r2).values
                    row = row_from(base, r, rule, inLv, lab, g.unit_id_db210.values)
                    row["n_box"] = int((inLv & ib).sum())
                    diff = [k for k in num if not (row[k] == base[k] or (pd.isna(row[k]) and pd.isna(base[k])))]
                    row["differs_from_db208"] = bool(diff)
                    row["db208_columns_differing"] = ";".join(diff)
                    final.append(row)
            if s == "GS":
                # side: box split by D-B208 cluster
                r = shares(units(g, ib, split_box=True), inL, g.cluster_type.values, g.cluster_type_r2.values, seed)
                # literal reading
                gl = lit_e[m]
                lu = lit_unit[m]
                rl = shares(np.where(lu, PS_UNIT, MF.cid_int(gl)), inL, gl.cluster_type.values,
                            gl.cluster_type_r2.values, seed)
                rln = shares(np.where(lu, PS_UNIT, MF.cid_int(gl)), inL & ~lu, gl.cluster_type.values,
                             gl.cluster_type_r2.values, seed)
                for rule in (1, 2):
                    alt.append(dict(arm=arm, seg=s, rule=rule, unit="box split by D-B208 cluster",
                                    **{f"{MF.COLNAME[k]}{q}": r[rule][f"share_{k}{q}"]
                                       for k in ("swarm", PS) for q in ("", "_lo", "_hi")}))
                    lit.append(dict(arm=arm, rule=rule, n_db208_ps_outside_box=int(leave_m.sum()),
                                    n_L_persistent=int((inL & lu).sum()), n_L=int(inL.sum()),
                                    n_L_noUnit=int((inL & ~lu).sum()),
                                    **{f"{MF.COLNAME[k]}{q}": rl[rule][f"share_{k}{q}"]
                                       for k in ("swarm", "mainshock-aftershock", PS) for q in ("", "_lo", "_hi")},
                                    **{f"noUnit_{MF.COLNAME[k]}{q}": rln[rule][f"share_{k}{q}"]
                                       for k in ("swarm", "mainshock-aftershock") for q in ("", "_lo", "_hi")}))
        # known answers re-read on the new labels
        k8 = ka208[ka208.arm.eq(arm)].iloc[0].to_dict()
        axd = e[e.seg.eq("AX") & e.set.eq("L") & (D6.day(e.tday.values) == "2015-04-24")]
        g_id = cl[cl.cluster_id.eq(k8["gorda_cluster"])].iloc[0] if (cl.cluster_id == k8["gorda_cluster"]).any() else None
        gm = e[e.cluster_id.eq(k8["gorda_cluster"])]
        ems = gm.loc[gm.M.idxmax()]
        zone = e[e.set.eq("L") & (e.tday > ems.tday) & (e.tday <= ems.tday + 30.0)
                 & (D6.hav(ems.lon, ems.lat, e.lon.values, e.lat.values) <= 50.0)]
        k8.update(axial_db210_swarm_rule1=int(axd.label.eq("swarm").sum()),
                  axial_db210_swarm_rule2=int(axd.label_r2.eq("swarm").sum()),
                  axial_db210_n_in_box=int(axd.in_box_db210.sum()),
                  gorda_db210_type_rule1=g_id["type"] if g_id is not None else None,
                  gorda_db210_type_rule2=g_id["type_r2"] if g_id is not None else None,
                  gorda_db210_zone_n=len(zone), gorda_db210_zone_in_ms=int(zone.cluster_id.eq(k8["gorda_cluster"]).sum()),
                  n_box_in_gorda_zone=int(zone.in_box_db210.sum()),
                  kuna_note="carried from FINAL_DB208 (BL; no box event at BL)" if not e[in_box].seg.eq("BL").any()
                  else "box events at BL: re-read needed")
        kn.append(k8)
    Fn = pd.DataFrame(final)
    Fn.to_csv(out / "final_shares.csv", index=False)
    SN = pd.DataFrame(sane)
    SN.to_csv(out / "sanity_check.csv", index=False)
    B = pd.DataFrame(boxsum)
    B.to_csv(out / "box_events_summary.csv", index=False)
    pd.DataFrame(outside, columns=["arm", "ID", "seg", "cluster_id", "label_db208", "label_r2_db208", "M", "lon", "lat",
                                   "t_utc"]).to_csv(out / "box_events_outside_GS.csv", index=False)
    pd.DataFrame(leave).to_csv(out / "left_unit_db208_ps_outside_box.csv", index=False)
    pd.DataFrame(lit).to_csv(out / "literal_reading_GS.csv", index=False)
    pd.DataFrame(alt).to_csv(out / "gs_unit_split_bootstrap.csv", index=False)
    pd.DataFrame(kn).to_csv(out / "known_answers.csv", index=False)
    pd.DataFrame(edge).to_csv(out / "box_edge_counts.csv", index=False)
    # readable table
    lines = ["# Final swarm-share table (D-B210): seg_rup, both typing rules, Fortuna stream as one unit", "",
             "Shares in % of L_s; [2.5, 97.5] % of 1,000 cluster-bootstrap draws (box events one unit per segment); "
             "sh = median [2.5, 97.5 %] of 20 time shuffles carried from the D-B207 seg_rup run (not relabelled, not "
             "rerun); PS = persistent source (the D-B210 box); (u) = n_L < 100; * = row differs from FINAL_DB208. "
             "GS_noFortuna: GS with the box events removed from L_s (shuffled level of GS). Primary arm first: "
             "v4B_v4BM = v4B places + McBrearty M.", ""]

    def iv(r, k):
        return f"{100 * r[k]:.1f} [{100 * r[k + '_lo']:.1f}, {100 * r[k + '_hi']:.1f}]"
    for arm in ARMS:
        for rule in (1, 2):
            lines += [f"## {arm}, rule {rule}", "",
                      "| seg | n_L | swarm | sh | MA | background | multiplet | PS |", "|---|---|---|---|---|---|---|---|"]
            for s in MF.SEGS:
                h = Fn[(Fn.arm == arm) & (Fn.seg == s) & (Fn.rule == rule)]
                if h.empty:
                    continue
                r = h.iloc[0]
                lines.append(f"| {s}{' *' if r.differs_from_db208 else ''} | {r.n_L}{' (u)' if r.flag_unstable else ''} | "
                             f"{iv(r, 'swarm')} | "
                             f"{100 * r.shuf_swarm_median:.1f} [{100 * r.shuf_swarm_lo:.1f}, {100 * r.shuf_swarm_hi:.1f}] | "
                             f"{iv(r, 'mainshock-aftershock')} | {iv(r, 'background')} | {iv(r, 'multiplet')} | "
                             f"{iv(r, 'persistent-source')} |")
            lines.append("")
    (out / "final_table.md").write_text("\n".join(lines) + "\n")
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", Path(__file__).name,
                                 "min_final.py"], capture_output=True, text=True).stdout.strip())
    meta = dict(code_commit=sha, script_dirty=dirty, script_md5=C.md5(__file__), min_final_md5=C.md5(HERE / "min_final.py"),
                rules_md5=C.md5(HERE / "RULES_minimal.md"),
                inputs={arm: {f: C.md5(src / arm / f) for f in ("events_labels.parquet", "clusters.csv")} for arm in ARMS},
                final_shares_db208_md5=C.md5(src / "final_shares.csv"),
                box=dict(lat=BOX_LAT, lon=BOX_LON, radius_km=BOX_R_KM, R_earth_km=D6.R_EARTH,
                         t0_utc=str(BOX_T0), t1_utc_exclusive=str(BOX_T1), tday0=t0d, tday1_exclusive=t1d,
                         set="L", bootstrap_unit="box events of a segment = one unit"),
                sanity_all_equal=bool(SN.equal.all()), n_sanity=len(SN),
                rows_differing=Fn[Fn.differs_from_db208][["arm", "seg", "rule"]].astype(str).agg(" ".join, axis=1).tolist(),
                box_n=B[B.seg.eq("ALL")].set_index("arm").n_box.astype(int).to_dict(),
                wall_s=time.time() - w0, cpu_s=time.process_time() - c0, written=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    (out / "final_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    for p in out.rglob("*"):
        p.chmod(0o700 if p.is_dir() else 0o600)
    print(json.dumps(dict(sanity_all_equal=meta["sanity_all_equal"], n_sanity=len(SN), box_n=meta["box_n"],
                          rows_differing=meta["rows_differing"], wall_s=round(meta["wall_s"], 1))))


if __name__ == "__main__":
    main()
