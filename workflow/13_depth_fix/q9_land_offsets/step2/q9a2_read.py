"""Q9A step 2 stage a (DRAFT/TEST RUN, region config not signed off): read V1-V4, the station rows and profiles, and
write the summaries, verdicts, flatness, 3-D bounds, cost and projection, and the prediction score
(RULES_q9a2.md sections 5-12). Per-event rows (PRIVATE) are written only under the config's scr.
Usage: python q9a2_read.py --config CONFIG [--stage pc|v3|all]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q9a2_common as C  # noqa: E402

RUN = "DRAFT/TEST RUN, region config not signed off"


def st(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return dict(n=0, median=np.nan, p95abs=np.nan, min=np.nan, max=np.nan)
    return dict(n=int(x.size), median=round(float(np.median(x)), 4),
                p95abs=round(float(np.percentile(np.abs(x), 95)), 4), min=round(float(x.min()), 4),
                max=round(float(x.max()), 4))


def g6_word(med, n, tol, nmin=5):
    if n < nmin or not np.isfinite(med):
        return "NOT MEASURED"
    if abs(med) <= tol:
        return "PASS"
    return "FAIL-late" if med > 0 else "FAIL-early"


def time_file(p):
    """/usr/bin/time -f '%U %S %e %M' line -> cpu s, wall s, maxrss GiB."""
    try:
        u, s, e, m = open(p).read().split()[-4:]
        return float(u) + float(s), float(e), float(m) / 1048576.0
    except Exception:
        return np.nan, np.nan, np.nan


def read_pc(cfg, out, scr):
    parts = sorted((scr / "work" / "pc").glob("part*/real_OZB.CN_dx0.5_PRIVATE.csv"))
    mine = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True)
    ref = pd.read_csv(Path(cfg["vfc_tables"]) / "real_OZB.CN_dx0.5_PRIVATE.csv")
    m = mine.merge(ref, on=["pid", "phase"], suffixes=("", "_vfc"), how="outer", indicator=True)
    rows = []
    R = cfg["vfc_reference_medians_s"]["OZB.CN"]
    ok = True
    for ph in "PS":
        g = mine[mine.phase == ph]
        for pos, col in (("sensor", "T_sensor"), ("equal", "T_prod")):
            s = st(g.wide - g[col])
            want = R[f"{ph}_{pos}"]
            d = s["median"] - want
            p = abs(d) <= cfg["pc_tol_s"]
            ok &= bool(p)
            gm = m[(m.phase == ph) & (m._merge == "both")]
            rowdiff = (gm[col] - gm[f"{col}_vfc"]).abs()
            rows.append(dict(check="V2 positive control OZB.CN", phase=ph, position=pos, **s, vfc_median=want,
                             diff=round(d, 4), tol=cfg["pc_tol_s"], verdict="pass" if p else "fail",
                             rows_both=int(len(gm)), rows_only_mine=int(((m._merge == "left_only") & (m.phase == ph)).sum()),
                             rows_only_vfc=int(((m._merge == "right_only") & (m.phase == ph)).sum()),
                             row_absdiff_max=round(float(np.nanmax(rowdiff)) if rowdiff.notna().any() else np.nan, 6),
                             grid_read_absdiff_max=round(float((gm.wide - gm.wide_vfc).abs().max()), 6), run=RUN))
    cpu = [time_file(p) for p in sorted((scr / "logs").glob("pc_part*.time"))]
    res = pd.DataFrame(rows)
    res.to_csv(out / "tables" / "v2_positive_control.csv", index=False)
    m.to_csv(scr / "tables" / "v2_pc_rows_PRIVATE.csv", index=False, float_format="%.6f")
    js = dict(check="V2 positive control OZB.CN (VF2b-C's vfc_real.py unchanged, --picked-only)",
              verdict="pass" if ok else "fail", cpu_s=round(float(np.nansum([c[0] for c in cpu])), 1),
              wall_s_max=round(float(np.nanmax([c[1] for c in cpu])), 1),
              maxrss_gib_max=round(float(np.nanmax([c[2] for c in cpu])), 2), parts=len(cpu),
              rows=res.to_dict("records"), run=RUN)
    C.json_dump(js, out / "checks" / "v2_positive_control.json")
    return js


def station_rows(cfg, scr, sta, tag=""):
    f = scr / "work" / "stations" / sta / f"events_{sta}{tag}_PRIVATE.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d["off_sensor"] = d["prod"] - d.T_sensor
    d["off_equal"] = d["prod"] - d.T_equal
    return d


def flat_metrics(p, ph, pos, d_c, tol):
    g = p[(p.phase == ph) & (p.position == pos)].copy()
    g["off"] = g["prod"] - g.mine
    med = g.groupby("H").off.median()
    cnt = g.groupby("H").off.count()
    med = med[cnt > 0]
    use = med[med.index >= 25.0 - 1e-6]
    out = dict(n_H=int(use.size))
    if use.size >= 5:
        out.update(range=round(float(use.max() - use.min()), 4),
                   slope_per100=round(float(np.polyfit(use.index.to_numpy(float), use.to_numpy(float), 1)[0] * 100), 4))
        out["flat"] = "flat" if out["range"] <= tol else "not flat"
    else:
        out.update(range=np.nan, slope_per100=np.nan, flat="NOT MEASURED")
    near = med[[h for h in (25.0, 40.0, 60.0) if h in med.index]]
    out["near_25_60"] = round(float(near.median()), 4) if near.size else np.nan
    hd = med.index[np.argmin(np.abs(med.index.to_numpy(float) - d_c))] if med.size else np.nan
    out["at_d"] = round(float(med.loc[hd]), 4) if med.size else np.nan
    out["H_at_d"] = hd
    loc = [h for h in med.index if abs(h - (d_c - 20)) < 0.11 or abs(h - d_c) < 0.11 or abs(h - (d_c + 20)) < 0.11]
    out["tile_local_range"] = round(float(med.loc[loc].max() - med.loc[loc].min()), 4) if len(loc) >= 2 else np.nan
    out["n_tile_local"] = len(loc)
    out["H10"] = round(float(med.loc[10.0]), 4) if 10.0 in med.index else np.nan
    out["missing_points"] = int(g.off.isna().sum())
    out["points"] = int(len(g))
    return out, med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=["pc", "v3", "all"])
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out, scr = Path(cfg["out"]), Path(cfg["scr"])
    (scr / "tables").mkdir(parents=True, exist_ok=True)
    (out / "checks").mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    v1 = json.loads((out / "checks" / "v1_validation.json").read_text())
    print("V1", v1["verdict"])
    pc = read_pc(cfg, out, scr)
    print(pd.DataFrame(pc["rows"])[["phase", "position", "n", "median", "vfc_median", "diff", "verdict", "rows_both",
                                     "row_absdiff_max", "grid_read_absdiff_max"]].to_string(index=False))
    print("V2", pc["verdict"], "cpu", pc["cpu_s"])
    if a.stage == "pc":
        return
    sel = pd.read_csv(out / "tables" / "stations_stage_a.csv")
    meta = pd.read_csv(out / "tables" / "land_stations_meta.csv").set_index("sta")
    stations = ["OZB.CN"] + list(sel.sta)
    tol, tol95 = cfg["tol_median_s"], cfg["tol_p95_s"]
    summ, verd, allrows, bounds = [], [], [], []
    for sta in stations:
        d = station_rows(cfg, scr, sta)
        if d is None:
            continue
        allrows.append(d)
        for ph in "PS":
            g = d[d.phase == ph]
            b = dict(sta=sta, phase=ph, rows=len(g), ref_nonpos=int((g[["T_sensor", "T_equal"]] <= 0).sum().sum()),
                     ref_missing=int(g[["T_sensor", "T_equal"]].isna().sum().sum()),
                     grid_bad=int((~np.isfinite(g["prod"]) | (g["prod"] <= 0)).sum()),
                     crop_vs_fine_max=round(float((g["prod"] - g.fine).abs().max()), 7) if g.grid_kind.iloc[0] == "fine_crop" else np.nan,
                     prod_vs_wide_max=round(float((g["prod"] - g.wide).abs().max()), 7) if g.grid_kind.iloc[0] == "wide" else np.nan)
            bounds.append(b)
            rec = dict(sta=sta, phase=ph, grid_kind=g.grid_kind.iloc[0], dist_c_km=meta.loc[sta, "dist_c_km"],
                       dist_rows_min=round(g.dist.min(), 1), dist_rows_max=round(g.dist.max(), 1),
                       elev_m=meta.loc[sta, "elev_m"], net=meta.loc[sta, "net"],
                       placement_km=meta.loc[sta, "placement_km"],
                       sensor_above_surface_km=meta.loc[sta, "sensor_above_surface_km"],
                       flag=meta.loc[sta, "flag"] if isinstance(meta.loc[sta, "flag"], str) else "")
            for pos in ("sensor", "equal"):
                s = st(g[f"off_{pos}"])
                summ.append(dict(**rec, position=pos, **s, tol_median=tol[ph], tol_p95=tol95[ph],
                                 g6=g6_word(s["median"], s["n"], tol[ph]),
                                 p95_over=bool(s["p95abs"] > tol95[ph]) if s["n"] else None, run=RUN))
            slant = st(g.off_sensor - g.off_equal)
            rec.update(slant_median=slant["median"], slant_n=slant["n"])
            verd.append(rec)
    S = pd.DataFrame(summ)
    S.to_csv(out / "tables" / "station_offsets.csv", index=False)
    pd.concat(allrows).to_csv(scr / "tables" / "station_event_rows_PRIVATE.csv", index=False, float_format="%.6f")
    B = pd.DataFrame(bounds)
    B.to_csv(out / "tables" / "bounds.csv", index=False)
    # V3 reproduction
    v3 = []
    for sta in ("GDR.CN", "B928.PB"):
        R = cfg["vfc_reference_medians_s"][sta]
        for ph in "PS":
            for pos in ("sensor", "equal"):
                r = S[(S.sta == sta) & (S.phase == ph) & (S.position == pos)]
                if r.empty:
                    continue
                med = float(r["median"].iloc[0])
                dd = med - R[f"{ph}_{pos}"]
                v3.append(dict(sta=sta, phase=ph, position=pos, n=int(r.n.iloc[0]), median=med,
                               vfc_median=R[f"{ph}_{pos}"], diff=round(dd, 4),
                               verdict="pass" if abs(dd) <= cfg["pc_tol_s"] else "fail", run=RUN))
    V3 = pd.DataFrame(v3)
    V3.to_csv(out / "tables" / "v3_reproduction.csv", index=False)
    v3v = "pass" if len(V3) == 8 and (V3.verdict == "pass").all() else ("fail" if len(V3) == 8 else "error")
    C.json_dump(dict(check="V3 reproduction GDR.CN, B928.PB", verdict=v3v, rows=v3, run=RUN),
                out / "checks" / "v3_reproduction.json")
    print(V3.to_string(index=False))
    print("V3", v3v)
    if a.stage == "v3":
        print(S[S.sta.isin(["OZB.CN", "GDR.CN", "B928.PB"])].to_string(index=False))
        return
    # profiles and flatness
    fl, prof_all = [], []
    for sta in stations:
        f = scr / "work" / "stations" / sta / f"profile_{sta}.csv"
        if not f.exists():
            continue
        p = pd.read_csv(f)
        prof_all.append(p)
        d_c = float(meta.loc[sta, "dist_c_km"])
        for ph in "PS":
            for pos in ("sensor", "equal"):
                m, med = flat_metrics(p, ph, pos, d_c, tol[ph])
                fl.append(dict(sta=sta, phase=ph, position=pos, dist_c_km=d_c, tol=tol[ph], **m, run=RUN))
    FL = pd.DataFrame(fl)
    FL.to_csv(out / "tables" / "flatness.csv", index=False)
    if prof_all:
        P = pd.concat(prof_all, ignore_index=True)
        P["off"] = P["prod"] - P.mine
        P.to_csv(out / "tables" / "profiles.csv", index=False, float_format="%.5f")
        pm = P[P.H >= 10].groupby(["sta", "phase", "position", "H"]).off.median().unstack("H").round(3)
        pm.to_csv(out / "tables" / "profile_medians_wide.csv")
    # early offsets and 3-D
    e3 = []
    for _, r in S[(S.position == "sensor") & (S.g6 == "FAIL-early")].iterrows():
        f = FL[(FL.sta == r.sta) & (FL.phase == r.phase) & (FL.position == "sensor")]
        if f.empty:
            continue
        f = f.iloc[0]
        t = tol[r.phase]
        word = ("early within 60 km" if np.isfinite(f.near_25_60) and f.near_25_60 <= -t else
                "early grows with distance" if np.isfinite(f.near_25_60) else "NOT MEASURED")
        e3.append(dict(sta=r.sta, phase=r.phase, median_sensor_events=r["median"], near_25_60=f.near_25_60,
                       at_d=f.at_d, bound_3d_growth_s=round(max(0.0, f.near_25_60 - f.at_d), 4)
                       if np.isfinite(f.near_25_60) and np.isfinite(f.at_d) else np.nan, word=word, run=RUN))
    E3 = pd.DataFrame(e3)
    E3.to_csv(out / "tables" / "early_3d_bound.csv", index=False)
    # V4 bottom check
    v4 = dict(check="V4 section bottom 70 vs 80 km (farthest station)", verdict="error")
    far = sel.sort_values("dist_c_km").sta.iloc[-1]
    d80, d70 = station_rows(cfg, scr, far), station_rows(cfg, scr, far, "_zbot70")
    if d80 is not None and d70 is not None:
        mm = d80.merge(d70, on=["pid", "phase"], suffixes=("", "_70"))
        dd = (mm.T_sensor_70 - mm.T_sensor)
        flagged = mm.loc[dd.abs() > 0.005, ["pid", "phase"]]
        v4 = dict(check=v4["check"], station=far, rows=int(len(mm)), max_abs_diff_s=round(float(dd.abs().max()), 5),
                  median_diff_s=round(float(dd.median()), 5), n_flagged=int(len(flagged)),
                  missing_70=int(mm.T_sensor_70.isna().sum()),
                  verdict="no row bottom-sensitive" if len(flagged) == 0 else f"{len(flagged)} rows bottom-sensitive")
    C.json_dump(dict(**v4, run=RUN), out / "checks" / "v4_bottom.json")
    # cost
    cost = []
    for sta in stations:
        c = {}
        for part in ("events", "profile"):
            cpu, wall, rss = time_file(scr / "logs" / f"{sta}_{part}.time")
            c[f"cpu_{part}_s"], c[f"wall_{part}_s"], c[f"rss_{part}_gib"] = round(cpu, 1), round(wall, 1), round(rss, 2)
        cost.append(dict(sta=sta, dist_c_km=float(meta.loc[sta, "dist_c_km"]), **c,
                         cpu_s=round(c["cpu_events_s"] + c["cpu_profile_s"], 1)))
    CO = pd.DataFrame(cost)
    CO["core_h"] = (CO.cpu_s / 3600).round(4)
    CO.to_csv(out / "tables" / "cost_per_station.csv", index=False)
    v1cpu = float(v1.get("cpu_s", np.nan))
    v1t = time_file(scr / "logs" / "v1_valid.time")
    v4cpu = time_file(scr / "logs" / f"{far}_events_zbot70.time")[0]
    ok = CO.cpu_s.notna()
    b, a0 = np.polyfit(CO.dist_c_km[ok], CO.cpu_s[ok], 1) if ok.sum() >= 3 else (np.nan, np.nan)
    rest76 = meta[~meta.index.isin(sel.sta)]
    rest75 = rest76[rest76.index != "OZB.CN"]
    proj = {}
    for k, rr in (("76", rest76), ("75", rest75)):
        model = float(np.sum(a0 + b * rr.dist_c_km)) / 3600
        mean = float(CO.cpu_s[ok].mean()) * len(rr) / 3600
        proj[k] = dict(n=len(rr), model_core_h=round(model, 2), mean_core_h=round(mean, 2),
                       projection_core_h=round(max(model, mean), 2))
    stage_a = (np.nansum([v1t[0] if np.isfinite(v1t[0]) else v1cpu, pc["cpu_s"], CO.cpu_s.sum(), v4cpu])) / 3600
    total86 = stage_a + proj["76"]["projection_core_h"]
    cj = dict(stage_a_core_h=round(stage_a, 3), v1_cpu_s=v1t[0], pc_cpu_s=pc["cpu_s"],
              stations_cpu_s=round(float(CO.cpu_s.sum()), 1), v4_cpu_s=v4cpu,
              per_station_core_h=dict(mean=round(float(CO.core_h.mean()), 4), min=round(float(CO.core_h.min()), 4),
                                      max=round(float(CO.core_h.max()), 4)),
              cost_model=dict(intercept_s=round(float(a0), 1), slope_s_per_km=round(float(b), 3)),
              projection=proj, total_86_core_h=round(total86, 2),
              alarm_45=bool(total86 > cfg["project_alarm_core_h_86"]), cap_core_h=cfg["cap_core_h"], run=RUN)
    C.json_dump(cj, out / "cost.json")
    # verdict table
    V = pd.DataFrame(verd)
    for pos in ("sensor", "equal"):
        for ph in "PS":
            s = S[(S.position == pos) & (S.phase == ph)].set_index("sta")
            V.loc[V.phase == ph, f"median_{pos}"] = V.loc[V.phase == ph, "sta"].map(s["median"])
            V.loc[V.phase == ph, f"p95_{pos}"] = V.loc[V.phase == ph, "sta"].map(s["p95abs"])
            V.loc[V.phase == ph, f"n_{pos}"] = V.loc[V.phase == ph, "sta"].map(s["n"])
            V.loc[V.phase == ph, f"g6_{pos}"] = V.loc[V.phase == ph, "sta"].map(s["g6"])
            f = FL[(FL.position == pos) & (FL.phase == ph)].set_index("sta")
            V.loc[V.phase == ph, f"flat_{pos}"] = V.loc[V.phase == ph, "sta"].map(f["flat"])
            V.loc[V.phase == ph, f"range_{pos}"] = V.loc[V.phase == ph, "sta"].map(f["range"])
    V["cpu_core_h"] = V.sta.map(CO.set_index("sta").core_h)
    V["run"] = RUN
    V.to_csv(out / "tables" / "station_verdicts.csv", index=False)
    # prediction
    Ps = S[(S.position == "sensor") & (S.phase == "P")].set_index("sta")
    new8 = [s for s in sel.sta if s not in ("GDR.CN", "B928.PB")]
    pr = {}
    pr["P1"] = dict(text="positive control within 0.01 s (4 of 4)", met=pc["verdict"] == "pass")
    big = Ps["median"][Ps["median"].abs() > 0.005]
    pr["P2"] = dict(text="mixed signs of P medians at the sensor", positive=int((big > 0).sum()),
                    negative=int((big < 0).sum()), of=int(Ps["median"].notna().sum()),
                    met=bool((big > 0).any() and (big < 0).any()))
    inside = Ps["median"].between(-0.13, 0.13)
    pr["P3"] = dict(text="P medians at the sensor within -0.13..+0.13 s", inside=int(inside.sum()),
                    of=int(Ps["median"].notna().sum()), outside=list(Ps.index[~inside & Ps["median"].notna()]),
                    met=bool(inside[Ps["median"].notna()].all()))
    fs = FL[FL.position == "sensor"]
    nfp = int(((fs.phase == "P") & (fs.flat == "flat")).sum()); nfs = int(((fs.phase == "S") & (fs.flat == "flat")).sum())
    nst = int(fs.sta.nunique())
    pr["P4"] = dict(text="flat beyond 25 km at more than half of the stations (P and S)", flat_P=nfp, flat_S=nfs,
                    of=nst, met="met" if (nfp > nst / 2 and nfs > nst / 2) else
                    ("partly" if (nfp > nst / 2 or nfs > nst / 2) else "not met"))
    fail = Ps.g6.str.startswith("FAIL")
    frac = float(fail.sum()) / max(1, int(Ps.g6.isin(["PASS", "FAIL-late", "FAIL-early"]).sum()))
    pr["P5"] = dict(text="P fails the 0.02 s median at 30-70 % of stations", fail=int(fail.sum()),
                    of=int(Ps.g6.isin(["PASS", "FAIL-late", "FAIL-early"]).sum()), fraction=round(frac, 3),
                    met=bool(0.30 <= frac <= 0.70),
                    new8_fail=int(Ps.loc[[s for s in new8 if s in Ps.index]].g6.str.startswith("FAIL").sum()),
                    new8_of=len([s for s in new8 if s in Ps.index]))
    nmet = sum(1 for k, v in pr.items() if v["met"] in (True, "met"))
    C.json_dump(dict(parts=pr, met=nmet, of=len(pr), run=RUN), out / "prediction_score.json")
    # bounds check
    bv = "pass" if (B.ref_nonpos.sum() == 0 and B.grid_bad.sum() == 0) else "fail"
    C.json_dump(dict(check="bounds: reference times > 0, grid times finite and > 0", verdict=bv,
                     ref_missing=int(B.ref_missing.sum()), crop_vs_fine_max=float(np.nanmax(B.crop_vs_fine_max))
                     if B.crop_vs_fine_max.notna().any() else None,
                     prod_vs_wide_max=float(np.nanmax(B.prod_vs_wide_max)), run=RUN), out / "checks" / "bounds.json")
    cols = ["sta", "phase", "grid_kind", "dist_c_km", "placement_km", "median_sensor", "p95_sensor", "n_sensor",
            "g6_sensor", "median_equal", "p95_equal", "g6_equal", "slant_median", "flat_sensor", "range_sensor",
            "cpu_core_h"]
    print(V[cols].to_string(index=False))
    print(FL.to_string(index=False))
    print(E3.to_string(index=False) if len(E3) else "no FAIL-early")
    print(json.dumps(v4))
    print(json.dumps(cj, indent=1))
    print(json.dumps(pr, indent=1))
    print("bounds", bv)


if __name__ == "__main__":
    main()
