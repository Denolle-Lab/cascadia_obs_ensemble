"""S3 summary: run-folder aggregates of the C-250-full build (draft/test run, region config not signed off). Code only:
every path comes from the caller; the run folder gets distributions and counts only (no event ids).

  python s3_summary.py --out-dir S3_OUT --work S3_WORK --stations STATIONS.csv --tables RUN_TABLES --canon PRIVATE_DIR

Writes: counts_by_stage.csv, terms_check.json (recomputed terms against the LOCDELAY lines run), terms_summary.csv,
terms_by_network.csv, depth_change.csv (it0 -> C-250-full and against v6.3 by nearest used station), floor_and_status.csv,
and per-stage canonical located tables (with surface_elev_km) in --canon for the seismo depth checks.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r1b_netw1d as R1B  # noqa: E402
import r1b_summary as R1S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("out_dir", "work", "stations", "tables", "canon"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    ap.add_argument("--min-n-term", type=int, default=5)
    a = ap.parse_args()
    o, tb, cn = Path(a.out_dir), Path(a.tables), Path(a.canon)
    tb.mkdir(parents=True, exist_ok=True)
    cn.mkdir(parents=True, exist_ok=True)
    st = pd.read_csv(a.stations)
    S = {k: json.loads((o / f"summary_{k}.json").read_text()) for k in ("it0", "terms")}
    T = {k: pd.read_csv(o / f"{k}_PRIVATE.csv") for k in ("it0", "terms")}

    # terms: recomputed from it0, checked against the LOCDELAY lines of the terms-stage controls
    ph0 = pd.read_csv(o / "it0_phases_PRIVATE.csv.gz")
    terms = R1B.static_terms(ph0, T["it0"].rename(columns=dict(event_id="eid"))[["eid", "status"]], st, a.min_n_term)
    ran = {}
    for ctl in sorted(Path(a.work).glob("terms/runs/*/nlloc.in")):
        for ln in ctl.read_text().splitlines():
            if ln.startswith("LOCDELAY"):
                f = ln.split()
                ran.setdefault((f[1], f[2]), set()).add((int(f[3]), float(f[4])))
    tset = terms[terms.term_set]
    diff = [abs(next(iter(ran[(r.sta, r.phase)]))[1] - round(r.term, 5)) if (r.sta, r.phase) in ran else np.inf
            for r in tset.itertuples()]
    filed = pd.read_csv(o / "station_terms_PRIVATE.csv")
    chk = dict(terms_set=int(len(tset)), station_phases=int(len(terms)), locdelay_pairs_in_controls=len(ran),
               pairs_with_one_value=int(sum(len(v) == 1 for v in ran.values())),
               max_abs_recomputed_minus_ran_s=float(max(diff)) if diff else None,
               extra_pairs_in_controls=len(set(ran) - set(zip(tset.sta, tset.phase))),
               max_abs_recomputed_minus_filed_s=float(np.abs(filed.term.values - terms.term.values).max()),
               tcorr_check=S["terms"].get("terms_applied"))
    chk["passed"] = bool(chk["max_abs_recomputed_minus_ran_s"] is not None and chk["max_abs_recomputed_minus_ran_s"] < 6e-6
                         and chk["extra_pairs_in_controls"] == 0 and chk["pairs_with_one_value"] == len(ran)
                         and len(ran) == len(tset) and chk["tcorr_check"]["passed"])
    (tb / "terms_check.json").write_text(json.dumps(chk, indent=1, default=str))
    rows = []
    for ph in ("P", "S"):
        for cls in ("all", "obs", "land"):
            t = terms[(terms.phase == ph) & ((terms.cls == cls) | (cls == "all"))]
            ts = t[t.term_set]
            r = dict(phase=ph, cls=cls, station_phases=int(len(t)), terms_set=int(len(ts)),
                     zero_below_min_n=int((~t.term_set).sum()), residuals_in_set_terms=int(ts.n.sum()),
                     rho_term_vs_median_sdist=R1S.spearman(ts.term, ts.median_sdist_km),
                     rho_term_vs_station_depth=R1S.spearman(ts.term, ts.w_km_bsl))
            r.update({f"term_{k}": v for k, v in R1S.dist_stats(ts.term).items() if k != "n"})
            r.update({f"abs_term_{k}": v for k, v in R1S.dist_stats(ts.term.abs()).items() if k in ("median", "p95")})
            rows.append(r)
    pd.DataFrame(rows).to_csv(tb / "terms_summary.csv", index=False, float_format="%.4f")
    (terms[terms.term_set].groupby(["network", "phase"])
     .agg(stations=("sta", "size"), mean_term=("term", "mean"), median_term=("term", "median"), residuals=("n", "sum"),
          median_sdist_km=("median_sdist_km", "median")).reset_index()
     .to_csv(tb / "terms_by_network.csv", index=False, float_format="%.4f"))
    loc0 = set(T["it0"].event_id[T["it0"].status.eq("LOCATED")])
    p0 = ph0[ph0.eid.isin(loc0) & (ph0.weight > 0)]
    ev_ps = p0.groupby(["eid", "phase"]).res.mean().unstack()
    (tb / "event_S_minus_P_mean_residual_it0.json").write_text(json.dumps(R1S.dist_stats((ev_ps.S - ev_ps.P).dropna()),
                                                                          indent=1))

    # counts and floor per stage; canonical located tables for the seismo depth checks
    crow, frow = [], []
    for k in ("it0", "terms"):
        c = S[k]["counts"]
        crow.append(dict(stage=k, **{kk: c[kk] for kk in (
            "events", "located", "rejected", "other_status", "arrivals_given_all", "arrivals_given_located",
            "phase_lines_located", "arrivals_used_located", "arrivals_weight0_located", "grid_rejected_all",
            "unexplained_loss_share", "above_surface", "floor_within_0p1km", "floor_pinned_0p05km",
            "min_depth_below_surface_km", "box_xy_edge_0p5km", "box_bottom_79p9km", "max_used_sdist_km",
            "used_arrivals_beyond_250km", "repeated_depth_max_events", "unexplained")},
            status_counts=json.dumps(c["status_counts"]), messages_not_located=json.dumps(c["messages_not_located"]),
            reader_max_abs_dt_s=S[k]["reader_check"]["max_abs_dt_s"], reader_n=S[k]["reader_check"]["n"],
            nll_cpu_s=S[k]["nll_cpu_s"], nll_wall_s=S[k]["nll_wall_s"], chunks=S[k]["chunks"],
            chunks_failed=len(S[k]["chunks_failed"])))
        t = T[k]
        L = t.status.eq("LOCATED")
        r = dict(stage=k, located=int(L.sum()), floor_pinned_0p05km=int(t.floor_pinned_0p05km.sum()),
                 share_floor_pinned=float(t.floor_pinned_0p05km.sum() / max(L.sum(), 1)),
                 within_0p1km_merged_surface=int((L & (t.depth_below_surface_km <= 0.1)).sum()),
                 within_1km_merged_surface=int((L & (t.depth_below_surface_km <= 1.0)).sum()),
                 min_depth_below_nll_floor_km=float(t.loc[L, "depth_below_nll_floor_km"].min()))
        r.update({f"surface_minus_floor_km_{q}": v for q, v in
                  R1S.dist_stats((t.nll_floor_km_bsl - t.surface_km_bsl)[L]).items() if q in ("median", "p95", "n")})
        vc = t.loc[L, "depth_km"].round(5).value_counts()
        rep = vc[vc >= 10]
        r.update(depth_values_with_10plus_events=int(len(rep)), events_at_those_values=int(rep.sum()),
                 events_at_those_values_floor_pinned=int(t[L & t.depth_km.round(5).isin(rep.index)]
                                                         .floor_pinned_0p05km.sum()))
        frow.append(r)
        t[L].to_csv(cn / f"c250full_{k}_located_PRIVATE.csv", index=False, float_format="%.6f")
    pd.DataFrame(crow).to_csv(tb / "counts_by_stage.csv", index=False, float_format="%.4f")
    pd.DataFrame(frow).to_csv(tb / "floor_and_status.csv", index=False, float_format="%.4f")

    # depth changes (distributions only), by nearest used station of C-250-full
    m = T["it0"].merge(T["terms"], on="event_id", suffixes=("_it0", "_c"))
    m = m[m.status_it0.eq("LOCATED") & m.status_c.eq("LOCATED")].copy()
    m["dclass"] = R1S.dclass(m.dist_min_km_c.values)
    m["dz_c_minus_it0"] = m.depth_km_c - m.depth_km_it0
    m["dz_c_minus_v63"] = m.depth_km_c - m.v63_depth_bsl_c
    m["dz_it0_minus_v63"] = m.depth_km_it0 - m.v63_depth_bsl_it0
    m["tol_pair"] = np.maximum(0.5, 0.25 * np.maximum(m.sig_z_km_it0, m.sig_z_km_c))
    drows = []
    for lab, g in [("all", m)] + [(c, m[m.dclass == c]) for c in R1S.dclass(np.array([10, 30, 60, 200.]))]:
        for q in ("dz_c_minus_it0", "dz_c_minus_v63", "dz_it0_minus_v63", "depth_km_c", "depth_km_it0",
                  "v63_depth_bsl_c", "sig_z_km_c", "sig_z_km_it0"):
            r = dict(nearest_station_class_km=lab, quantity=q)
            r.update(R1S.dist_stats(g[q]))
            if q.startswith("dz_"):
                r["share_shallower"] = float((g[q] < 0).mean()) if len(g) else np.nan
            if q == "dz_c_minus_it0":
                r["share_abs_gt_max_0p5_0p25sigz"] = float((g[q].abs() > g.tol_pair).mean()) if len(g) else np.nan
            drows.append(r)
    pd.DataFrame(drows).to_csv(tb / "depth_change.csv", index=False, float_format="%.4f")
    print(json.dumps(dict(terms_check=chk["passed"], n_both=int(len(m))), indent=1))


if __name__ == "__main__":
    main()
