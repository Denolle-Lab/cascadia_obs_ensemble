"""R1b summary: per-event deliverables, station-term table, depth-change distributions and one figure from the outputs of
r1b_netw1d.py (draft/test run, region config not signed off). Code only: every path comes from the caller.

  python r1b_summary.py --out-dir R1B_OUT --work R1B_WORK --stations STATIONS.csv --npz DATASET.npz --topo TOPO.bin \
      --deliver DIR_PRIVATE \
      --tables RUN_TABLES --figures RUN_FIGURES

Deliverables (private, per event): c250_it0_PRIVATE.csv, c250_terms_PRIVATE.csv, c250_jack_PRIVATE.csv and
station_terms_PRIVATE.csv in --deliver. Run-folder tables carry distributions and counts only (no event ids):
counts_by_stage.csv, terms_summary.csv, terms_by_network.csv, depth_change.csv, jackknife.csv, terms_check.json.
No reference catalog is read (stage S1 scores); v6.3 enters only as the incoming depth (depth change against it).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r1b_netw1d as M  # noqa: E402

CLASSES = [(0, 25), (25, 50), (50, 100), (100, 1e9)]


def dclass(d):
    lab = np.full(len(d), "", object)
    for lo, hi in CLASSES:
        lab[(d >= lo) & (d < hi)] = f"{lo}-{hi:g}" if hi < 1e9 else f">={lo}"
    return lab


def dist_stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0)
    return dict(n=int(len(x)), median=float(np.median(x)), p05=float(np.percentile(x, 5)),
                p25=float(np.percentile(x, 25)), p75=float(np.percentile(x, 75)), p95=float(np.percentile(x, 95)),
                mean=float(x.mean()))


def spearman(a, b):
    a, b = pd.Series(a, dtype=float), pd.Series(b, dtype=float)
    ok = a.notna() & b.notna()
    return float(a[ok].rank().corr(b[ok].rank())) if ok.sum() > 2 else float("nan")


def nll_skipped(stage_work):
    """eid -> NLLoc message for events NLLoc skipped (no hyp written), read from the chunk logs."""
    out = {}
    for log in sorted(Path(stage_work).glob("runs/*/nll.log")):
        prev = None
        for ln in log.read_text(errors="replace").splitlines():
            if "will be used for location" in ln:
                m = re.search(r"_(v4_\d+)\)", ln)
                prev = m.group(1) if m else None
            elif "skipping event" in ln and prev:
                out[prev] = ln.strip()
    return out


def nll_floor_km_bsl(topo, lon, lat):
    """NLLoc's LOCTOPO_SURFACE value under (lon, lat), read as velmod.c get_surface_z does (nearest node,
    pix_shift 0.5, rows north to south), in km below sea level. Header: <topo>.hdr (GMT-5 style, double)."""
    h = Path(str(topo) + ".hdr").read_text()
    g = {k: float(v) for k, v in re.findall(r"(x_min|x_inc|nx|y_min|y_inc|ny): (\S+)", h)}
    nx, ny = int(g["nx"]), int(g["ny"])
    zd = np.memmap(topo, "<f8", "r", shape=(ny, nx))
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    out = np.full(lon.shape, np.nan)
    ok = np.isfinite(lon) & np.isfinite(lat)
    ix = (0.5 + (lon[ok] - g["x_min"]) / g["x_inc"]).astype(int)
    iy = ny - 1 - (0.5 + (lat[ok] - g["y_min"]) / g["y_inc"]).astype(int)
    out[ok] = -np.asarray(zd[iy, ix], float) / 1000.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--topo", required=True)
    for k in ("out_dir", "work", "stations", "deliver", "tables", "figures"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    ap.add_argument("--min-n-term", type=int, default=5)
    a = ap.parse_args()
    o, dv, tb, fg = Path(a.out_dir), Path(a.deliver), Path(a.tables), Path(a.figures)
    for p in (dv, tb, fg):
        p.mkdir(parents=True, exist_ok=True)
    st = pd.read_csv(a.stations)
    S = json.loads((o / "summary.json").read_text())
    stages = {k: pd.read_csv(o / f"{k}_PRIVATE.csv") for k in ("it0", "terms", "jack") if (o / f"{k}_PRIVATE.csv").exists()}

    # station terms: recomputed from it0 with the run's own function, checked against the LOCDELAY lines it ran with
    ph0 = pd.read_csv(o / "it0_phases_PRIVATE.csv.gz")
    h0 = stages["it0"].rename(columns=dict(event_id="eid"))[["eid", "status"]]
    terms = M.static_terms(ph0, h0, st, a.min_n_term)
    ran = {}
    for ctl in sorted(Path(a.work).glob("terms/runs/*/nlloc.in")):
        for ln in ctl.read_text().splitlines():
            if ln.startswith("LOCDELAY"):
                f = ln.split()
                ran.setdefault((f[1], f[2]), set()).add((int(f[3]), float(f[4])))
    tset = terms[terms.term_set]
    diff = [abs(next(iter(ran[(r.sta, r.phase)]))[1] - round(r.term, 5)) if (r.sta, r.phase) in ran else np.inf
            for r in tset.itertuples()]
    chk = dict(terms_set=int(len(tset)), locdelay_pairs_in_controls=len(ran),
               pairs_with_one_value=int(sum(len(v) == 1 for v in ran.values())),
               max_abs_recomputed_minus_ran_s=float(max(diff)) if diff else None,
               extra_pairs_in_controls=len(set(ran) - set(zip(tset.sta, tset.phase))),
               tcorr_check=S.get("terms_applied"))
    chk["passed"] = bool(chk["max_abs_recomputed_minus_ran_s"] is not None and chk["max_abs_recomputed_minus_ran_s"] < 6e-6
                         and chk["extra_pairs_in_controls"] == 0 and chk["pairs_with_one_value"] == len(ran)
                         and len(ran) == len(tset))
    (tb / "terms_check.json").write_text(json.dumps(chk, indent=1, default=str))
    terms.to_csv(dv / "station_terms_PRIVATE.csv", index=False, float_format="%.5f")

    # deliverables, with the surface elevation in km (positive up) for seismo depth above-surface, the NLLoc floor
    # under the ML epicentre (as NLLoc reads it) and the reason for every event NLLoc did not locate
    z = np.load(a.npz)
    npk = pd.Series(np.bincount(z["pk_ev"], minlength=len(z["ev_names"])), index=z["ev_names"].astype(str))
    names = dict(it0="c250_it0_PRIVATE.csv", terms="c250_terms_PRIVATE.csv", jack="c250_jack_PRIVATE.csv")
    floor_rows, rej_rows = [], []
    for k, t in stages.items():
        t["surface_elev_km"] = -t.surface_km_bsl
        skipped = nll_skipped(Path(a.work) / k)
        not_given = (~t.event_id.isin(pd.read_csv(o / "jack_dropped_PRIVATE.csv").eid) if k == "jack"
                     else pd.Series(False, index=t.index))
        t["n_picks_dataset"] = t.event_id.map(npk).values
        t["reason"] = np.select(
            [t.status.eq("LOCATED"), t.status.eq("REJECTED"), t.event_id.isin(skipped), not_given],
            ["", "NLLoc REJECTED: " + t.message.fillna(""),
             "NLLoc skipped: " + t.event_id.map(skipped).fillna(""),
             "not run: not LOCATED in the terms stage"], "unexplained")
        t["status"] = np.where(t.event_id.isin(skipped) & t.status.eq("NOT_RUN"), "SKIPPED_FEW_ARRIVALS", t.status)
        fl = nll_floor_km_bsl(a.topo, t.lon.values, t.lat.values)
        t["nll_floor_km_bsl"] = fl
        t["depth_below_nll_floor_km"] = t.depth_km - fl
        t["floor_pinned_0p05km"] = t.status.eq("LOCATED") & (t.depth_below_nll_floor_km <= 0.05)
        t["label"] = M.LABEL
        t.to_csv(dv / names[k], index=False, float_format="%.6f")
        loc = t.status.eq("LOCATED")
        r = dict(stage=k, located=int(loc.sum()), unexplained=int((t.reason == "unexplained").sum()),
                 skipped_few_arrivals=int((t.status == "SKIPPED_FEW_ARRIVALS").sum()),
                 floor_pinned_0p05km=int(t.floor_pinned_0p05km.sum()),
                 share_floor_pinned=float(t.floor_pinned_0p05km.sum() / max(loc.sum(), 1)),
                 within_0p1km_merged_surface=int((loc & (t.depth_below_surface_km <= 0.1)).sum()),
                 within_1km_merged_surface=int((loc & (t.depth_below_surface_km <= 1.0)).sum()),
                 min_depth_below_nll_floor_km=float(t.loc[loc, "depth_below_nll_floor_km"].min()))
        r.update({f"surface_minus_floor_km_{q}": v for q, v in
                  dist_stats((t.nll_floor_km_bsl - t.surface_km_bsl)[loc]).items() if q in ("median", "p95", "n")})
        floor_rows.append(r)
        rj = t[t.status.eq("REJECTED")]
        for code, g in rj.groupby(rj.message.str.extract(r"boundary (\d+)")[0].fillna("other")):
            rej_rows.append(dict(stage=k, boundary_code=code, n=int(len(g)),
                                 nearest_station_km_min=float(g.dist_min_km.min()),
                                 nearest_station_km_max=float(g.dist_min_km.max()),
                                 gap_deg_min=float(g.gap_deg.min()), n_given_max=float(g.n_given.max())))
    pd.DataFrame(floor_rows).to_csv(tb / "floor_and_status.csv", index=False, float_format="%.4f")
    pd.DataFrame(rej_rows).to_csv(tb / "rejected_by_boundary.csv", index=False, float_format="%.2f")

    # counts
    rows = []
    for k, key in (("it0", "it0"), ("terms", "terms_stage"), ("jack", "jack")):
        if key in S:
            c = S[key]["counts"]
            r = {kk: c[kk] for kk in ("events", "located", "rejected", "other_status", "arrivals_given_all",
                                      "arrivals_given_located", "phase_lines_located", "arrivals_used_located",
                                      "arrivals_weight0_located", "grid_rejected_all", "unexplained_loss_share",
                                      "above_surface", "floor_within_0p1km", "min_depth_below_surface_km",
                                      "box_xy_edge_0p5km", "box_bottom_79p9km", "max_used_sdist_km",
                                      "used_arrivals_beyond_250km")}
            r.update(stage=k, reader_max_abs_dt_s=S[key]["reader_check"]["max_abs_dt_s"],
                     reader_n=S[key]["reader_check"]["n"], nll_cpu_s=S[key]["nll_cpu_s"],
                     messages_not_located=json.dumps(c["messages_not_located"]))
            rows.append(r)
    pd.DataFrame(rows).to_csv(tb / "counts_by_stage.csv", index=False, float_format="%.4f")

    # term summary
    it0 = stages["it0"]
    loc0 = set(it0.event_id[it0.status.eq("LOCATED")])
    p0 = ph0[ph0.eid.isin(loc0) & (ph0.weight > 0)]
    # common S term per event: mean S residual minus mean P residual of the event (it0)
    ev_ps = p0.groupby(["eid", "phase"]).res.mean().unstack()
    trows = []
    for ph in ("P", "S"):
        for cls in ("all", "obs", "land"):
            t = terms[(terms.phase == ph) & ((terms.cls == cls) | (cls == "all"))]
            ts = t[t.term_set]
            r = dict(phase=ph, cls=cls, station_phases=int(len(t)), terms_set=int(len(ts)),
                     zero_below_min_n=int((~t.term_set).sum()),
                     residuals_in_set_terms=int(ts.n.sum()), rho_term_vs_median_sdist=spearman(ts.term, ts.median_sdist_km),
                     rho_term_vs_station_depth=spearman(ts.term, ts.w_km_bsl))
            r.update({f"term_{k}": v for k, v in dist_stats(ts.term).items() if k != "n"})
            r.update({f"abs_term_{k}": v for k, v in dist_stats(ts.term.abs()).items() if k in ("median", "p95")})
            trows.append(r)
    ts_ = pd.DataFrame(trows)
    ts_.to_csv(tb / "terms_summary.csv", index=False, float_format="%.4f")
    net = (terms[terms.term_set].groupby(["network", "phase"])
           .agg(stations=("sta", "size"), mean_term=("term", "mean"), median_term=("term", "median"),
                residuals=("n", "sum"), median_sdist_km=("median_sdist_km", "median")).reset_index())
    net.to_csv(tb / "terms_by_network.csv", index=False, float_format="%.4f")
    sp = dist_stats((ev_ps.S - ev_ps.P).dropna())
    (tb / "event_S_minus_P_mean_residual_it0.json").write_text(json.dumps(sp, indent=1))

    # depth changes (distributions only)
    t1 = stages["terms"]
    m = it0.merge(t1, on="event_id", suffixes=("_it0", "_c250"))
    both = m.status_it0.eq("LOCATED") & m.status_c250.eq("LOCATED")
    m = m[both].copy()
    m["dclass"] = dclass(m.dist_min_km_c250.values)
    m["dz_c250_minus_it0"] = m.depth_km_c250 - m.depth_km_it0
    m["dz_c250_minus_v63"] = m.depth_km_c250 - m.v63_depth_bsl_c250
    m["dz_it0_minus_v63"] = m.depth_km_it0 - m.v63_depth_bsl_it0
    m["tol_pair"] = np.maximum(0.5, 0.25 * np.maximum(m.sig_z_km_it0, m.sig_z_km_c250))
    drows = []
    for lab, g in [("all", m)] + [(c, m[m.dclass == c]) for c in [x for x in dclass(np.array([10, 30, 60, 200.]))]]:
        for q in ("dz_c250_minus_it0", "dz_c250_minus_v63", "dz_it0_minus_v63", "depth_km_c250", "depth_km_it0",
                  "v63_depth_bsl_c250", "sig_z_km_c250", "sig_z_km_it0"):
            r = dict(nearest_station_class_km=lab, quantity=q)
            r.update(dist_stats(g[q]))
            if q == "dz_c250_minus_it0":
                r["share_abs_gt_max_0p5_0p25sigz"] = float((g[q].abs() > g.tol_pair).mean()) if len(g) else np.nan
                r["share_shallower"] = float((g[q] < 0).mean()) if len(g) else np.nan
            if q in ("dz_c250_minus_v63", "dz_it0_minus_v63"):
                r["share_shallower"] = float((g[q] < 0).mean()) if len(g) else np.nan
            drows.append(r)
    pd.DataFrame(drows).to_csv(tb / "depth_change.csv", index=False, float_format="%.4f")
    pd.DataFrame([dict(nearest_station_class_km=c, n=int((m.dclass == c).sum())) for c in sorted(set(m.dclass))]
                 ).to_csv(tb / "nearest_station_classes.csv", index=False)

    # jackknife (depth-reliability; flags only)
    if "jack" in stages:
        j = t1.merge(stages["jack"], on="event_id", suffixes=("", "_jack"))
        j = j[j.status.eq("LOCATED") & j.status_jack.eq("LOCATED")].copy()
        j["dz_jack"] = j.depth_km_jack - j.depth_km
        j["unstable"] = j.dz_jack.abs() > np.maximum(2.0, 2.0 * j.sig_z_km)
        j["dclass"] = dclass(j.dist_min_km.values)
        jr = []
        for lab, g in [("all", j)] + [(c, j[j.dclass == c]) for c in sorted(set(j.dclass))]:
            r = dict(nearest_station_class_km=lab, n=int(len(g)), unstable=int(g.unstable.sum()),
                     share_unstable=float(g.unstable.mean()) if len(g) else np.nan)
            r.update({f"abs_dz_{k}": v for k, v in dist_stats(g.dz_jack.abs()).items() if k in ("median", "p95")})
            jr.append(r)
        jr = pd.DataFrame(jr)
        jr["not_located_without_nearest"] = int((t1.status.eq("LOCATED")).sum() - len(j))
        jr.to_csv(tb / "jackknife.csv", index=False, float_format="%.4f")
        j[["event_id", "dz_jack", "unstable"]].to_csv(dv / "c250_jack_flags_PRIVATE.csv", index=False,
                                                       float_format="%.4f")

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    bins = np.arange(-6, 82, 1.0)
    for q, lab, c in (("v63_depth_bsl_c250", "v6.3 (incoming)", "0.5"), ("depth_km_it0", "J1 it0", "C0"),
                      ("depth_km_c250", "C-250 (J1 + static terms)", "C3")):
        ax[0].hist(m[q], bins=bins, histtype="step", lw=1.6, color=c, label=f"{lab}")
    ax[0].set_xlabel("depth (km below sea level)")
    ax[0].set_ylabel("events")
    ax[0].legend(fontsize=8)
    ax[0].set_title(f"Blanco chain events located in both runs (n = {len(m)})", fontsize=9)
    ax[1].scatter(m.dist_min_km_c250, m.dz_c250_minus_it0, s=7, c="C3", alpha=0.6)
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_xlabel("nearest used station, C-250 (km)")
    ax[1].set_ylabel("depth C-250 minus it0 (km)")
    ax[1].set_title("effect of the static terms", fontsize=9)
    ax[2].scatter(m.dist_min_km_c250, m.dz_c250_minus_v63, s=7, c="C3", alpha=0.6, label="C-250 minus v6.3")
    ax[2].axhline(0, color="k", lw=0.6)
    ax[2].set_xlabel("nearest used station, C-250 (km)")
    ax[2].set_ylabel("depth difference (km)")
    ax[2].set_title("C-250 minus v6.3 (no reference: S1 scores)", fontsize=9)
    fig.suptitle("R1b network 1D arm C-250, Blanco. DRAFT/TEST RUN (region config not signed off). PRIVATE.",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(fg / "fig_r1b_depths.png", dpi=150)
    print(json.dumps(dict(terms_check=chk["passed"], n_both=int(len(m))), indent=1))


if __name__ == "__main__":
    main()
