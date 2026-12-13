"""S3: network 1D arm C-250-full on the full relocation set of one tile (J1 in the R1a 1-D NonLinLoc recipe, the R1b
driver's functions unchanged), with the RULES_S3 sanity check between it0 and the term pass (draft/test run, region
config not signed off). Code only: every path comes from the caller; no pick, count or private path is in this file.

  python s3_netw1d.py it0 --relocset RS.csv --obs RS.obs --stations STATIONS.csv --frame-npz R1B_DATASET.npz \
      --out OUT --work WORK --nllbin DIR --topo TOPO.bin --surface-dir DIR [--ref-grid DIR ...] [--nproc 16]
  python s3_netw1d.py sanity --out OUT --r1b-npz R1B_DATASET.npz --r1b-events R1B_DATASET_events.csv \
      --r1b-it0 R1B_it0.csv --result S3_SANITY.csv [--tol-km 0.1] [--max-share 0.02]
  python s3_netw1d.py terms (same arguments as it0) --sanity S3_SANITY.csv

Recipe (RULES_S3 section 2; R1b, git dc22a1e7): J1 hung from each station's solid surface at its metadata depth, one
Grid2Time GRID2D grid per phase (h 0.1 km, grid top from the deepest station, y 0-360 km), EDT_OT_WT, LOCGAU 0.2,
oct-tree 200,000 nodes, the event's v6.3 production tile box (z -5..80 km), LOCTOPO_SURFACE floor.
NLLoc frame: the TM frame of --frame-npz (R1b's dataset), so grids, station headers and TRANS equal R1b's.
Pick cut (I1 rule, bayes1d tools/make_real.py): picks whose station lies within --max-dist km of the event's v6.3
epicentre, distances in a TM frame centred on the mean v6.3 epicentre of the relocation set. The cut in the NLLoc
frame is computed beside and its differences are counted. Events with fewer than --min-picks picks left are not given
to NLLoc (status SKIPPED_FEW_PICKS).
it0: no station terms. terms: one static P and S term per station = mean it0 residual over LOCATED events, weight > 0,
n >= --min-n-term (else 0), LOCDELAY <sta> <ph> <n> <term> (delay = mean residual, Q9 sign); refuses to start unless
the sanity result says pass.
Sanity (RULES_S3 section 5): S2 chain events (the R1b dataset events) whose (station, phase, time, error) pick list
equals R1b's; an event differs when both runs locate it and |dz| > --tol-km, or when exactly one run locates it.
Writes <out>/<stage>_PRIVATE.csv (one row per relocation-set event), <stage>_phases_PRIVATE.csv.gz,
picks_given_PRIVATE.csv.gz, station_terms_PRIVATE.csv, summary_<stage>.json.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nll1d as N  # noqa: E402
import reloc_run as RR  # noqa: E402
import r1b_netw1d as R1B  # noqa: E402
import r1b_summary as R1S  # noqa: E402

LABEL = "DRAFT/TEST RUN (region config not signed off); PRIVATE (v6.3 picks, unpublished); S3 C-250-full candidate"


def now():
    return subprocess.run(["date", "-Iseconds"], capture_output=True, text=True).stdout.strip()


def load_set(a):
    rs = pd.read_csv(a.relocset)
    rs["eid"] = "v4_" + rs.ID.astype(str)
    if rs.eid.duplicated().any():
        raise SystemExit("duplicate IDs in the relocation set")
    st = pd.read_csv(a.stations)
    z = np.load(a.frame_npz)
    lat0, lon0 = float(z["lat0"]), float(z["lon0"])
    return rs, st, lat0, lon0


def cut_picks(a, rs, st, proj_nll):
    """I1 cut in the make_real frame (mean v6.3 epicentre of the set); the same cut in the NLLoc frame beside."""
    latc, lonc = float(rs.v63_lat.mean()), float(rs.v63_lon.mean())
    proj_cut = N.tm_proj(latc, lonc)
    allp, cnt_all = RR.load_picks(a.obs, rs, st, proj_cut, None)
    cut = allp[allp.dist_v63_km <= a.max_dist].copy()
    alt, _ = RR.load_picks(a.obs, rs, st, proj_nll, None)
    key = ["eid", "sta", "ph"]
    alt_in = set(map(tuple, alt.loc[alt.dist_v63_km <= a.max_dist, key].values))
    s_cut = set(map(tuple, cut[key].values))
    npk = cut.groupby("eid").size().reindex(rs.eid).fillna(0).astype(int)
    info = dict(frame_cut=dict(lat0=latc, lon0=lonc, rule="TM centred on the mean v6.3 epicentre of the set (make_real)"),
                picks_in=int(len(allp)), picks_out=int(len(cut)), picks_removed_by_distance=int(len(allp) - len(cut)),
                P_out=int((cut.ph == "P").sum()), S_out=int((cut.ph == "S").sum()),
                stations_out=int(cut.sta.nunique()), events_in=int(len(rs)),
                events_with_picks_in=int(allp.eid.nunique()), events_with_picks_out=int(cut.eid.nunique()),
                events_0_picks_out=int((npk == 0).sum()),
                events_1_to_below_min_out=int(((npk > 0) & (npk < a.min_picks)).sum()),
                events_given=int((npk >= a.min_picks).sum()), min_picks=a.min_picks,
                cut_in_nll_frame_minus_cut=len(alt_in - s_cut), cut_minus_cut_in_nll_frame=len(s_cut - alt_in),
                max_pick_dist_in_km=float(allp.dist_v63_km.max()), max_pick_dist_out_km=float(cut.dist_v63_km.max()))
    return cut, npk, info


def run_stage(a, name, extra_delay=None):
    t_start = time.time()
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    summ = dict(label=LABEL, started=now(), argv=sys.argv, stage=name)
    rs, st, lat0, lon0 = load_set(a)
    proj = N.tm_proj(lat0, lon0)
    summ["frame_nll"] = dict(lat0=lat0, lon0=lon0, source="--frame-npz")
    cut, npk, info = cut_picks(a, rs, st, proj)
    summ["pick_cut"] = info
    given = set(npk.index[npk >= a.min_picks])
    pk = cut[cut.eid.isin(given)].copy()
    if name == "it0":
        pk[["eid", "sta", "ph", "t", "err", "dist_v63_km"]].to_csv(out / "picks_given_PRIVATE.csv.gz", index=False,
                                                                   float_format="%.6f")
    used = st[st.sta.isin(pk.sta)].copy()
    dmin = a.dmin if a.dmin is not None else float(np.floor(RR.Z_BOX[0] - used.z_sensor_km_bsl.max() - 1.0))
    g = N.GridSpec(a.h, dmin, a.dmax_z, a.ymax)
    col = N.j1_column()
    tag = f"{col.name}_h{a.h:g}_y{a.ymax:g}"
    root, infos = RR.grid_for(col, g, used, proj, N.trans_line(lat0, lon0), work, a.nllbin, tag)
    summ["grid"] = dict(spec=g.to_dict(), column=col.to_dict(), tag=tag, deepest_station_km_bsl=float(
        used.z_sensor_km_bsl.max()), stations=int(len(used)), buffers={ph: infos[ph]["buf"] for ph in infos})
    summ["grid_carry_over"] = R1B.grid_carry_over(infos, a.ref_grid)
    sys.path.insert(0, a.surface_dir)
    import b4_surface
    evs = rs[["eid", "obs_tile", "v63_depth_bsl", "v63_lat", "v63_lon", "ID"]]
    extra = []
    if extra_delay is not None:
        extra = [f"LOCDELAY {r.sta} {r.phase} {int(r.n)} {r.term:.5f}" for r in extra_delay.itertuples()]
    t0 = time.time()
    dirs, res, wall = RR.locate(pk, evs, root, proj, lat0, lon0, work / name, a.nllbin, a.topo, nproc=a.nproc,
                                chunk=a.chunk, nodes=a.nodes, extra=extra)
    hyp, phases, miss = RR.collect(dirs, pk, evs, surface_fn=b4_surface.surface_m)
    tab = R1B.event_table(hyp, rs, rs.eid.values, proj, name)
    skipped = R1S.nll_skipped(work / name)
    tab["n_picks_cut"] = tab.event_id.map(npk).values
    tab["status"] = np.select([tab.status.eq("NOT_RUN") & (tab.n_picks_cut < a.min_picks),
                               tab.status.eq("NOT_RUN") & tab.event_id.isin(skipped)],
                              ["SKIPPED_FEW_PICKS", "SKIPPED_FEW_ARRIVALS"], tab.status)
    tab["reason"] = np.select(
        [tab.status.eq("LOCATED"), tab.status.eq("REJECTED"), tab.status.eq("SKIPPED_FEW_PICKS"),
         tab.status.eq("SKIPPED_FEW_ARRIVALS")],
        ["", "NLLoc REJECTED: " + tab.message.fillna(""),
         "fewer than " + str(a.min_picks) + " picks within " + f"{a.max_dist:g}" + " km: " + tab.n_picks_cut.astype(str),
         "NLLoc skipped: " + tab.event_id.map(skipped).fillna("")], "unexplained")
    fl = R1S.nll_floor_km_bsl(a.topo, tab.lon.values, tab.lat.values)
    tab["nll_floor_km_bsl"] = fl
    tab["depth_below_nll_floor_km"] = tab.depth_km - fl
    tab["floor_pinned_0p05km"] = tab.status.eq("LOCATED") & (tab.depth_below_nll_floor_km <= 0.05)
    tab["surface_elev_km"] = -tab.surface_km_bsl
    tab["label"] = LABEL
    tab.to_csv(out / f"{name}_PRIVATE.csv", index=False, float_format="%.6f")
    phases.to_csv(out / f"{name}_phases_PRIVATE.csv.gz", index=False, float_format="%.5f")
    loc = tab.status.eq("LOCATED")
    summ["counts"] = R1B.counts(tab, phases)
    summ["counts"].update(status_counts=tab.status.value_counts().to_dict(),
                          unexplained=int((tab.reason == "unexplained").sum()),
                          floor_pinned_0p05km=int(tab.floor_pinned_0p05km.sum()),
                          repeated_depth_max_events=int(tab.loc[loc, "depth_km"].round(5).value_counts().max()))
    summ["reader_check"] = R1B.reader_check(phases, hyp, root)
    summ["events_without_output"] = len(miss)
    summ["chunks"] = len(res)
    summ["chunks_failed"] = [d for d, r in zip(dirs, res) if r["rc"] != 0]
    summ["nll_cpu_s"] = float(sum(r["cpu_s"] for r in res))
    summ["nll_wall_s"] = wall
    summ["max_rss_kb"] = max(r["maxrss_kb"] for r in res)
    if extra_delay is not None:
        tmap = {(r.sta, r.phase): r.term for r in extra_delay.itertuples()}
        exp = np.array([tmap.get((s_, p_), 0.0) for s_, p_ in zip(phases.sta, phases.phase)])
        dtc = np.abs(phases.tcorr.values - exp)
        summ["terms_applied"] = dict(n_phase_lines=int(len(phases)), max_abs_tcorr_minus_term_s=float(np.nanmax(dtc)),
                                     n_nan=int(np.isnan(phases.tcorr.values).sum()),
                                     passed=bool(np.nanmax(dtc) <= 1e-4 and not np.isnan(phases.tcorr.values).any()))
    summ["finished"] = now()
    summ["stage_wall_s"] = time.time() - t_start
    (out / f"summary_{name}.json").write_text(json.dumps(summ, indent=1, default=str))
    keys = ("events", "located", "rejected", "above_surface", "grid_rejected_all", "unexplained", "floor_pinned_0p05km")
    print(json.dumps(dict(stage=name, counts={k: summ["counts"].get(k) for k in keys},
                          status=summ["counts"]["status_counts"], reader=summ["reader_check"]["max_abs_dt_s"],
                          grid_carry_over=[(g_["phase"], g_.get("identical")) for g_ in summ["grid_carry_over"]],
                          cpu_s=summ["nll_cpu_s"], terms_applied=summ.get("terms_applied")), default=str))
    return tab, phases


def cmd_terms(a):
    s = pd.read_csv(a.sanity, comment="#")
    row = s[s.item == "verdict"]
    if row.empty or str(row.value.iloc[0]) != "pass":
        raise SystemExit("sanity result missing or not pass: the term pass does not start")
    out = Path(a.out)
    t0 = pd.read_csv(out / "it0_PRIVATE.csv")
    ph0 = pd.read_csv(out / "it0_phases_PRIVATE.csv.gz")
    st = pd.read_csv(a.stations)
    h0 = t0.rename(columns=dict(event_id="eid"))[["eid", "status"]]
    terms = R1B.static_terms(ph0, h0, st, a.min_n_term)
    terms.to_csv(out / "station_terms_PRIVATE.csv", index=False, float_format="%.5f")
    run_stage(a, "terms", extra_delay=terms[terms.term_set])


def cmd_sanity(a):
    out = Path(a.out)
    z = np.load(a.r1b_npz)
    ev_names = z["ev_names"].astype(str)
    sta_names = z["sta_names"].astype(str)
    evc = pd.read_csv(a.r1b_events)
    tref = pd.to_datetime(evc.set_index("ev_name").t_ref_utc, utc=True, format="ISO8601").dt.tz_localize(None)
    r1 = pd.DataFrame(dict(eid=ev_names[z["pk_ev"]], sta=sta_names[z["pk_sta"]],
                           ph=np.where(z["pk_ph"] == 1, "S", "P"), t_rel=z["pk_t"], err=z["pk_err"]))
    r1["t"] = tref.loc[r1.eid].values + (r1.t_rel.values * 1e9).round().astype("timedelta64[ns]")
    s3 = pd.read_csv(out / "picks_given_PRIVATE.csv.gz", parse_dates=["t"])
    s3all = s3[s3.eid.isin(set(ev_names))]
    key = ["eid", "sta", "ph"]
    m = r1.merge(s3all, on=key, how="outer", suffixes=("_r1b", "_s3"), indicator=True)
    m["dt"] = np.abs((m.t_r1b - m.t_s3) / np.timedelta64(1, "s"))
    m["same"] = m._merge.eq("both") & (m.dt <= 1e-4) & (np.abs(m.err_r1b - m.err_s3) <= 1e-9)
    ident = m.groupby("eid").same.all().reindex(ev_names).fillna(False)
    R = pd.read_csv(a.r1b_it0).set_index("event_id")
    S = pd.read_csv(out / "it0_PRIVATE.csv").set_index("event_id")
    E = pd.DataFrame(index=pd.Index(ev_names, name="event_id"))
    E["identical_picks"] = ident.values
    E["n_picks_r1b"] = r1.groupby("eid").size().reindex(ev_names).values
    E["n_picks_s3"] = s3all.groupby("eid").size().reindex(ev_names).fillna(0).astype(int).values
    E["status_r1b"] = R.status.reindex(ev_names).values
    E["status_s3"] = S.status.reindex(ev_names).fillna("NOT_IN_S3").values
    E["z_r1b"] = R.depth_km.reindex(ev_names).values
    E["z_s3"] = S.depth_km.reindex(ev_names).values
    E["dz"] = E.z_s3 - E.z_r1b
    lr, ls = E.status_r1b.eq("LOCATED"), E.status_s3.eq("LOCATED")
    E["both_located"] = lr & ls
    E["status_mismatch"] = lr != ls
    E["differs"] = (E.both_located & (E.dz.abs() > a.tol_km)) | E.status_mismatch
    E.to_csv(out / "sanity_events_PRIVATE.csv", float_format="%.6f")
    I = E[E.identical_picks]
    share = float(I.differs.mean()) if len(I) else float("nan")
    ok = bool(len(I) > 0 and share <= a.max_share)
    rows = [("chain events (R1b dataset)", len(E)), ("identical pick list within the cut", len(I)),
            ("different pick list (left out)", int((~E.identical_picks).sum())),
            ("identical: located in both", int(I.both_located.sum())),
            ("identical: status mismatch", int(I.status_mismatch.sum())),
            ("identical: not located in either (same status)", int((~I.both_located & ~I.status_mismatch).sum())),
            ("identical: both located, |dz| > tol", int((I.both_located & (I.dz.abs() > a.tol_km)).sum())),
            ("identical: differing (|dz| > tol or status mismatch)", int(I.differs.sum())),
            ("identical: differing share", share),
            ("identical, both located: max |dz| km", float(I.loc[I.both_located, "dz"].abs().max())),
            ("identical, both located: median |dz| km", float(I.loc[I.both_located, "dz"].abs().median())),
            ("tolerance km", a.tol_km), ("maximum share", a.max_share),
            ("verdict", "pass" if ok else "stop")]
    with open(a.result, "w") as fh:
        fh.write("# DRAFT/TEST RUN (region config not signed off). RULES_S3 section 5 sanity check: S3 it0 against "
                 "R1b it0 on S2 chain events with identical pick lists.\n")
        pd.DataFrame(rows, columns=["item", "value"]).to_csv(fh, index=False)
    print(pd.DataFrame(rows, columns=["item", "value"]).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("it0", "sanity", "terms"))
    for k in ("relocset", "obs", "stations", "frame_npz", "nllbin", "topo", "surface_dir", "work", "sanity",
              "r1b_npz", "r1b_events", "r1b_it0", "result"):
        ap.add_argument("--" + k.replace("_", "-"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-grid", action="append", default=[])
    ap.add_argument("--max-dist", type=float, default=250.0)
    ap.add_argument("--min-picks", type=int, default=5)
    ap.add_argument("--nproc", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--nodes", type=int, default=200000)
    ap.add_argument("--h", type=float, default=0.1)
    ap.add_argument("--dmin", type=float, default=None)
    ap.add_argument("--dmax-z", type=float, default=82.0)
    ap.add_argument("--ymax", type=float, default=360.0)
    ap.add_argument("--min-n-term", type=int, default=5)
    ap.add_argument("--tol-km", type=float, default=0.1)
    ap.add_argument("--max-share", type=float, default=0.02)
    a = ap.parse_args()
    if a.cmd == "it0":
        run_stage(a, "it0")
    elif a.cmd == "sanity":
        cmd_sanity(a)
    else:
        cmd_terms(a)


if __name__ == "__main__":
    main()
