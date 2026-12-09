"""N1a build record (catalog-build A1-A11 artefacts for a tile diagnosis; PRIVATE outputs in OUT, never git).

  python n1a_record.py

Fills, from what is on disk (runs in SCR, tables in TAB):
  OUT/checks/stage_counts.csv     events in / rows / located per arm; picks given / arrivals in the hyp / arrivals used
                                  (weight > 0) per arm and station class; arrivals entering each term fit
  OUT/checks/build_checks.csv     one row per check (A0-A11), status pass | warn | fail | error | not_applicable
  OUT/checks/chain_scorecard.csv  one row per arm step, reference and distance class (fixed pairs from n1a_select.py);
                                  verdict against the priors' pass and hard windows (CP-NE-3, CP-BL-3, CP-BL-4); the S-P
                                  reference and aggregates without a prior row are descriptive
  OUT/checks.json, OUT/manifest.json (tool, grid, model, floor and input hashes; code commit), and the core-hour cost.
Label: candidate diagnosis (N1a accepts nothing; nothing here is a catalog version).
"""
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from n1a_common import (CAT63, FINE, GRID_MD5, LOC2SSST, NLL, OUT, PROD, SCR, TAB, WIDE, json_dump, log, md5,
                        parse_event_hyp, read_blocks, sha256, stations)

NOW = time.strftime("%Y-%m-%d %H:%M %Z")
MODEL = Path("/wd1/mdenolle_data/tomo_v1/rebuild_mins1/start_model_v0.5.2/models/cascadia_obs_tomo/v0.5.2.nc")
FLOOR = Path("/wd1/mdenolle_data/reloc_v5/topo/topo_15s_cons_merged_eft.bin")
SUB = {"nootka": "Nootka-Explorer seaward", "blanco": "Blanco"}
# (pass, hard) windows on |median ours - reference|, km; None = descriptive
TOL = {"Hutchinson seaward": (3.0, 6.0, "CP-NE-3"), "Ren east": (2.8, 5.6, "CP-BL-3"), "Ren west": (2.8, 5.6, "CP-BL-3"),
       "Lange West": (2.3, 4.6, "CP-BL-4"), "Lange Surveyor": (2.3, 4.6, "CP-BL-4"),
       "Lange Cascadia Depression": (2.3, 4.6, "CP-BL-4"), "Lange Blanco Ridge": (5.0, 10.0, "CP-BL-4"),
       "Lange Gorda Depression": (5.0, 10.0, "CP-BL-4")}


def cls_of(st):
    return st.cls.to_dict()


def picks_given(sname, st):
    """picks in the job obs files of the set, by station class and phase."""
    jobs = json.loads((SCR / "jobs" / "jobs.json").read_text())[sname]
    c = st.cls.to_dict()
    rows = []
    for name in jobs:
        for b in read_blocks(SCR / "jobs" / sname / f"{name}.obs"):
            for l in b.split("\n")[1:]:
                t = l.split()
                if len(t) > 4:
                    rows.append((c.get(t[0], "unknown"), t[4]))
    return pd.DataFrame(rows, columns=["cls", "phase"])


def final_folders():
    out = {}
    for sname in ("nootka", "blanco"):
        d = {"it0": SCR / "runs" / f"it0_{sname}"}
        f = SCR / "static" / sname / "static.json"
        if f.exists():
            K = json.loads(f.read_text())["iterations"]
            d[f"static_it{K}"] = SCR / "runs" / f"static_{sname}_it{K}"
        for sd in sorted((SCR / "ssst").glob(f"{sname}*")):
            if (sd / "ssst.json").exists():
                k = json.loads((sd / "ssst.json").read_text())["passes"]
                d[f"{sd.name.replace(sname, 'ssst')}_it{k}"] = sd / f"it{k}"
        out[sname] = d
    return out


def arrivals_of(rd):
    f = rd / "arrivals.parquet"
    if f.exists():
        return pd.read_parquet(f)
    rows = []
    for h in sorted(rd.glob("*/loc.*_v4_*.grid0.loc.hyp")):
        e, ar = parse_event_hyp(h)
        if "ID" in e:
            for a in ar:
                a["ID"] = e["ID"]
                rows.append(a)
    ar = pd.DataFrame(rows)
    ar.to_parquet(f, index=False)
    return ar


def stage_counts(st):
    rows = []
    c = st.cls.to_dict()
    sets = pd.read_csv(SCR / "event_sets.csv")
    for sname, folders in final_folders().items():
        n_in = int((sets.set == sname).sum())
        rows.append(dict(step="A1", stage="event set (fixed, n1a_select.py)", subregion=SUB[sname], station_class="all",
                         item="events", n_in=n_in, n_out=n_in, n_dropped=0, reason="", checked_at=NOW))
        pg = picks_given(sname, st)
        for arm, rd in folders.items():
            ev = pd.read_parquet(rd / "events.parquet")
            ev = ev[ev.ID.isin(sets.ID[sets.set == sname])]
            loc = ev.status.eq("LOCATED")
            rows.append(dict(step="A6" if arm == "it0" else "A7", stage=f"locate {arm}", subregion=SUB[sname],
                             station_class="all", item="events", n_in=n_in, n_out=int(loc.sum()),
                             n_dropped=int(n_in - loc.sum()),
                             reason=f"REJECTED {int(ev.status.eq('REJECTED').sum())} (NLLoc lateral/bottom edge), "
                                    f"no row {int(n_in - len(ev))}; counted, not dropped from the tables", checked_at=NOW))
            ar = arrivals_of(rd)
            ar = ar[ar.ID.isin(ev.ID[loc])]
            ar["cls"] = ar.sta.map(c).fillna("unknown")
            for cl in ["land", "shelf/slope OBS", "deep OBS"]:
                for ph in ("P", "S"):
                    gv = int(((pg.cls == cl) & (pg.phase == ph)).sum())
                    m = (ar.cls == cl) & (ar.phase == ph)
                    used = int((m & (ar.w > 0)).sum())
                    rows.append(dict(step="A6" if arm == "it0" else "A7", stage=f"locate {arm}", subregion=SUB[sname],
                                     station_class=cl, item=f"{ph} arrivals (given -> weight > 0 in located events)",
                                     n_in=gv, n_out=used, n_dropped=gv - used,
                                     reason=f"in hyp {int(m.sum())}; weight 0 {int((m & (ar.w <= 0)).sum())}; "
                                            "rest in rejected events", checked_at=NOW))
        # term fits
        h = SCR / "static" / sname / "history.csv"
        if h.exists():
            H = pd.read_csv(h)
            for _, r in H.iterrows():
                rows.append(dict(step="A7", stage=f"static fit it{int(r.iteration)}", subregion=SUB[sname],
                                 station_class="all", item="arrivals entering the static fit",
                                 n_in=np.nan, n_out=int(r.arrivals), n_dropped=np.nan,
                                 reason=f"production static rule (nphs >= 8, gap <= 270, rms <= 0.6): {int(r.events_rule)} "
                                        "events", checked_at=NOW))
        h = SCR / "ssst" / sname / "history.json"
        if h.exists():
            for r in json.loads(h.read_text()):
                if "selected" in r:
                    ex = r.get("excluded_by_resmax", {})
                    rows.append(dict(step="A7", stage=f"SSST fit pass {r['k']}", subregion=SUB[sname], station_class="all",
                                     item="arrivals entering Loc2ssst (LSPHSTAT selection)", n_in=r["arrivals"],
                                     n_out=r["selected"], n_dropped=r["arrivals"] - r["selected"],
                                     reason=f"LSPHSTAT 0.6 6 300 1.0 2.0 30; |res| above the phase limit: P {ex.get('P')} "
                                            f"S {ex.get('S')}", checked_at=NOW))
    pd.DataFrame(rows).to_csv(OUT / "checks" / "stage_counts.csv", index=False)
    return pd.DataFrame(rows)


def scorecard():
    S = pd.read_csv(TAB / "n1a_scores.csv")
    S = S[S.arm.isin(["it0", "static", "ssst", "ssst_obsS4", "prod_ssst"])].copy()
    order = {"it0": 0, "prod_ssst": 1, "static": 2, "ssst": 3, "ssst_obsS4": 4}
    S["o"] = S.arm.map(order)
    S = S.sort_values(["set", "reference", "dist_class", "o", "it"])
    rows = []
    for (sname, ref, dc), g in S.groupby(["set", "reference", "dist_class"], sort=False):
        base = g[g.arm == "it0"].median_km
        base = float(base.iloc[0]) if len(base) else np.nan
        prev = {}
        for _, r in g.iterrows():
            key = r.arm
            pv = prev.get(key, base) if r.arm != "it0" else np.nan
            tol = TOL.get(r.reference)
            if tol is None:
                verdict = "descriptive (no prior window)"
            else:
                a = abs(r.median_km)
                verdict = f"{'PASS' if a <= tol[0] else ('MARGINAL' if a <= tol[1] else 'FAIL')} ({tol[2]})"
            if r.reference.startswith("S-P"):
                rtype, rind = "near-OBS S-P depth (OBS within 5 km), 1D column", "partly: same picks, not the 3D model"
            elif r.reference.startswith("Hutchinson"):
                rtype, rind = "published OBS relocation (SeaJade, matched)", "yes (other network and picks)"
            else:
                rtype, rind = "published OBS relocation (matched)", "partly: same OBS deployment, other picks and code"
            step = {"it0": "A6 it0 (production recipe)", "prod_ssst": f"production SSST pass {r.it}",
                    "static": f"A7 static it{r.it}", "ssst": f"A7 SSST pass {r.it}",
                    "ssst_obsS4": f"A7 SSST (OBS S cap 4 s) pass {r.it}"}[r.arm]
            rows.append(dict(step=step, product_version=f"N1a/{sname}/{r.arm}/it{r.it} (candidate diagnosis)",
                             subregion=SUB[sname], tectonic_unit=r.reference, dist_class=dc, tier="all", mag_class="all",
                             reference=r.reference, reference_type=rtype, reference_datum="km bsl (bsf references "
                             "converted with the reference seafloor)", reference_independent=rind, n_pairs=int(r.n),
                             median_dz_km=r.median_km, p90_abs_dz_km=r.p90_abs_km, ci_low_km=r.ci_lo, ci_high_km=r.ci_hi,
                             change_vs_previous_step_km=(r.median_km - pv) if np.isfinite(pv) else np.nan,
                             verdict=verdict, notes=f"tiles {int(r.tiles)}; event-level CI {r.ci_ev_lo:.2f} to {r.ci_ev_hi:.2f}"))
            if r.arm != "it0":
                prev[key] = r.median_km
    C = pd.DataFrame(rows)
    C.to_csv(OUT / "checks" / "chain_scorecard.csv", index=False, float_format="%.3f")
    return C


def cost():
    """core-hour upper bounds: wall time x processes for every n1a run and SSST pass (from run.json / logs)."""
    tot, parts = 0.0, {}
    for f in (SCR / "runs").glob("*/run.json"):
        j = json.loads(f.read_text())
        if "core_s_upper" in j:
            parts[f.parent.name] = j["core_s_upper"] / 3600
    for sd in sorted((SCR / "ssst").glob("*")):
        sname = sd.name
        for f in sd.glob("it*/run.json"):
            if f.parent.name == "it0":
                continue
            j = json.loads(f.read_text())
            parts[f"ssst_{sname}_{f.parent.name}"] = j.get("wall_min", 0) * 8 / 60
        lg = SCR / "logs" / f"ssst_{sname}.log"
        if lg.exists():
            for l in lg.read_text().splitlines():
                if "tasks in" in l and "min" in l and l.split()[2].startswith("g"):
                    t = float(l.split("tasks in")[1].split("min")[0])
                    parts[f"ssst_{sname}_{l.split()[2].rstrip(':')}_loc2ssst"] = t * 8 / 60
    tot = sum(parts.values())
    return tot, parts


def main():
    (OUT / "checks").mkdir(parents=True, exist_ok=True)
    st = stations()
    SC = stage_counts(st)
    C = scorecard()
    B = pd.read_csv(TAB / "n1a_physical_bounds.csv")
    a0 = json.loads((SCR / "arm0_vs_production.json").read_text())
    rows = []

    def chk(step, cid, status, value, thr, unit, msg, ev, led=""):
        rows.append(dict(step=step, check_id=cid, status=status, value=value, threshold=thr, unit=unit, message=msg,
                         evidence=ev, ledger_ids=led, checked_at=NOW))

    chk("A0", "ledger_and_memory_search", "pass", "EL-093 plan; D-B173/D-B174", "search before build", "",
        "plan registered by the study lead; no earlier N1a run in the ledger", str(OUT / "build_plan.md"), "EL-093;EL-096")
    chk("A4", "model_gate_G1", "pass", "PASS (S7 stop accepted)", "G1 on the grids the locator reads", "",
        "inherited from D-B166 for v0.5.2 and time_v6_v0.5.2; not re-run here", "D-B166", "")
    chk("A5", "forward_times_exact_and_independent", "error", "missing", "forward_check.json for time_v6_v0.5.2", "",
        "no exact-1D or independent-code comparison of the NLL grids found on disk; N1a may not build grids (brief); "
        "defect N1a-D1", str(PROD / "grids_time_v6_v0.5.2.check.json"), "")
    chk("A5", "forward_times_at_obs_external_F1", "fail",
        "S per-station median error -0.44 to +0.24 s; 0.2-0.6 s varying with source depth in the top 4 km",
        "G6: median within 0.02 s (P) / 0.035 s (S), no depth or distance trend", "s",
        "F1 (EL-123, unverified) and W2 verifier B: production-recipe 1D copies of the NLL grids against exact times "
        "at tile-t10_45 OBS; the per-station part is absorbed by OBS terms (G7), the depth-varying part is not; "
        "defect N1a-D6; corrected grids F2a (EL-125)",
        "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/F/f1_forward_table.csv;"
        "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/W/W2/verify_B/tables/f1_reference_check_summary.csv",
        "EL-123;EL-125")
    md5s = set()
    for f in list((SCR / "runs").glob("*/run.json")) + list((SCR / "ssst").glob("*/it*/run.json")):
        j = json.loads(f.read_text())
        if "grid_manifest_md5" in j:
            md5s.add(j["grid_manifest_md5"])
    chk("A5", "no_new_grids", "pass" if md5s <= {"24889b5846bbe1fa7c06b25b7e4a998e"} else "fail", len(md5s - {"24889b5846bbe1fa7c06b25b7e4a998e"}),
        "0 grids outside the production manifest (SSST corrections = production Loc2ssst on the production grids)", "grids",
        "every base grid read is in the production manifest", str(GRID_MD5), "")
    for sname, s in a0.items():
        ok = s["status_same"] == s["n"] and s["n_dz_gt_0p01"] == 0 and s["max_dh_km"] <= 0.01
        chk("A6", f"arm0_reproduces_production_{sname}", "pass" if ok else "fail", s["max_abs_dz_km"], "max |dz'| <= 0.01 km",
            "km", f"status same {s['status_same']}/{s['n']}; located both {s['located_both']}; max dh {s['max_dh_km']} km; "
            f"max dt {s['max_abs_dt_s']} s", str(SCR / "arm0_vs_production.json"), "")
    for _, b in B.iterrows():
        tag = f"{b.set}_{b.arm}_it{b.it}"
        if b.arm not in ("it0", "static", "ssst", "ssst_obsS4", "prod_ssst"):
            continue
        chk("A6", f"rows_accounted_{tag}", "pass" if b.rows == b.events else "fail", int(b.rows), f"= {int(b.events)} events",
            "events", f"located {int(b.located)}, rejected {int(b.rejected)}", str(TAB / "n1a_physical_bounds.csv"))
        chk("A6", f"above_floor_{tag}", "pass" if b.above_floor_impossible == 0 else "fail", int(b.above_floor_impossible),
            "0 events with h_floor < 0", "events", "NLLoc floor (LOCTOPO_SURFACE) is honoured", str(TAB / "n1a_physical_bounds.csv"))
        chk("A6", f"at_or_above_seafloor_{tag}", "pass" if b.at_or_above_seafloor == 0 else "warn",
            int(b.at_or_above_seafloor), "count (bsf <= 0)", "events", "counted and traced, never moved",
            str(TAB / "n1a_physical_bounds.csv"))
        chk("A6", f"floor_pinned_{tag}", "warn" if b.floor_pinned > 0 else "pass", int(b.floor_pinned),
            "count (h_floor < 1.5 ns_z)", "events", "traced; defect N1a-D2", str(TAB / "n1a_physical_bounds.csv"))
        p, h = (10, 20) if b.set == "nootka" else (5, 10)
        pct = float(b.deeper_than_prior_pct)
        chk("A6", f"deep_tail_prior_{tag}", "pass" if pct <= p else ("warn" if pct <= h else "fail"), round(pct, 2),
            b.prior_rule, "%", f"{int(b.deeper_than_prior)} of {int(b.located)} located", str(TAB / "n1a_physical_bounds.csv"))
    chk("A6", "network_1d_baseline", "not_applicable", "", "", "", "a 1D arm needs new grids (forbidden in N1a); the "
        "D-B157 arms scored the network 1D", "D-B157")
    for sname in ("nootka", "blanco"):
        f = SCR / "static" / sname / "static.json"
        if f.exists():
            j = json.loads(f.read_text())
            chk("A7", f"static_converged_{sname}", "pass" if j.get("converged") else "warn", j["iterations"],
                "max |dT| < 0.01 s (n >= 10) within 15 iterations", "iterations", json.dumps(j)[:300], str(f))
        for sd in sorted((SCR / "ssst").glob(f"{sname}*")):
            f = sd / "ssst.json"
            if f.exists():
                j = json.loads(f.read_text())
                chk("A7", f"ssst_converged_{sd.name}", "pass" if j.get("converged") else "warn", j["passes"],
                    "max |pick-mean increment| < 0.01 s (n >= 10) within 10 passes", "passes",
                    json.dumps({k: v for k, v in j.items() if k != "final_increment"})[:400], str(f))
    P = pd.read_csv(TAB / "n1a_paired.csv")
    for sname in ("nootka", "blanco"):
        for arm in ("static", "ssst", "ssst_obsS4"):
            g = P[(P.set == sname) & (P.arm == arm) & (P.versus == "it0") & (P.group == "all events") & (P.dist_class == "all")]
            if len(g) < 2:
                continue
            m = g.sort_values("it").median_dz_km.values
            d = np.diff(np.r_[0.0, m])
            one_way = bool(np.all(d[:2] > 0) or np.all(d[:2] < 0)) if len(d) >= 2 else False
            chk("A7", f"depth_drift_{sname}_{arm}", "warn" if one_way else "pass", round(float(m[-1]), 3),
                "no one-way drift over the first two passes", "km (median dz final vs it0)",
                "per-pass medians " + ", ".join(f"{x:.2f}" for x in m), str(TAB / "n1a_paired.csv"))
    nf = C[C.verdict.str.startswith("FAIL")]
    chk("A8", "chain_scorecard", "fail" if len(nf) else "pass", int(len(nf)), "references within the priors' hard windows",
        "rows FAIL", "rows FAIL (all distance classes, all steps): " + "; ".join(sorted(set(nf.step + " / " + nf.reference)))[:600],
        str(OUT / "checks" / "chain_scorecard.csv"))
    dr = OUT / "depth_reliability.csv"
    if dr.exists():
        D = pd.read_csv(dr)
        for _, r in D.iterrows():
            chk("A9", f"depth_reliability_{r.unit}_{r.arm}", "fail", r.verdict, "depth-reliability skill", "",
                f"model-controlled share {r.share_model_controlled}; jackknife median |dz| {r.jackknife_median_abs_dz_km}; "
                f"station-trend rho {r.station_trend_rho}", str(dr))
    chk("A11", "label", "pass", "candidate diagnosis", "never accepted by the builder (E5)", "", "hand to the study lead",
        str(OUT / "checks.json"))
    BC = pd.DataFrame(rows)
    BC.to_csv(OUT / "checks" / "build_checks.csv", index=False)
    tot, parts = cost()
    json_dump(dict(label="candidate diagnosis (N1a; not a catalog version)", written=NOW,
                   summary=BC.status.value_counts().to_dict(),
                   blocking_failed=[r.check_id for _, r in BC.iterrows() if r.status == "fail" and
                                    r.check_id.startswith(("arm0", "no_new_grids", "rows_accounted"))],
                   core_h_upper=round(tot, 2), core_h_parts={k: round(v, 3) for k, v in sorted(parts.items())},
                   checks=rows), OUT / "checks.json")
    head = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(Path(__file__).parent), "status", "--porcelain", "."], capture_output=True,
                           text=True).stdout.strip()
    nv = subprocess.run([str(NLL)], capture_output=True, text=True)
    ver = [l for l in (nv.stdout + nv.stderr).splitlines() if "NLLoc" in l or "ersion" in l][:3]
    import numpy, pandas, sys
    json_dump(dict(label="candidate diagnosis", written=NOW,
                   locator=dict(path=str(NLL), sha256=sha256(NLL), version_lines=ver,
                                loc2ssst=str(LOC2SSST), loc2ssst_sha256=sha256(LOC2SSST),
                                recipe="production v6.3 it0 controls per tile (EDT_OT_WT, LOCGAU 0.2 0.0, oct-tree, "
                                       "LOCTOPO_SURFACE floor); SSST = production cmd_lss/cmd_nll (b4_v6_reloc.py)"),
                   grids=dict(fine=str(FINE), wide=str(WIDE), manifest=str(GRID_MD5), manifest_md5=md5(GRID_MD5),
                              grid_check=str(PROD / "grids_time_v6_v0.5.2.check.json"),
                              forward_check="none written by N1a (N1a-D1, no new forward code allowed); external F1 (EL-123) and "
                                            "W2 verifier B: the grids fail G6 at the OBS (N1a-D6)"),
                   velocity_model=dict(path=str(MODEL), md5=md5(MODEL), sha256=sha256(MODEL), version="v0.5.2 (D-B165)"),
                   floor=dict(path=str(FLOOR), md5=md5(FLOOR), sha256=sha256(FLOOR)),
                   production_catalog=dict(path=str(CAT63), md5=md5(CAT63)),
                   inputs={str(p): sha256(p) for p in [SCR / "event_sets.csv", SCR / "ref_pairs.csv", SCR / "ref_sp.csv"]},
                   code=dict(dir=str(Path(__file__).parent), commit=head, dirty=bool(dirty)),
                   python=sys.version.split()[0], numpy=numpy.__version__, pandas=pandas.__version__,
                   privacy="private-unpublished (v6.3 picks associated by I. McBrearty, unpublished)"),
              OUT / "manifest.json")
    log(f"record: {len(BC)} checks {BC.status.value_counts().to_dict()}, scorecard {len(C)} rows, stage counts {len(SC)} rows, "
        f"cost {tot:.1f} core-h (upper)")


if __name__ == "__main__":
    main()
