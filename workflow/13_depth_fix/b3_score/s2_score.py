"""S2 scorer (depth-fix study, RULES_S1 with deviations DEV-001 to DEV-007): row C-250 vs V at Blanco.

DRAFT/TEST RUN: the region config cascadia.yaml is not signed off (signed_off: null); nothing scored here is a product.
PRIVATE: v6.3 picks and association are a collaborator's unpublished work; per-event tables go to the private folder
only, the run folder gets aggregates. Code only: no path, pick or count is written in this file; paths are arguments.

What it does, in the registered order (RULES_S1 sections 3-5, DEV-004, DEV-007):
 0. checks: RULES_S1 sha256, s1_measures.py sha256 (imported unchanged), frozen inputs (A1), v6.3 values against the
    catalog file as I1 read it (depth = true depth bsl, sig_z), C-250 depth datum.
 1. judges: Lange (reading 1 bsl, reading 2 bsf) against near-OBS S-P (Kuna and Ren columns, unambiguous events) and
    against Ren (bsf -> bsl), median difference with a paired block-bootstrap interval, on the chain events (scored
    universe, DEV-004) and on every inverted S-P event of the I1 relocation set (section 3 event set).
 2. row C-250 vs V on the chain events located in V and in C-250; not-located counts with reasons; V beside them.
 3. P1-P5 per reading (PQ50 (a)/(b) x Lange reading 1/2), 25 km cells of the v6.3 epicentre, paired block bootstrap,
    2,000 resamples, seeds 20261211-13, a direction only when the three seeds agree, computable with >= 20 pairs and
    n_eff >= 10 (n_eff from seismo_agents.stats block-n, the code of `seismo stats block-n --length-km 25`).
 4. decision table per reading (s1_measures.tile_verdict), row word (reading 1: (a) and (b); bsf printed beside).
 5. strata (counts only under 20 pairs), it0 beside (no word).
No Bayesian (B) depth is read (DEV-005, DEV-007).

Usage: python -I s2_score.py <run S1 dir> <private dir> --inputs <I1 blanco dir> --r1b <R1b event dir>
       --catalog <v6.3 catalog csv> --seismo <seismo launcher> --plugin-lib <seismo-agents lib> --surface-dir <dir of b4_surface.py>
"""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

n_eff_blocks = to_km = SURF = None     # bound in main() from --plugin-lib and --surface-dir
SEISMO = None
RULES_SHA = "62c8c86a76dc15767fe8f4ff2a69a84aa3eefc437771c84503b4050fde5f1241"
MEAS_SHA16 = "aa180810598c700b"
FROZEN = {"references_matched_PRIVATE.csv": "3d1f79a2e0275623", "references_pairs_long_PRIVATE.csv": "72ab696380d22d14",
          "relocation_set_PRIVATE.csv": "b76737ab41239b0a", "sp_nearest_obs_PRIVATE.csv": "803938ca6815245b"}
BLOCK_KM = 25.0
BSF_BOUND = 16.0           # CP-BL-2: share deeper than 16 km below the seafloor (pass 5 %, hard 10 %)
WIDTH_Z = 1.645
BB200_DEAD = pd.Timestamp("2013-09-01T00:00:00Z")


def sha(path, n=64):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


def load_measures(run):
    p = run / "power" / "s1_measures.py"
    h = sha(p, 16)
    if h != MEAS_SHA16:
        raise SystemExit(f"s1_measures.py sha256 {h} != {MEAS_SHA16}: stop")
    spec = importlib.util.spec_from_file_location("s1_measures", p)
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    return M


# ------------------------------------------------------------------ wrappers (no change to the registered functions)
def boot_median(v, blocks, seed, n_boot):
    """Signed median with a paired block-bootstrap interval (same resampling scheme as s1_measures)."""
    v = np.asarray(v, float)
    ub, inv = np.unique(np.asarray(blocks), return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(ub))]
    rng = np.random.default_rng(seed)
    stat = np.empty(n_boot)
    for i in range(n_boot):
        stat[i] = np.median(v[np.concatenate([members[k] for k in rng.integers(0, len(ub), size=len(ub))])])
    lo, hi = np.percentile(stat, [2.5, 97.5])
    return float(np.median(v)), float(lo), float(hi)


def mad(v):
    v = np.asarray(v, float)
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) else np.nan


def neff(lat, lon):
    if len(lat) == 0:
        return 0
    x, y = to_km(np.asarray(lon, float), np.asarray(lat, float), "deg")
    return int(n_eff_blocks(x, y, BLOCK_KM)["n_eff"])


def neff_cli(lat, lon, tmp):
    pd.DataFrame(dict(lat=lat, lon=lon)).to_csv(tmp, index=False)
    r = subprocess.run([SEISMO, "stats", "block-n", str(tmp), "--x", "lon", "--y", "lat", "--length-km", "25"],
                       capture_output=True, text=True)
    return json.loads(r.stdout)


def seed_cols(res, pre):
    out = {}
    for s, r in zip(("s1", "s2", "s3"), res):
        out[f"{pre}lo_{s}"], out[f"{pre}hi_{s}"] = r[1], r[2]
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_s1")
    ap.add_argument("private")
    for k in ("--inputs", "--r1b", "--catalog", "--seismo", "--plugin-lib", "--surface-dir"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    global n_eff_blocks, to_km, SURF, SEISMO
    sys.path.insert(0, a.plugin_lib)
    sys.path.insert(0, a.surface_dir)
    from seismo_agents.stats import n_eff_blocks, to_km
    import b4_surface as SURF
    SEISMO = a.seismo
    INP, R1B, CAT = Path(a.inputs), Path(a.r1b), Path(a.catalog)
    run, prv = Path(a.run_s1), Path(a.private)
    res_dir = run / "results"
    res_dir.mkdir(exist_ok=True)
    checks = []

    # ---------------- 0. checks
    h = sha(run / "RULES_S1.md")
    checks.append(dict(check="RULES_S1 sha256", expected=RULES_SHA[:16], found=h[:16], ok=h == RULES_SHA))
    if h != RULES_SHA:
        raise SystemExit("RULES_S1.md sha256 differs: stop")
    M = load_measures(run)
    checks.append(dict(check="s1_measures sha256", expected=MEAS_SHA16, found=MEAS_SHA16, ok=True))
    for f, e in FROZEN.items():
        g = sha(INP / f, 16)
        checks.append(dict(check=f"A1 {f}", expected=e, found=g, ok=g == e))
        if g != e:
            raise SystemExit(f"frozen input {f} changed: stop")
    assert M.SEEDS == (20261211, 20261212, 20261213) and M.N_BOOT == 2000 and M.MIN_PAIRS == 20 and M.MIN_BLOCKS == 10

    ev = pd.read_csv(INP / "dataset_500_le250km_PRIVATE_events.csv")
    m = pd.read_csv(INP / "references_matched_PRIVATE.csv", low_memory=False)
    pl = pd.read_csv(INP / "references_pairs_long_PRIVATE.csv", low_memory=False)
    C = pd.read_csv(R1B / "c250_terms_PRIVATE.csv")
    C0 = pd.read_csv(R1B / "c250_it0_PRIVATE.csv")
    spd = pd.read_csv(prv / "sp_depths_v63epi_PRIVATE.csv")
    assert set(C.ID) == set(ev.ID) and set(C0.ID) == set(ev.ID)
    assert (C.depth_datum == "sea_level").all() and (C0.depth_datum == "sea_level").all()
    assert np.allclose(C.depth_km[C.status == "LOCATED"], C.raw_depth_km[C.status == "LOCATED"])   # no clamp
    checks.append(dict(check="C-250 and it0 depth_datum sea_level; depth_km == raw NLLoc z", expected="yes", found="yes", ok=True))

    # v6.3 values against the catalog as I1 read it (nll3d rows, depth = true depth bsl, sig_z)
    cat = pd.read_csv(CAT, usecols=["ID", "time", "lat", "lon", "depth", "sig_z", "surface_km", "loc_source"], low_memory=False)
    cat = cat[cat.ID.isin(ev.ID)].set_index("ID")
    mm = m[m.ID.isin(ev.ID)].set_index("ID").loc[ev.ID]
    ok_cat = (np.allclose(cat.loc[ev.ID, "depth"].values, mm.v63_depth_bsl.values)
              and np.allclose(cat.loc[ev.ID, "sig_z"].values, mm.v63_sig_z.values)
              and (cat.loc[ev.ID, "loc_source"].astype(str) == "nll3d").all())
    checks.append(dict(check="v6.3 depth and sig_z of the chain events equal catalog_b4_v6.3.csv (nll3d)", expected="yes",
                       found="yes" if ok_cat else "no", ok=bool(ok_cat)))
    if not ok_cat:
        raise SystemExit("v6.3 values differ from the catalog: stop")

    # ---------------- per-event table (chain events)
    T = pd.DataFrame(index=ev.ID)
    T["v_lat"], T["v_lon"] = mm.v63_lat.values, mm.v63_lon.values
    T["v_time"] = pd.to_datetime(mm.v63_time.values, utc=True, format="mixed")
    T["zV"], T["sV"] = mm.v63_depth_bsl.values, mm.v63_sig_z.values
    Ci, C0i = C.set_index("ID").loc[ev.ID], C0.set_index("ID").loc[ev.ID]
    for nm, D in (("C", Ci), ("I", C0i)):
        T[f"st{nm}"] = D.status.values
        T[f"reason{nm}"] = D.reason.values
        T[f"z{nm}"] = np.where(D.status.values == "LOCATED", D.depth_km.values, np.nan)
        T[f"s{nm}"] = np.where(D.status.values == "LOCATED", D.sig_z_km.values, np.nan)
        T[f"lat{nm}"], T[f"lon{nm}"] = D.lat.values, D.lon.values
    # merged surface (D-B068, b4_surface) at each arm's epicentre; seafloor depth km bsl = -elevation
    T["sfV"] = -SURF.surface_m(T.v_lon.values, T.v_lat.values) / 1000.0
    for nm in ("C", "I"):
        ok = np.isfinite(T[f"z{nm}"].values)
        sf = np.full(len(T), np.nan)
        sf[ok] = -SURF.surface_m(T[f"lon{nm}"].values[ok], T[f"lat{nm}"].values[ok]) / 1000.0
        T[f"sf{nm}"] = sf
    T["bb200_dead"] = T.v_time >= BB200_DEAD
    assert (T.bb200_dead.values == mm.bb200_vertical_dead.astype(bool).values).all()
    T["nobs_km"] = mm.nearest_obs_picked_km.values
    T["nobs_class"] = pd.cut(T.nobs_km, [-np.inf, 15, 30, np.inf], labels=["<=15 km", "15-30 km", ">30 km"]).astype(str)
    # 25 km cells of the v6.3 epicentre, one grid fixed on the chain events (same cells for every arm and measure)
    x, y = to_km(T.v_lon.values, T.v_lat.values, "deg")
    T["block"] = [f"{i}_{j}" for i, j in zip(np.floor((x - x.min()) / BLOCK_KM).astype(int),
                                             np.floor((y - y.min()) / BLOCK_KM).astype(int))]
    # Lange: reading 1 bsl as published; reading 2 bsf -> bsl by adding the water depth at the reference epicentre
    # (ETOPO/earth_relief elevation as I1 converts Ren); PQ50 (b) flags per reading
    T["zL1"] = mm.lange_z_pub.values
    assert np.allclose(mm.lange_z_pub.dropna(), mm.lange_z_bsl_reading.dropna())
    water = -np.minimum(mm.lange_elev_er30_km.values, 0.0)
    T["zL2"] = mm.lange_z_pub.values + water
    T["L_water_er30"] = water
    T["L_water_merged"] = -np.minimum(mm.lange_surf_merged_km.values, 0.0)
    T["L_ez"] = mm.lange_ez.values
    T["L_flag_ez"] = T.L_ez > 5
    T["L_flag_above1"] = T.zL1 < -mm.lange_surf_merged_km.values
    T["L_flag_above2"] = T.zL2 < -mm.lange_surf_merged_km.values
    plL = pl[(pl.ref == "Lange 2026 abs") & pl.ID.isin(ev.ID)].set_index("ID")
    assert (plL.flag_above_surface_merged.reindex(T.index).eq(True).values == T.L_flag_above1.values).all()
    assert (plL.flag_ez_gt_5km.reindex(T.index).eq(True).values == T.L_flag_ez.values).all()
    T["zR"] = mm.ren_z_bsl_reading.values           # Ren reading 1: bsf (stated, S1b) converted to bsl as I1 did
    T["R_ez"] = mm.ren_ez.values
    # S-P (Kuna verdict, Ren reported)
    sp = spd.set_index("ID")
    for col in ("kuna", "ren"):
        for k in ("unamb", "deep", "shallow"):
            T[f"sp_{col}_{k}"] = sp[f"{col}_z_bsl_{k}"].reindex(T.index).values
        T[f"sp_{col}_n"] = sp[f"{col}_n_roots"].reindex(T.index).values
    T["sp_obs"] = sp.obs.reindex(T.index).values
    T.to_csv(prv / "s2_events_PRIVATE.csv")

    # ---------------- 2. sets and counts
    S = T[np.isfinite(T.zV) & np.isfinite(T.zC)]
    S0 = T[np.isfinite(T.zV) & np.isfinite(T.zI)]
    counts = []

    def cnt(what, n, note=""):
        counts.append(dict(item=what, n=int(n), note=note))
    cnt("chain events (DEV-004 universe)", len(T))
    cnt("not located in V", (~np.isfinite(T.zV)).sum())
    for nm, lab in (("C", "C-250"), ("I", "it0")):
        st = T[f"st{nm}"]
        cnt(f"{lab} LOCATED", (st == "LOCATED").sum())
        cnt(f"{lab} REJECTED (ML hypocentre on the v6.3 tile-box boundary, R1b-D3)", (st == "REJECTED").sum(),
            json.dumps(T[st == "REJECTED"][f"reason{nm}"].str.extract(r"boundary (\d+)")[0].value_counts().to_dict()))
        cnt(f"{lab} SKIPPED (fewer than 5 arrivals within 250 km)", (st == "SKIPPED_FEW_ARRIVALS").sum())
    cnt("scored set: located in V and C-250", len(S))
    cnt("it0 beside: located in V and it0", len(S0))
    for lab, D in (("scored set", S), ("chain", T)):
        cnt(f"{lab}: Lange pairs (a)", np.isfinite(D.zL1).sum())
        cnt(f"{lab}: Lange PQ50 flag ez > 5 km", D.L_flag_ez.sum())
        cnt(f"{lab}: Lange PQ50 flag above merged surface, reading 1", D.L_flag_above1.sum())
        cnt(f"{lab}: Lange PQ50 flag above merged surface, reading 2", D.L_flag_above2.sum())
        cnt(f"{lab}: Lange pairs (b) reading 1", (np.isfinite(D.zL1) & ~D.L_flag_ez & ~D.L_flag_above1).sum())
        cnt(f"{lab}: Lange pairs (b) reading 2", (np.isfinite(D.zL2) & ~D.L_flag_ez & ~D.L_flag_above2).sum())
        cnt(f"{lab}: Ren pairs", np.isfinite(D.zR).sum())
        cnt(f"{lab}: near-OBS S-P events (OBS with P and S within 5 km of the v6.3 epicentre)", D.sp_kuna_n.notna().sum())
        for col in ("kuna", "ren"):
            n = D[f"sp_{col}_n"]
            cnt(f"{lab}: S-P {col} column, 1 root (unambiguous)", (n == 1).sum())
            cnt(f"{lab}: S-P {col} column, 2+ roots (ambiguous)", (n >= 2).sum())
            cnt(f"{lab}: S-P {col} column, 0 roots", (n == 0).sum())
        cnt(f"{lab}: S-P OBS (Kuna unambiguous)", D[D.sp_kuna_n == 1].sp_obs.nunique())
    nl = T[T.stC != "LOCATED"]
    cnt("C-250 not located: Lange pairs among them", np.isfinite(nl.zL1).sum())
    cnt("C-250 not located: S-P events among them", nl.sp_kuna_n.notna().sum())
    cnt("C-250 not located: BB200 vertical dead", nl.bb200_dead.sum())

    # ---------------- measures
    rows = []

    def base(row_id, reading, measure, role, n, ne, **kw):
        d = dict(row=row_id, reading=reading, measure=measure, role=role, n_pairs=int(n), n_eff=int(ne),
                 computable=bool(M.computable(n, ne)))
        d.update(kw)
        return d

    def measures(X, Y, D, ref_col, reading, row_id, flag_cols, word=True):
        """P1-P3 on Lange pairs of D (with reading ref_col), P4 on S-P, P5 on D. X, Y: arm letters in T columns."""
        out = {}
        L = D[np.isfinite(D[ref_col])]
        for f in flag_cols:
            L = L[~L[f].astype(bool)]
        zx, zy, zr = L[f"z{X}"].values, L[f"z{Y}"].values, L[ref_col].values
        e = M.event_threshold(L[f"s{X}"].values, L[f"s{Y}"].values)
        ne = neff(L.v_lat.values, L.v_lon.values)
        # P1
        r = base(row_id, reading, "P1 Lange closer minus farther", "verdict", len(L), ne)
        c, f = M.closer_farther(zx, zy, zr, e)
        r.update(share_closer=float(c.mean()) if len(L) else np.nan, share_farther=float(f.mean()) if len(L) else np.nan,
                 n_closer=int(c.sum()), n_farther=int(f.sum()), n_blocks_boot=int(L.block.nunique()))
        if r["computable"]:
            pt, dr, res = M.p1_direction(zx, zy, zr, e, L.block.values)
            r.update(point=pt, direction=dr, **seed_cols(res, ""))
        else:
            r.update(point=float(c.mean() - f.mean()) if len(L) else np.nan, direction="not computable")
        rows.append(r)
        out["P1"] = r
        # P2
        r = base(row_id, reading, "P2 Lange median offset (z - z_Lange)", "check", len(L), ne)
        offx, offy = zx - zr, zy - zr
        r.update(median_X=float(np.median(offx)) if len(L) else np.nan, mad_X=mad(offx),
                 median_Y=float(np.median(offy)) if len(L) else np.nan, mad_Y=mad(offy),
                 median_e=float(np.median(e)) if len(L) else np.nan, n_blocks_boot=int(L.block.nunique()))
        if r["computable"]:
            pt, dr, res = M.median_direction(offx, offy, e, L.block.values)
            r.update(point=pt, direction=dr, **seed_cols(res, ""))
            for arm, v in (("X", offx), ("Y", offy)):
                bm = [boot_median(v, L.block.values, s, M.N_BOOT) for s in M.SEEDS]
                r.update({f"median_{arm}_lo_s1": bm[0][1], f"median_{arm}_hi_s1": bm[0][2],
                          f"median_{arm}_lo_minmax": min(b[1] for b in bm), f"median_{arm}_hi_minmax": max(b[2] for b in bm)})
        else:
            r.update(point=abs(np.median(offy)) - abs(np.median(offx)) if len(L) else np.nan, direction="not computable")
        rows.append(r)
        out["P2"] = r
        # P2 beside: Ren (reported)
        Rn = D[np.isfinite(D.zR)]
        ner = neff(Rn.v_lat.values, Rn.v_lon.values)
        r = base(row_id, reading, "P2 beside: Ren median offset (z - z_Ren, Ren bsf -> bsl)", "reported", len(Rn), ner)
        ox, oy = Rn[f"z{X}"].values - Rn.zR.values, Rn[f"z{Y}"].values - Rn.zR.values
        r.update(median_X=float(np.median(ox)) if len(Rn) else np.nan, mad_X=mad(ox),
                 median_Y=float(np.median(oy)) if len(Rn) else np.nan, mad_Y=mad(oy),
                 point=abs(np.median(oy)) - abs(np.median(ox)) if len(Rn) else np.nan, direction="reported")
        rows.append(r)
        # P3 (reported)
        r = base(row_id, reading, "P3 Lange inside the arm's width (z +/- 1.645 sigma z)", "reported", len(L), ne)
        ix = (np.abs(zr - zx) <= WIDTH_Z * L[f"s{X}"].values).astype(float)
        iy = (np.abs(zr - zy) <= WIDTH_Z * L[f"s{Y}"].values).astype(float)
        r.update(share_X=float(ix.mean()) if len(L) else np.nan, share_Y=float(iy.mean()) if len(L) else np.nan)
        if r["computable"]:
            res = [M.boot_mean_diff(ix, iy, L.block.values, s) for s in M.SEEDS]
            r.update(point=res[0][0], direction="reported", **seed_cols(res, ""))
        else:
            r.update(point=float(ix.mean() - iy.mean()) if len(L) else np.nan, direction="reported")
        rows.append(r)
        # P4 (S-P, Kuna unambiguous; verdict) and reported variants
        for lab, col, role in (("P4 S-P Kuna unambiguous closer minus farther", "sp_kuna_unamb", "verdict"),
                               ("P4 reported: S-P Ren column unambiguous", "sp_ren_unamb", "reported"),
                               ("P4 reported: S-P Kuna ambiguous, deep root", "sp_kuna_deep_amb", "reported"),
                               ("P4 reported: S-P Kuna ambiguous, shallowest root", "sp_kuna_shallow_amb", "reported")):
            if col.endswith("_amb"):
                base_col = col.replace("_amb", "")
                P = D[(D.sp_kuna_n >= 2) & np.isfinite(D[base_col])]
                zref = P[base_col].values
            else:
                P = D[np.isfinite(D[col])]
                zref = P[col].values
            nob = int(P.sp_obs.nunique())
            r = base(row_id, reading, lab, role, len(P), nob)
            ex = M.event_threshold(P[f"s{X}"].values, P[f"s{Y}"].values)
            c, f = M.closer_farther(P[f"z{X}"].values, P[f"z{Y}"].values, zref, ex)
            r.update(n_closer=int(c.sum()), n_farther=int(f.sum()),
                     share_closer=float(c.mean()) if len(P) else np.nan, share_farther=float(f.mean()) if len(P) else np.nan,
                     median_X=float(np.median(P[f"z{X}"].values - zref)) if len(P) else np.nan,
                     median_Y=float(np.median(P[f"z{Y}"].values - zref)) if len(P) else np.nan,
                     point=float(c.mean() - f.mean()) if len(P) else np.nan, n_blocks_boot=nob)
            if role == "verdict" and r["computable"]:
                pt, dr, res = M.p1_direction(P[f"z{X}"].values, P[f"z{Y}"].values, zref, ex, P.sp_obs.values)
                r.update(point=pt, direction=dr, **seed_cols(res, ""))
            else:
                r["direction"] = "not computable" if role == "verdict" else "reported"
            rows.append(r)
            if role == "verdict":
                out["P4"] = r
        # P5 (check) on the set D
        ne5 = neff(D.v_lat.values, D.v_lon.values)
        r = base(row_id, reading, "P5 share deeper than 16 km below the merged seafloor (arm epicentre)", "check", len(D), ne5)
        bx = D[f"z{X}"].values - D[f"sf{X}"].values
        by = D[f"z{Y}"].values - D[f"sf{Y}"].values
        fx, fy = (bx > BSF_BOUND).astype(float), (by > BSF_BOUND).astype(float)
        r.update(share_X=float(fx.mean()), share_Y=float(fy.mean()), n_X=int(fx.sum()), n_Y=int(fy.sum()),
                 above_surface_X=int((bx < 0).sum()), above_surface_Y=int((by < 0).sum()),
                 n_blocks_boot=int(D.block.nunique()))
        if r["computable"]:
            pt, dr, res = M.share_direction(fx, fy, D.block.values)
            r.update(point=pt, direction=dr, **seed_cols(res, ""))
        else:
            r.update(point=float(fx.mean() - fy.mean()), direction="not computable")
        rows.append(r)
        out["P5"] = r
        return out

    readings = [("(a) reading 1 bsl", "zL1", []), ("(b) reading 1 bsl", "zL1", ["L_flag_ez", "L_flag_above1"]),
                ("(a) reading 2 bsf, reported", "zL2", []), ("(b) reading 2 bsf, reported", "zL2", ["L_flag_ez", "L_flag_above2"])]
    T["sp_kuna_deep_amb"] = T.sp_kuna_deep
    T["sp_kuna_shallow_amb"] = T.sp_kuna_shallow
    S = T[np.isfinite(T.zV) & np.isfinite(T.zC)]
    S0 = T[np.isfinite(T.zV) & np.isfinite(T.zI)]
    verdicts = []
    for rd, col, fl in readings:
        o = measures("C", "V", S, col, rd, "C-250 vs V", fl)
        vd = [o[k]["direction"] for k in ("P1", "P4") if o[k]["computable"]]
        cd = [o[k]["direction"] for k in ("P2", "P5") if o[k]["computable"]]
        word = M.tile_verdict(vd, cd)
        verdicts.append(dict(row="C-250 vs V", reading=rd, word=word,
                             P1=o["P1"]["direction"], P4=o["P4"]["direction"], P2=o["P2"]["direction"], P5=o["P5"]["direction"],
                             not_computable=";".join(k for k in ("P1", "P2", "P4", "P5") if not o[k]["computable"]),
                             above_surface_C250=o["P5"]["above_surface_X"], above_surface_V=o["P5"]["above_surface_Y"],
                             deeper_16bsf_C250=o["P5"]["n_X"], deeper_16bsf_V=o["P5"]["n_Y"], n_scored=len(S)))
        measures("I", "V", S0, col, rd, "it0 vs V (beside, no word)", fl)
    w1 = [v["word"] for v in verdicts if "reading 1" in v["reading"]]
    row_word = w1[0] if len(set(w1)) == 1 else "reference-dependent (" + "; ".join(
        f"{v['reading']}: {v['word']}" for v in verdicts if "reading 1" in v["reading"]) + ")"
    w2 = [v["word"] for v in verdicts if "reading 2" in v["reading"]]
    bsf_word = w2[0] if len(set(w2)) == 1 else "differs: " + "; ".join(
        f"{v['reading']}: {v['word']}" for v in verdicts if "reading 2" in v["reading"])
    verdicts.append(dict(row="C-250 vs V", reading="ROW WORD (reading 1, (a) and (b))", word=row_word, n_scored=len(S)))
    verdicts.append(dict(row="C-250 vs V", reading="bsf reading (reported sensitivity, DEV-001)", word=bsf_word, n_scored=len(S)))

    # V on the events not located in C-250 (single-arm values)
    for nm, lab in (("C", "C-250"),):
        N = T[np.isfinite(T.zV) & ~np.isfinite(T[f"z{nm}"])]
        bv = N.zV.values - N.sfV.values
        Ln = N[np.isfinite(N.zL1)]
        rows.append(dict(row=f"V on events not located in {lab}", reading="n/a", measure="V depth and bounds", role="reported",
                         n_pairs=len(N), n_eff=neff(N.v_lat.values, N.v_lon.values), computable=False,
                         median_Y=float(np.median(N.zV)), share_Y=float((bv > BSF_BOUND).mean()), n_Y=int((bv > BSF_BOUND).sum()),
                         above_surface_Y=int((bv < 0).sum()),
                         note=(f"REJECTED {int((N[f'st{nm}'] == 'REJECTED').sum())}, SKIPPED "
                               f"{int((N[f'st{nm}'] == 'SKIPPED_FEW_ARRIVALS').sum())}; Lange pairs {len(Ln)}; S-P events "
                               f"{int(N.sp_kuna_n.notna().sum())}; V sigma z median {np.median(N.sV):.2f} km; nearest picked "
                               f"OBS median {np.nanmedian(N.nobs_km):.1f} km")))

    # ---------------- strata (reading 1 (a); counts only under 20 pairs or n_eff < 10)
    for sname, key, vals in (("BB200 vertical", "bb200_dead", [(False, "before 2013-09-01"), (True, "dead, from 2013-09-01")]),
                             ("nearest picked OBS", "nobs_class", [(v, v) for v in ("<=15 km", "15-30 km", ">30 km")])):
        for v, lab in vals:
            D = S[S[key] == v]
            L = D[np.isfinite(D.zL1)]
            ne = neff(L.v_lat.values, L.v_lon.values)
            r = dict(row="C-250 vs V, stratum (no word)", reading=f"(a) reading 1 bsl; {sname}: {lab}",
                     measure="P1 Lange closer minus farther", role="stratum", n_pairs=len(L), n_eff=ne,
                     computable=bool(M.computable(len(L), ne)), n_scored_in_stratum=len(D))
            if r["computable"]:
                e = M.event_threshold(L.sC.values, L.sV.values)
                c, f = M.closer_farther(L.zC.values, L.zV.values, L.zL1.values, e)
                pt, _, res = M.p1_direction(L.zC.values, L.zV.values, L.zL1.values, e, L.block.values)
                r.update(point=pt, share_closer=float(c.mean()), share_farther=float(f.mean()),
                         median_X=float(np.median(L.zC - L.zL1)), median_Y=float(np.median(L.zV - L.zL1)),
                         direction="stratum: no word", **seed_cols(res, ""))
            else:
                r["direction"] = "counts only"
            rows.append(r)
            P = D[np.isfinite(D.sp_kuna_unamb)]
            rows.append(dict(row="C-250 vs V, stratum (no word)", reading=f"{sname}: {lab}",
                             measure="P4 S-P Kuna unambiguous", role="stratum", n_pairs=len(P), n_eff=int(P.sp_obs.nunique()),
                             computable=bool(M.computable(len(P), P.sp_obs.nunique())), direction="counts only",
                             n_scored_in_stratum=len(D)))

    # ---------------- 1. judges (written to s1_judges.csv; no arm involved)
    J = []
    SPall = spd.copy()
    mrel = m.set_index("ID")
    SPall["zL1"] = SPall.ID.map(mrel.lange_z_pub)
    SPall["zL2"] = SPall.zL1 + SPall.ID.map(-np.minimum(mrel.lange_elev_er30_km, 0.0))
    SPall["zR"] = SPall.ID.map(mrel.ren_z_bsl_reading)
    SPall["lat"], SPall["lon"] = SPall.ID.map(mrel.v63_lat), SPall.ID.map(mrel.v63_lon)
    REL = m[m.lange_z_pub.notna() & m.ren_z_bsl_reading.notna()].copy()
    xr, yr = to_km(REL.v63_lon.values, REL.v63_lat.values, "deg")
    REL["block"] = [f"{i}_{j}" for i, j in zip(np.floor((xr - xr.min()) / BLOCK_KM).astype(int),
                                               np.floor((yr - yr.min()) / BLOCK_KM).astype(int))]
    REL["zL1"] = REL.lange_z_pub
    REL["zL2"] = REL.lange_z_pub - np.minimum(REL.lange_elev_er30_km, 0.0)
    REL["zR"] = REL.ren_z_bsl_reading
    REL["chain"] = REL.ID.isin(ev.ID)
    for setlab, chain_only in (("chain events (DEV-004)", True), ("I1 relocation set, S-P events inverted", False)):
        for lr in ("zL1", "zL2"):
            rl = "Lange reading 1 bsl" if lr == "zL1" else "Lange reading 2 bsf (reported)"
            for col in ("kuna", "ren"):
                for kind in ("unamb", "deep", "shallow"):
                    G = SPall[SPall.chain] if chain_only else SPall
                    if kind == "unamb":
                        G = G[G[f"{col}_n_roots"] == 1]
                    else:
                        G = G[G[f"{col}_n_roots"] >= 2]
                    G = G[G[lr].notna()]
                    d = (G[lr] - G[f"{col}_z_bsl_{'shallow' if kind == 'unamb' else kind}"]).values
                    j = dict(judge_pair=f"Lange - S-P ({col} column, {'unambiguous' if kind == 'unamb' else 'ambiguous, ' + kind + ' root'})",
                             lange_reading=rl, event_set=setlab, n=len(G), n_eff=int(G.obs.nunique()), block="OBS",
                             median_km=float(np.median(d)) if len(d) else np.nan, mad_km=mad(d))
                    if len(d) >= 2 and G.obs.nunique() >= 2:
                        bm = [boot_median(d, G.obs.values, s, M.N_BOOT) for s in M.SEEDS]
                        j.update(lo_s1=bm[0][1], hi_s1=bm[0][2], lo_min=min(b[1] for b in bm), hi_max=max(b[2] for b in bm))
                    J.append(j)
            G = REL[REL.chain] if chain_only else REL
            d = (G[lr] - G.zR).values
            ne = neff(G.v63_lat.values, G.v63_lon.values)
            j = dict(judge_pair="Lange - Ren (Ren bsf -> bsl)", lange_reading=rl, event_set=setlab.replace(", S-P events inverted", ""),
                     n=len(G), n_eff=ne, block="25 km cells", median_km=float(np.median(d)) if len(d) else np.nan, mad_km=mad(d),
                     water_depth_median_km=float(np.median(-np.minimum(G.lange_elev_er30_km, 0.0))) if len(G) else np.nan)
            if len(d) >= 2 and G.block.nunique() >= 2:
                bm = [boot_median(d, G.block.values, s, M.N_BOOT) for s in M.SEEDS]
                j.update(lo_s1=bm[0][1], hi_s1=bm[0][2], lo_min=min(b[1] for b in bm), hi_max=max(b[2] for b in bm))
            J.append(j)

    # ---------------- block-n through the CLI for the two main sets (same code path as the import)
    cli = []
    S1L = S[np.isfinite(S.zL1)]
    for lab, D in (("P1 (a) Lange pairs", S1L), ("P5 scored set", S)):
        js = neff_cli(D.v_lat.values, D.v_lon.values, prv / "_blockn_tmp.csv")
        cli.append(dict(check=f"seismo stats block-n --length-km 25: {lab}", expected=neff(D.v_lat.values, D.v_lon.values),
                        found=js.get("n_eff"), ok=js.get("n_eff") == neff(D.v_lat.values, D.v_lon.values)))
    (prv / "_blockn_tmp.csv").unlink(missing_ok=True)
    checks += cli

    hdr = "# DRAFT/TEST RUN: region config not signed off (signed_off: null). Agreement with a reference, not an accepted depth.\n"
    for name, df in (("s1_measures.csv", pd.DataFrame(rows)), ("s1_verdicts.csv", pd.DataFrame(verdicts)),
                     ("s1_judges.csv", pd.DataFrame(J)), ("s2_counts.csv", pd.DataFrame(counts)),
                     ("s2_checks.csv", pd.DataFrame(checks))):
        with open(res_dir / name, "w") as fh:
            fh.write(hdr)
            df.to_csv(fh, index=False, float_format="%.4f")
    print(pd.DataFrame(verdicts).to_string())


if __name__ == "__main__":
    main()
