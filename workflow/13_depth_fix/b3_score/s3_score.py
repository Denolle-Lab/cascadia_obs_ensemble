"""S3 scorer (depth-fix study, RULES_S3 reusing RULES_S1 with DEV-001 to DEV-007): row C-250-full vs V on the full
relocation set of a tile.

DRAFT/TEST RUN: the region config cascadia.yaml is not signed off (signed_off: null); nothing scored here is a product.
PRIVATE: v6.3 picks and association are a collaborator's unpublished work; per-event tables go to the private folder
only, the run folder gets aggregates. Code only: no path, pick or count is written in this file; paths are arguments.

Registered order (RULES_S3 sections 2-5; the S2 scorer's logic at git aeb26f0e, measures from s1_measures.py imported
unchanged):
 0. checks: RULES_S3 and RULES_S1 sha256, s1_measures.py sha256, frozen I1 inputs (RULES_S1 A1), v6.3 depth and sigma z
    against the catalog file, arm depth datum (sea level, depth = raw NLLoc z), the merged-surface column of the Lange
    reference against b4_surface at the Lange epicentre.
 1. judges (no arm; RULES_S1 section 3): Lange (bsl, bsf) against near-OBS S-P (Kuna, Ren) and Ren, on the set.
 2. scored set = events located in V and C-250-full; events not located counted with the reason; V beside them.
 3. P1, P2 (Ren beside), P4 (Kuna verdict; Ren column and ambiguous roots reported), P5 per datum reading (bsl: Lange
    as filed; bsf: plus the water depth of the merged surface at the Lange epicentre) and PQ50 reading ((a) all pairs;
    (b) without ez > 5 km and without references above the merged surface in that datum reading). 25 km cells of the
    v6.3 epicentre (one grid fixed on the set); S-P blocks are the OBS; paired block bootstrap, 2,000 resamples, seeds
    20261211-13; a direction only when the three seeds agree; computable with >= 20 pairs and n_eff >= 10. Intervals
    only: no p-value is computed (D-B187). P3 is not a RULES_S3 measure and is not computed.
 4. words per datum reading (s1_measures.tile_verdict); (a) and (b) that differ give "PQ50-dependent".
 5. strata (no word): BB200 vertical dead or before; nearest picked OBS <= 15 / 15-30 / > 30 km; S2 chain events or not.
    it0 beside (no word). Physical bounds per arm: above the merged surface and beyond 16 km below the seafloor.
 6. DEV-S3-001 (RULES_S3 section 8, reported sensitivity with its own word beside the registered word): P1 and P2 again
    without the Lange pairs whose filed depth equals 3.0 km (the grid top of the published file), in both datum readings
    and both PQ50 readings; its word uses these P1 and P2 with the registered P4 and P5 of the same reading (they do not
    use Lange); (a) and (b) that differ give "PQ50-dependent". The registered words are not changed.

Usage: python -I s3_score.py <run S3 dir> <private dir> --rules-s3 F --rules-s1 F --measures F --inputs D --s3 D
       --chain-events F --catalog F --sp F --seismo F --plugin-lib D --surface-dir D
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

n_eff_blocks = to_km = SURF = None
SEISMO = None
RULES_S3_SHA = "7b3bcd3b992f8a37c31552fe6c26717feed27d4384384c3deaad6ddbad5d7141"   # with DEV-S3-001 (a760d0ae)
LANGE_GRID_TOP_KM = 3.0   # DEV-S3-001: filed Lange depths at the authors' grid top are bounds
RULES_S1_SHA = "62c8c86a76dc15767fe8f4ff2a69a84aa3eefc437771c84503b4050fde5f1241"
MEAS_SHA16 = "aa180810598c700b"
FROZEN = {"references_matched_PRIVATE.csv": "3d1f79a2e0275623", "references_pairs_long_PRIVATE.csv": "72ab696380d22d14",
          "relocation_set_PRIVATE.csv": "b76737ab41239b0a", "sp_nearest_obs_PRIVATE.csv": "803938ca6815245b"}
BLOCK_KM = 25.0
BSF_BOUND = 16.0
BB200_DEAD = pd.Timestamp("2013-09-01T00:00:00Z")
ARMS = {"C": "C-250-full", "I": "it0 (C-250-full before terms)", "V": "v6.3"}
HDR = ("# DRAFT/TEST RUN: region config not signed off (signed_off: null). Agreement with a reference, not an accepted "
       "depth. Intervals only (no p-values, D-B187).\n")


def sha(path, n=64):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


def load_measures(p):
    h = sha(p, 16)
    if h != MEAS_SHA16:
        raise SystemExit(f"s1_measures.py sha256 {h} != {MEAS_SHA16}: stop")
    spec = importlib.util.spec_from_file_location("s1_measures", p)
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    return M


def boot_median(v, blocks, seed, n_boot):
    """Signed median with a paired block-bootstrap interval (same resampling scheme as s1_measures; S2 wrapper)."""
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


def seed_cols(res):
    out = {}
    for s, r in zip(("s1", "s2", "s3"), res):
        out[f"lo_{s}"], out[f"hi_{s}"] = r[1], r[2]
    return out


def write(path, df):
    with open(path, "w") as fh:
        fh.write(HDR)
        df.to_csv(fh, index=False, float_format="%.4f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_s3")
    ap.add_argument("private")
    for k in ("--rules-s3", "--rules-s1", "--measures", "--inputs", "--s3", "--chain-events", "--catalog", "--sp",
              "--seismo", "--plugin-lib", "--surface-dir"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    global n_eff_blocks, to_km, SURF, SEISMO
    sys.path.insert(0, a.plugin_lib)
    sys.path.insert(0, a.surface_dir)
    from seismo_agents.stats import n_eff_blocks, to_km
    import b4_surface as SURF
    SEISMO = a.seismo
    INP, S3O = Path(a.inputs), Path(a.s3)
    run, prv = Path(a.run_s3), Path(a.private)
    res_dir = run / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    prv.mkdir(parents=True, exist_ok=True)
    checks = []

    # ---------------- 0. checks
    for lab, p, e in (("RULES_S3", a.rules_s3, RULES_S3_SHA), ("RULES_S1", a.rules_s1, RULES_S1_SHA)):
        h = sha(p)
        checks.append(dict(check=f"{lab} sha256", expected=e[:16], found=h[:16], ok=h == e))
        if h != e:
            raise SystemExit(f"{lab} sha256 differs: stop")
    M = load_measures(a.measures)
    checks.append(dict(check="s1_measures sha256 (imported unchanged)", expected=MEAS_SHA16, found=MEAS_SHA16, ok=True))
    for f, e in FROZEN.items():
        g = sha(INP / f, 16)
        checks.append(dict(check=f"A1 {f}", expected=e, found=g, ok=g == e))
        if g != e:
            raise SystemExit(f"frozen input {f} changed: stop")
    assert M.SEEDS == (20261211, 20261212, 20261213) and M.N_BOOT == 2000 and M.MIN_PAIRS == 20 and M.MIN_BLOCKS == 10

    m = pd.read_csv(INP / "references_matched_PRIVATE.csv", low_memory=False)
    pl = pd.read_csv(INP / "references_pairs_long_PRIVATE.csv", low_memory=False)
    chain = pd.read_csv(a.chain_events)
    C = pd.read_csv(S3O / "terms_PRIVATE.csv")
    C0 = pd.read_csv(S3O / "it0_PRIVATE.csv")
    spd = pd.read_csv(a.sp)
    ids = m.ID.values
    assert set(C.ID) == set(ids) and set(C0.ID) == set(ids) and len(C) == len(ids)
    for nm, D in (("C-250-full", C), ("it0", C0)):
        L = D.status == "LOCATED"
        ok = bool((D.depth_datum == "sea_level").all() and np.allclose(D.depth_km[L], D.raw_depth_km[L]))
        checks.append(dict(check=f"{nm}: depth_datum sea_level and depth_km == raw NLLoc z (no clamp)", expected="yes",
                           found="yes" if ok else "no", ok=ok))
        if not ok:
            raise SystemExit(f"{nm} depth datum or clamp check failed: stop")

    cat = pd.read_csv(a.catalog, usecols=["ID", "depth", "sig_z", "loc_source"], low_memory=False)
    cat = cat[cat.ID.isin(ids)].set_index("ID").loc[ids]
    mm = m.set_index("ID").loc[ids]
    dz_cat = np.abs(cat.depth.values - mm.v63_depth_bsl.values)
    ds_cat = np.abs(cat.sig_z.values - mm.v63_sig_z.values)
    ok_cat = bool(np.nanmax(dz_cat) < 1e-5 and np.nanmax(ds_cat) < 1e-5)
    checks.append(dict(check="v6.3 depth and sig_z of the set equal catalog_b4_v6.3.csv", expected="max diff < 1e-5",
                       found=f"{np.nanmax(dz_cat):.2e} / {np.nanmax(ds_cat):.2e}", ok=ok_cat))
    checks.append(dict(check="v6.3 loc_source of the set (reported)", expected="report",
                       found=json.dumps(cat.loc_source.astype(str).value_counts().to_dict()), ok=True))
    if not ok_cat:
        raise SystemExit("v6.3 values differ from the catalog: stop")

    # ---------------- per-event table (the relocation set)
    T = pd.DataFrame(index=pd.Index(ids, name="ID"))
    T["v_lat"], T["v_lon"] = mm.v63_lat.values, mm.v63_lon.values
    T["v_time"] = pd.to_datetime(mm.v63_time.values, utc=True, format="mixed")
    T["zV"], T["sV"] = mm.v63_depth_bsl.values, mm.v63_sig_z.values
    T["stV"] = np.where(np.isfinite(T.zV), "LOCATED", "NOT_LOCATED")
    Ci, C0i = C.set_index("ID").loc[ids], C0.set_index("ID").loc[ids]
    for nm, D in (("C", Ci), ("I", C0i)):
        L = D.status.values == "LOCATED"
        T[f"st{nm}"] = D.status.values
        T[f"reason{nm}"] = D.reason.values
        T[f"z{nm}"] = np.where(L, D.depth_km.values, np.nan)
        T[f"s{nm}"] = np.where(L, D.sig_z_km.values, np.nan)
        T[f"lat{nm}"], T[f"lon{nm}"] = D.lat.values, D.lon.values
        T[f"pin{nm}"] = D.floor_pinned_0p05km.astype(bool).values
        T[f"dmin{nm}"] = D.dist_min_km.values
        T[f"npk{nm}"] = D.n_picks_cut.values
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
    T["chain"] = T.index.isin(chain.ID)
    x, y = to_km(T.v_lon.values, T.v_lat.values, "deg")
    T["block"] = [f"{i}_{j}" for i, j in zip(np.floor((x - x.min()) / BLOCK_KM).astype(int),
                                             np.floor((y - y.min()) / BLOCK_KM).astype(int))]
    # Lange: bsl as filed; bsf = filed depth + water depth of the merged surface at the Lange epicentre (RULES_S3 s. 3)
    T["zL1"] = mm.lange_z_pub.values
    assert np.allclose(mm.lange_z_pub.dropna(), mm.lange_z_bsl_reading.dropna())
    Lok = mm.lange_z_pub.notna().values
    surf_L = np.full(len(T), np.nan)
    surf_L[Lok] = SURF.surface_m(mm.lange_lon.values[Lok], mm.lange_lat.values[Lok]) / 1000.0
    dsurf = np.nanmax(np.abs(surf_L[Lok] - mm.lange_surf_merged_km.values[Lok]))
    checks.append(dict(check="Lange merged-surface column equals b4_surface at the Lange epicentre (km)", expected="<= 0.001",
                       found=f"{dsurf:.2e}", ok=bool(dsurf <= 1e-3)))
    if dsurf > 1e-3:
        raise SystemExit("Lange merged-surface column differs from b4_surface: stop")
    T["L_water_merged"] = -np.minimum(mm.lange_surf_merged_km.values, 0.0)
    T["zL2"] = T.zL1 + T.L_water_merged
    T["L_water_er30"] = -np.minimum(mm.lange_elev_er30_km.values, 0.0)
    T["L_ez"] = mm.lange_ez.values
    T["L_flag_ez"] = T.L_ez > 5
    T["L_flag_above1"] = T.zL1 < -mm.lange_surf_merged_km.values
    T["L_flag_above2"] = T.zL2 < -mm.lange_surf_merged_km.values
    T["L_flag_gridtop"] = np.isclose(T.zL1.values, LANGE_GRID_TOP_KM, rtol=0.0, atol=1e-6)
    plL = pl[(pl.ref == "Lange 2026 abs") & pl.ID.isin(ids)].set_index("ID")
    ok_fl = bool((plL.flag_above_surface_merged.reindex(T.index).eq(True).values == T.L_flag_above1.values).all()
                 and (plL.flag_ez_gt_5km.reindex(T.index).eq(True).values == T.L_flag_ez.values).all())
    checks.append(dict(check="PQ50 Lange flags (bsl) equal the I1 long table", expected="yes", found="yes" if ok_fl else "no",
                       ok=ok_fl))
    if not ok_fl:
        raise SystemExit("PQ50 flags differ from I1: stop")
    T["zR"] = mm.ren_z_bsl_reading.values
    sp = spd.set_index("ID")
    for col in ("kuna", "ren"):
        for k in ("unamb", "deep", "shallow"):
            T[f"sp_{col}_{k}"] = sp[f"{col}_z_bsl_{k}"].reindex(T.index).values
        T[f"sp_{col}_n"] = sp[f"{col}_n_roots"].reindex(T.index).values
    T["sp_obs"] = sp.obs.reindex(T.index).values
    T["sp_kuna_deep_amb"] = np.where(T.sp_kuna_n >= 2, T.sp_kuna_deep, np.nan)
    T["sp_kuna_shallow_amb"] = np.where(T.sp_kuna_n >= 2, T.sp_kuna_shallow, np.nan)
    T.to_csv(prv / "s3_events_PRIVATE.csv")

    S = T[np.isfinite(T.zV) & np.isfinite(T.zC)]
    S0 = T[np.isfinite(T.zV) & np.isfinite(T.zI)]

    # ---------------- counts
    counts = []

    def cnt(what, n, note=""):
        counts.append(dict(item=what, n=n if isinstance(n, float) else int(n), note=note))
    cnt("relocation set (RULES_S3 events)", len(T))
    cnt("S2 chain events in the set", T.chain.sum())
    cnt("not located in V", (~np.isfinite(T.zV)).sum())
    for nm in ("C", "I"):
        st = T[f"st{nm}"]
        for s in sorted(st.unique()):
            note = ""
            if s == "REJECTED":
                note = json.dumps(T[st == s][f"reason{nm}"].str.extract(r"boundary (\d+)")[0].value_counts().to_dict())
            cnt(f"{ARMS[nm]}: status {s}", (st == s).sum(), note)
        cnt(f"{ARMS[nm]}: LOCATED within 0.05 km of the NLLoc floor", T[f"pin{nm}"].sum())
    cnt("scored set: located in V and C-250-full", len(S))
    cnt("it0 beside: located in V and it0", len(S0))
    for lab, D in (("scored set", S), ("relocation set", T)):
        cnt(f"{lab}: Lange pairs (a)", np.isfinite(D.zL1).sum())
        cnt(f"{lab}: Lange PQ50 flag ez > 5 km", D.L_flag_ez.sum())
        cnt(f"{lab}: Lange PQ50 flag above merged surface, bsl", D.L_flag_above1.sum())
        cnt(f"{lab}: Lange PQ50 flag above merged surface, bsf", D.L_flag_above2.sum())
        cnt(f"{lab}: Lange pairs (b) bsl", (np.isfinite(D.zL1) & ~D.L_flag_ez & ~D.L_flag_above1).sum())
        cnt(f"{lab}: Lange pairs (b) bsf", (np.isfinite(D.zL2) & ~D.L_flag_ez & ~D.L_flag_above2).sum())
        cnt(f"{lab}: Lange pairs with filed depth = 3.0 km (DEV-S3-001 grid top)", D.L_flag_gridtop.sum())
        cnt(f"{lab}: Lange pairs (a) without 3.0 km (DEV-S3-001)", (np.isfinite(D.zL1) & ~D.L_flag_gridtop).sum())
        cnt(f"{lab}: Lange pairs (b) bsl without 3.0 km (DEV-S3-001)",
            (np.isfinite(D.zL1) & ~D.L_flag_ez & ~D.L_flag_above1 & ~D.L_flag_gridtop).sum())
        cnt(f"{lab}: Lange pairs (b) bsf without 3.0 km (DEV-S3-001)",
            (np.isfinite(D.zL2) & ~D.L_flag_ez & ~D.L_flag_above2 & ~D.L_flag_gridtop).sum())
        cnt(f"{lab}: Ren pairs", np.isfinite(D.zR).sum())
        cnt(f"{lab}: near-OBS S-P events (OBS with P and S within 5 km)", D.sp_kuna_n.notna().sum())
        for col in ("kuna", "ren"):
            n = D[f"sp_{col}_n"]
            cnt(f"{lab}: S-P {col} column, 1 root (unambiguous)", (n == 1).sum())
            cnt(f"{lab}: S-P {col} column, 2+ roots (ambiguous)", (n >= 2).sum())
            cnt(f"{lab}: S-P {col} column, 0 roots", (n == 0).sum())
        cnt(f"{lab}: S-P OBS (Kuna unambiguous)", D[D.sp_kuna_n == 1].sp_obs.nunique())
    cnt("Lange bsf water depth: merged surface minus earth_relief, median abs (km)",
        float(np.nanmedian(np.abs(T.L_water_merged - T.L_water_er30)[np.isfinite(T.zL1)])))
    cnt("Lange bsf water depth: merged surface minus earth_relief, max abs (km)",
        float(np.nanmax(np.abs(T.L_water_merged - T.L_water_er30)[np.isfinite(T.zL1)])))
    nl = T[np.isfinite(T.zV) & ~np.isfinite(T.zC)]
    cnt("not located in C-250-full: Lange pairs among them", np.isfinite(nl.zL1).sum())
    cnt("not located in C-250-full: S-P events among them", nl.sp_kuna_n.notna().sum())
    cnt("not located in C-250-full: BB200 vertical dead", nl.bb200_dead.sum())
    # physical bounds per arm, on the scored set and on every located event of the arm
    for nm in ("C", "I", "V"):
        for lab, D in (("scored set", S), ("located in the arm", T[np.isfinite(T[f"z{nm}"])])):
            b = D[f"z{nm}"].values - D[f"sf{nm}"].values
            cnt(f"{ARMS[nm]}, {lab}: events", len(D))
            cnt(f"{ARMS[nm]}, {lab}: above the merged surface (computation error, kept)", (b < 0).sum())
            cnt(f"{ARMS[nm]}, {lab}: deeper than 16 km below the seafloor", (b > BSF_BOUND).sum())

    # ---------------- measures
    rows = []

    def base(row_id, reading, measure, role, n, ne, **kw):
        d = dict(row=row_id, reading=reading, measure=measure, role=role, n_pairs=int(n), n_eff=int(ne),
                 computable=bool(M.computable(n, ne)))
        d.update(kw)
        return d

    def p1(X, Y, L, ref_col, row_id, reading, role="verdict", lab="P1 Lange closer minus farther", blocks="block"):
        zx, zy, zr = L[f"z{X}"].values, L[f"z{Y}"].values, L[ref_col].values
        e = M.event_threshold(L[f"s{X}"].values, L[f"s{Y}"].values)
        ne = neff(L.v_lat.values, L.v_lon.values) if blocks == "block" else int(L[blocks].nunique())
        r = base(row_id, reading, lab, role, len(L), ne)
        c, f = M.closer_farther(zx, zy, zr, e)
        r.update(n_closer=int(c.sum()), n_farther=int(f.sum()),
                 share_closer=float(c.mean()) if len(L) else np.nan, share_farther=float(f.mean()) if len(L) else np.nan,
                 median_e=float(np.median(e)) if len(L) else np.nan, n_blocks_boot=int(L[blocks].nunique()),
                 median_X=float(np.median(zx - zr)) if len(L) else np.nan,
                 median_Y=float(np.median(zy - zr)) if len(L) else np.nan)
        if r["computable"]:
            pt, dr, res = M.p1_direction(zx, zy, zr, e, L[blocks].values)
            r.update(point=pt, direction=dr if role == "verdict" else ("no word: " + dr), **seed_cols(res))
        else:
            r.update(point=float(c.mean() - f.mean()) if len(L) else np.nan,
                     direction="not computable" if role == "verdict" else "counts only")
        return r

    def measures(X, Y, D, ref_col, reading, row_id, flag_cols, lange_only=False):
        out = {}
        L = D[np.isfinite(D[ref_col])]
        for f in flag_cols:
            L = L[~L[f].astype(bool)]
        r = p1(X, Y, L, ref_col, row_id, reading)
        rows.append(r)
        out["P1"] = r
        # P2
        zx, zy, zr = L[f"z{X}"].values, L[f"z{Y}"].values, L[ref_col].values
        e = M.event_threshold(L[f"s{X}"].values, L[f"s{Y}"].values)
        r = base(row_id, reading, "P2 Lange median offset (z - z_Lange), gain abs(med Y) - abs(med X)", "check", len(L),
                 out["P1"]["n_eff"])
        offx, offy = zx - zr, zy - zr
        r.update(median_X=float(np.median(offx)) if len(L) else np.nan, mad_X=mad(offx),
                 median_Y=float(np.median(offy)) if len(L) else np.nan, mad_Y=mad(offy),
                 median_e=float(np.median(e)) if len(L) else np.nan,
                 size_km=max(M.FLOOR_KM, float(np.median(e))) if len(L) else np.nan, n_blocks_boot=int(L.block.nunique()))
        if r["computable"]:
            pt, dr, res = M.median_direction(offx, offy, e, L.block.values)
            r.update(point=pt, direction=dr, **seed_cols(res))
            for arm, v in (("X", offx), ("Y", offy)):
                bm = [boot_median(v, L.block.values, s, M.N_BOOT) for s in M.SEEDS]
                r.update({f"median_{arm}_lo_s1": bm[0][1], f"median_{arm}_hi_s1": bm[0][2],
                          f"median_{arm}_lo_minmax": min(b[1] for b in bm), f"median_{arm}_hi_minmax": max(b[2] for b in bm)})
        else:
            r.update(point=abs(np.median(offy)) - abs(np.median(offx)) if len(L) else np.nan, direction="not computable")
        rows.append(r)
        out["P2"] = r
        if lange_only:
            return out
        # P2 beside: Ren (reported)
        Rn = D[np.isfinite(D.zR)]
        r = base(row_id, reading, "P2 beside: Ren median offset (z - z_Ren, Ren bsf -> bsl)", "reported", len(Rn),
                 neff(Rn.v_lat.values, Rn.v_lon.values))
        ox, oy = Rn[f"z{X}"].values - Rn.zR.values, Rn[f"z{Y}"].values - Rn.zR.values
        r.update(median_X=float(np.median(ox)) if len(Rn) else np.nan, mad_X=mad(ox),
                 median_Y=float(np.median(oy)) if len(Rn) else np.nan, mad_Y=mad(oy),
                 point=abs(np.median(oy)) - abs(np.median(ox)) if len(Rn) else np.nan, direction="reported")
        rows.append(r)
        # P4 (S-P, Kuna unambiguous; verdict) and reported variants; blocks are the OBS
        for lab, col, role in (("P4 S-P Kuna unambiguous closer minus farther", "sp_kuna_unamb", "verdict"),
                               ("P4 reported: S-P Ren column unambiguous", "sp_ren_unamb", "reported"),
                               ("P4 reported: S-P Kuna ambiguous, deep root", "sp_kuna_deep_amb", "reported"),
                               ("P4 reported: S-P Kuna ambiguous, shallowest root", "sp_kuna_shallow_amb", "reported")):
            P = D[np.isfinite(D[col])]
            r = p1(X, Y, P, col, row_id, reading, role=role, lab=lab, blocks="sp_obs")
            if role == "reported":
                r["direction"] = "reported"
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
            r.update(point=pt, direction=dr, **seed_cols(res))
        else:
            r.update(point=float(fx.mean() - fy.mean()), direction="not computable")
        rows.append(r)
        out["P5"] = r
        return out

    readings = [("bsl", "(a)", "zL1", []), ("bsl", "(b)", "zL1", ["L_flag_ez", "L_flag_above1"]),
                ("bsf", "(a)", "zL2", []), ("bsf", "(b)", "zL2", ["L_flag_ez", "L_flag_above2"])]
    verdicts = []
    sens = []
    for datum, pq, col, fl in readings:
        rd = f"Lange {datum}, PQ50 {pq}"
        o = measures("C", "V", S, col, rd, "C-250-full vs V", fl)
        vd = [o[k]["direction"] for k in ("P1", "P4") if o[k]["computable"]]
        cd = [o[k]["direction"] for k in ("P2", "P5") if o[k]["computable"]]
        g = measures("C", "V", S, col, rd, "C-250-full vs V, DEV-S3-001 sensitivity (Lange 3.0 km pairs excluded)",
                     fl + ["L_flag_gridtop"], lange_only=True)
        gv = [d_["direction"] for d_ in (g["P1"], o["P4"]) if d_["computable"]]
        gc = [d_["direction"] for d_ in (g["P2"], o["P5"]) if d_["computable"]]
        sens.append(dict(row="C-250-full vs V, DEV-S3-001 sensitivity (Lange 3.0 km pairs excluded; reported)",
                         datum=datum, reading=pq, word=M.tile_verdict(gv, gc), P1=g["P1"]["direction"],
                         P4=o["P4"]["direction"], P2=g["P2"]["direction"], P5=o["P5"]["direction"],
                         not_computable=";".join(k for k, d_ in (("P1", g["P1"]), ("P2", g["P2"]), ("P4", o["P4"]),
                                                                 ("P5", o["P5"])) if not d_["computable"]),
                         n_lange_pairs=g["P1"]["n_pairs"], n_scored=len(S)))
        verdicts.append(dict(row="C-250-full vs V", datum=datum, reading=pq, word=M.tile_verdict(vd, cd),
                             P1=o["P1"]["direction"], P4=o["P4"]["direction"], P2=o["P2"]["direction"],
                             P5=o["P5"]["direction"],
                             not_computable=";".join(k for k in ("P1", "P2", "P4", "P5") if not o[k]["computable"]),
                             above_surface_C=o["P5"]["above_surface_X"], above_surface_V=o["P5"]["above_surface_Y"],
                             deeper_16bsf_C=o["P5"]["n_X"], deeper_16bsf_V=o["P5"]["n_Y"], n_scored=len(S)))
        measures("I", "V", S0, col, rd, "it0 vs V (beside, no word)", fl)
    for datum in ("bsl", "bsf"):
        w = {v["reading"]: v["word"] for v in verdicts if v.get("datum") == datum and v["reading"] in ("(a)", "(b)")}
        word = w["(a)"] if w["(a)"] == w["(b)"] else f"PQ50-dependent ((a): {w['(a)']}; (b): {w['(b)']})"
        verdicts.append(dict(row="C-250-full vs V", datum=datum, reading="WORD for this datum reading", word=word,
                             n_scored=len(S)))
    verdicts += sens
    for datum in ("bsl", "bsf"):
        w = {v["reading"]: v["word"] for v in sens if v["datum"] == datum}
        word = w["(a)"] if w["(a)"] == w["(b)"] else f"PQ50-dependent ((a): {w['(a)']}; (b): {w['(b)']})"
        verdicts.append(dict(row="C-250-full vs V, DEV-S3-001 sensitivity (Lange 3.0 km pairs excluded; reported)",
                             datum=datum, reading="SENSITIVITY WORD for this datum reading (beside the registered word)",
                             word=word, n_scored=len(S)))

    # V on the events not located in C-250-full
    N_ = T[np.isfinite(T.zV) & ~np.isfinite(T.zC)]
    bv = N_.zV.values - N_.sfV.values
    st_counts = N_.stC.value_counts().to_dict()
    rows.append(dict(row="V on events not located in C-250-full", reading="n/a", measure="V depth and bounds",
                     role="reported", n_pairs=len(N_), n_eff=neff(N_.v_lat.values, N_.v_lon.values), computable=False,
                     median_Y=float(np.median(N_.zV)) if len(N_) else np.nan,
                     share_Y=float((bv > BSF_BOUND).mean()) if len(N_) else np.nan, n_Y=int((bv > BSF_BOUND).sum()),
                     above_surface_Y=int((bv < 0).sum()),
                     note=(f"status {json.dumps(st_counts)}; Lange pairs {int(np.isfinite(N_.zL1).sum())}; S-P events "
                           f"{int(N_.sp_kuna_n.notna().sum())}; V sigma z median {np.nanmedian(N_.sV):.2f} km; nearest "
                           f"picked OBS median {np.nanmedian(N_.nobs_km):.1f} km; BB200 dead {int(N_.bb200_dead.sum())}")))

    # ---------------- strata (no word): reading (a), both datum readings
    strata = (("BB200 vertical", "bb200_dead", [(False, "before 2013-09-01"), (True, "dead, from 2013-09-01")]),
              ("nearest picked OBS", "nobs_class", [(v, v) for v in ("<=15 km", "15-30 km", ">30 km")]),
              ("S2 chain events", "chain", [(True, "chain"), (False, "not chain")]))
    for sname, key, vals in strata:
        for v, lab in vals:
            D = S[S[key] == v]
            for datum, col in (("bsl", "zL1"), ("bsf", "zL2")):
                r = p1("C", "V", D[np.isfinite(D[col])], col, "C-250-full vs V, stratum (no word)",
                       f"Lange {datum}, PQ50 (a); {sname}: {lab}", role="stratum")
                r["n_scored_in_stratum"] = len(D)
                rows.append(r)
            r = p1("C", "V", D[np.isfinite(D.sp_kuna_unamb)], "sp_kuna_unamb", "C-250-full vs V, stratum (no word)",
                   f"{sname}: {lab}", role="stratum", lab="P4 S-P Kuna unambiguous closer minus farther", blocks="sp_obs")
            r["n_scored_in_stratum"] = len(D)
            rows.append(r)
            bx = D.zC.values - D.sfC.values
            by = D.zV.values - D.sfV.values
            rows.append(dict(row="C-250-full vs V, stratum (no word)", reading=f"{sname}: {lab}",
                             measure="P5 share deeper than 16 km below the merged seafloor", role="stratum",
                             n_pairs=len(D), n_eff=neff(D.v_lat.values, D.v_lon.values), computable=False,
                             share_X=float((bx > BSF_BOUND).mean()) if len(D) else np.nan,
                             share_Y=float((by > BSF_BOUND).mean()) if len(D) else np.nan,
                             n_X=int((bx > BSF_BOUND).sum()), n_Y=int((by > BSF_BOUND).sum()),
                             direction="counts only", n_scored_in_stratum=len(D)))

    # ---------------- judges (no arm), on the relocation set
    J = []
    E = T.copy()
    E["sp_obs"] = E.sp_obs.astype(object)
    for lr, rl in (("zL1", "Lange bsl"), ("zL2", "Lange bsf (merged surface)")):
        for col in ("kuna", "ren"):
            for kind in ("unamb", "deep", "shallow"):
                G = E[(E[f"sp_{col}_n"] == 1) if kind == "unamb" else (E[f"sp_{col}_n"] >= 2)]
                G = G[np.isfinite(G[lr])]
                d = (G[lr] - G[f"sp_{col}_{kind}"]).values
                j = dict(judge_pair=f"Lange - S-P ({col} column, {'unambiguous' if kind == 'unamb' else 'ambiguous, ' + kind + ' root'})",
                         lange_reading=rl, event_set="relocation set", n=len(G), n_eff=int(G.sp_obs.nunique()), block="OBS",
                         median_km=float(np.median(d)) if len(d) else np.nan, mad_km=mad(d))
                if len(d) >= 2 and G.sp_obs.nunique() >= 2:
                    bm = [boot_median(d, G.sp_obs.values, s, M.N_BOOT) for s in M.SEEDS]
                    j.update(lo_s1=bm[0][1], hi_s1=bm[0][2], lo_min=min(b[1] for b in bm), hi_max=max(b[2] for b in bm))
                J.append(j)
        G = E[np.isfinite(E[lr]) & np.isfinite(E.zR)]
        d = (G[lr] - G.zR).values
        j = dict(judge_pair="Lange - Ren (Ren bsf -> bsl)", lange_reading=rl, event_set="relocation set", n=len(G),
                 n_eff=neff(G.v_lat.values, G.v_lon.values), block="25 km cells",
                 median_km=float(np.median(d)) if len(d) else np.nan, mad_km=mad(d))
        if len(d) >= 2 and G.block.nunique() >= 2:
            bm = [boot_median(d, G.block.values, s, M.N_BOOT) for s in M.SEEDS]
            j.update(lo_s1=bm[0][1], hi_s1=bm[0][2], lo_min=min(b[1] for b in bm), hi_max=max(b[2] for b in bm))
        J.append(j)

    # ---------------- block-n through the CLI for the two main sets
    for lab, D in (("P1 (a) Lange pairs", S[np.isfinite(S.zL1)]), ("P5 scored set", S)):
        js = neff_cli(D.v_lat.values, D.v_lon.values, prv / "_blockn_tmp.csv")
        e_ = neff(D.v_lat.values, D.v_lon.values)
        checks.append(dict(check=f"seismo stats block-n --length-km 25: {lab}", expected=e_, found=js.get("n_eff"),
                           ok=js.get("n_eff") == e_))
    (prv / "_blockn_tmp.csv").unlink(missing_ok=True)

    write(res_dir / "s3_measures.csv", pd.DataFrame(rows))
    write(res_dir / "s3_verdicts.csv", pd.DataFrame(verdicts))
    write(res_dir / "s3_counts.csv", pd.DataFrame(counts))
    write(res_dir / "s3_judges.csv", pd.DataFrame(J))
    write(res_dir / "s3_checks.csv", pd.DataFrame(checks))
    print(pd.DataFrame(verdicts).to_string())


if __name__ == "__main__":
    main()
