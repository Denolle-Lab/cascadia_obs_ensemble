"""D-B209 step 1 (review R1): resolved-depth check of catalog v6.3 at Blanco against Lange 2026.

Rules: DB209/CHECK_DB209_step1.md (git cfde0107, md5 8448622d), written before any Lange depth of the population was
read. This script applies them; it changes none of them. Plan: ledger EL-324. Values and intervals only (D-B187).

Two stages, run in this order:
  label  reads the S3 Blanco events WITHOUT their Lange columns (zL1, zL2, L_*), the v6.3 hypo table, the final-pass
         NonLinLoc .hyp and .scat of each event and the station metadata of the v6.3 grids; writes
         labels_PRIVATE.csv (one row per S3 event) and labels_meta.json (its md5 and the time). Stops before writing
         labels if the .hyp hypocentre does not reproduce the catalog hypocentre through the stated relation.
  score  checks the labels md5, then reads the Lange columns, joins, computes Spearman rho of zV against the Lange
         depth and the median offset zV - zL per group (resolved, other) and reading (bsl: zL1, bsf: zL2) with a
         block bootstrap over the 43 S3 cells (2,000 resamples, seed 20261215), applies the pass rule, writes
         scores.csv, counts.csv, summary.json, manifest.json and figures F1, F2.

Inputs are read only. Final-pass files (CHECK section "Final-pass NonLinLoc files"):
  ssst_it2  v63/it2/<tile>/ or v63/it2/<tile>_cNN/ (large tiles are split in chunks), loc.*_v4_<ID>.grid0.loc.hyp
  coherence v63/coh/<tile from coh/coherence_events.csv>/e<ID>/loc.*.grid0.loc.hyp (not loc.sum)
  edge      v63/edge/*/loc.*_v4_<ID>.grid0.loc.hyp;   deep  v63/deep/*/loc.*_v4_<ID>.grid0.loc.hyp
  <ID> in PUBLIC_ID v4_<ID> is the v6.3 ID (checked: PUBLIC_ID equals v4_<ID> for every event).
Depth frames: the NonLinLoc grids are Earth-flattened; the catalog depth is the .hyp depth z' with the flattening
undone, z = Re (1 - exp(-z'/Re)), Re = 6371 km (b4_v6_catalog.py, depth_frame column). Labels 2 and 3 use the .scat
z as written (flattened frame, the literal rule); the same labels on unflattened z are written beside (suffix _true)
with no effect on the result.

Usage (pixi python; LD_LIBRARY_PATH=<pixi env>/lib):
  python db209_step1.py label
  python db209_step1.py score
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

os.umask(0o077)

RULES = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/DB209/CHECK_DB209_step1.md")
RULES_MD5 = "8448622d95fc881cbfed2d676eb08ac1"
OUT = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/DB209/step1")
S3 = Path("/wd4/mdenolle_depthfix/B3/score_s3/s3_events_PRIVATE.csv")
HYPO = Path("/wd1/mdenolle_data/catalog_v6/v6.3_staging/catalog_b4_v6.3_hypo.csv")
RUN = Path("/wd4/mdenolle_v63_v052/run/v63")
COH = RUN / "coh" / "coherence_events.csv"
# station metadata of the v6.3 travel-time grids (input of time_v6_v0.5.2/b4_time_grids_time_v6_v0.5.2.manifest.json)
STATIONS = Path("/wd1/mdenolle_data/reloc_v5/model_vpvs176/stations_GTSRCE.in")
GRID_MANIFEST = Path("/wd4/mdenolle_v63_v052/run/time_v6_v0.5.2/b4_time_grids_time_v6_v0.5.2.manifest.json")
COAST = Path("/wd1/mdenolle_data/paper_plan/swarm_share_1215/code/coast_i.txt")
AXES = Path("/home/mdenolle/wt_v4b_ds/data/paper_plan/plate_boundaries_v2/plate_axes_v2_adopted.csv")

RE = 6371.0
S_DIST_KM = 10.0          # label 1
WIDTH_KM = 4.0            # label 2
BIN_KM = 1.0              # label 3
SEP_KM = 3.0              # label 3 (a)
MASS = 0.10               # label 3 (b)
TROUGH = 0.5              # label 3 (c)
NBOOT, SEED = 2000, 20261215
SEED_CHECK = (20261216, 20261217)   # seed spread, printed beside, no effect on the pass
MIN_N_RESAMPLE = 10
MIN_RESOLVED, MIN_CELLS = 20, 5
S3_COLS_NO_LANGE = ["ID", "v_lat", "v_lon", "v_time", "zV", "nobs_km", "nobs_class", "chain", "block"]
LANGE_COLS = ["ID", "zL1", "zL2", "L_flag_gridtop"]
PASSES = {"ssst_it2", "coherence", "edge", "deep"}


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def unflatten(zf):
    return RE * (1.0 - np.exp(-np.asarray(zf, float) / RE))


def hav_km(lat1, lon1, lat2, lon2):
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * RE * np.arcsin(np.sqrt(a))


def write_csv(df, path):
    df.to_csv(path, index=False)
    os.chmod(path, 0o600)


def write_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=str))
    os.chmod(path, 0o600)


# ----------------------------------------------------------------------------------------------- stations
def read_stations():
    rows = []
    for line in STATIONS.read_text().splitlines():
        p = line.split()
        if len(p) >= 6 and p[0] == "GTSRCE" and p[2] == "LATLON":
            rows.append((p[1], float(p[3]), float(p[4]), float(p[5])))
    st = pd.DataFrame(rows, columns=["sta", "lat", "lon", "depth_km"])
    if st.sta.duplicated().any():
        raise SystemExit(f"duplicate station labels in {STATIONS}")
    return st.set_index("sta")


def lambert_xy(lat, lon):
    """NonLinLoc TRANSFORM LAMBERT of the v6.3 grids (LatOrig 45, LongOrig -125.8, parallels 41 and 49, WGS-84)."""
    from pyproj import Proj
    pr = Proj(proj="lcc", lat_0=45.0, lon_0=-125.8, lat_1=41.0, lat_2=49.0, ellps="WGS84")
    x, y = pr(np.asarray(lon), np.asarray(lat))
    return np.asarray(x) / 1000.0, np.asarray(y) / 1000.0


# ----------------------------------------------------------------------------------------------- NonLinLoc files
def find_files(ID, loc_pass, tile, coh_tile):
    """Return (list of .hyp paths found) for the event's final pass."""
    if loc_pass == "ssst_it2":
        hy = sorted((RUN / "it2").glob(f"{tile}/loc.*_v4_{ID}.grid0.loc.hyp"))
        hy += sorted((RUN / "it2").glob(f"{tile}_c[0-9][0-9]/loc.*_v4_{ID}.grid0.loc.hyp"))
    elif loc_pass == "coherence":
        d = RUN / "coh" / str(coh_tile) / f"e{ID}"
        hy = sorted(p for p in d.glob("loc.*.grid0.loc.hyp") if not p.name.startswith("loc.sum."))
    elif loc_pass in ("edge", "deep"):
        hy = sorted((RUN / loc_pass).glob(f"*/loc.*_v4_{ID}.grid0.loc.hyp"))
    else:
        hy = []
    return hy


def parse_hyp(path):
    out = dict(status=None, public_id=None, hyp_lat=np.nan, hyp_lon=np.nan, hyp_depth=np.nan, hyp_z=np.nan,
               exp_z=np.nan, phases=[])
    inph = False
    for line in Path(path).read_text().splitlines():
        if line.startswith("NLLOC "):
            q = line.split('"')
            out["status"] = q[3] if len(q) > 3 else None
        elif line.startswith("PUBLIC_ID"):
            out["public_id"] = line.split()[1]
        elif line.startswith("HYPOCENTER"):
            p = line.split()
            out["hyp_z"] = float(p[p.index("z") + 1])
        elif line.startswith("GEOGRAPHIC"):
            p = line.split()
            out["hyp_lat"] = float(p[p.index("Lat") + 1])
            out["hyp_lon"] = float(p[p.index("Long") + 1])
            out["hyp_depth"] = float(p[p.index("Depth") + 1])
        elif line.startswith("STATISTICS"):
            p = line.split()
            out["exp_z"] = float(p[p.index("Z") + 1])
        elif line.startswith("PHASE "):
            inph = True
        elif line.startswith("END_PHASE"):
            inph = False
        elif inph and ">" in line:
            left, right = line.split(">", 1)
            a, b = left.split(), right.split()
            out["phases"].append(dict(sta=a[0], pha=a[4], weight=float(b[2]), sx=float(b[3]), sy=float(b[4]),
                                      sz=float(b[5]), sdist=float(b[6])))
    return out


def read_scat(path):
    b = Path(path).read_bytes()
    n = int(np.frombuffer(b[:4], "<i4")[0])
    size_ok = len(b) == 16 + 16 * n
    if n <= 0 or len(b) < 16 + 16 * n:
        return n, size_ok, None
    a = np.frombuffer(b[16:16 + 16 * n], "<f4").reshape(n, 4)
    return n, size_ok, a


# ----------------------------------------------------------------------------------------------- labels
def second_minimum(z):
    """Label-3 rule on 1 km bins from floor(min z) to ceil(max z). Returns dict of details."""
    lo, hi = np.floor(z.min()), np.ceil(z.max())
    if hi <= lo:
        hi = lo + BIN_KM
    edges = np.arange(lo, hi + BIN_KM / 2, BIN_KM)
    cnt, _ = np.histogram(z, bins=edges)
    cen = 0.5 * (edges[:-1] + edges[1:])
    n = cnt.sum()
    m = int(np.argmax(cnt))                       # first maximum = shallowest when tied
    pad = np.concatenate([[0], cnt, [0]])         # bins outside the range hold no sample
    best = None
    nq = 0
    for j in range(len(cnt)):
        if j == m:
            continue
        cj = cnt[j]
        if not (cj >= pad[j] and cj >= pad[j + 2]):          # local maximum (neighbours j-1, j+1)
            continue
        if abs(cen[j] - cen[m]) < SEP_KM:                     # (a)
            continue
        mass = (pad[j] + cj + pad[j + 2]) / n                 # (b) bins j-1, j, j+1
        if mass < MASS:
            continue
        between = cnt[min(j, m) + 1:max(j, m)]
        if len(between) == 0 or between.min() > TROUGH * cj:  # (c)
            continue
        nq += 1
        if best is None or cj > best[1]:
            best = (j, cj, mass, between.min() / cj)
    d = dict(main_peak_km=cen[m], n_bins=len(cnt), n_second=nq,
             second_peak_km=np.nan, second_mass=np.nan, second_trough_ratio=np.nan)
    if best is not None:
        d.update(second_peak_km=cen[best[0]], second_mass=best[2], second_trough_ratio=best[3])
    return d


def label_stage(a):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    os.chmod(OUT, 0o700)
    if md5(RULES) != RULES_MD5:
        raise SystemExit("rules file md5 differs from 8448622d")
    hdr = pd.read_csv(S3, nrows=0).columns.tolist()
    s3 = pd.read_csv(S3, usecols=S3_COLS_NO_LANGE)            # no Lange column is read here
    assert not any(c.startswith("zL") or c.startswith("L_") for c in s3.columns)
    hy = pd.read_csv(HYPO, usecols=["ID", "raw_ID", "time", "lat", "lon", "depth", "exp_depth", "sig_z", "loc_pass",
                                    "tile", "above_surface", "surface_km", "dist_min"])
    coh = pd.read_csv(COH, usecols=["ID", "tile"]).rename(columns={"tile": "coh_tile"})
    st = read_stations()
    sx, sy = lambert_xy(st.lat.values, st.lon.values)
    st["x"], st["y"] = sx, sy

    j = s3.merge(hy, on="ID", how="left", indicator=True)
    j = j.merge(coh, on="ID", how="left")
    j["joined"] = j._merge.eq("both")
    j = j.drop(columns="_merge")
    if j.joined.any():
        jj = j[j.joined]
        dz = float(np.nanmax(np.abs(jj.zV - jj.depth)))
        if dz > 1e-9:
            raise SystemExit(f"zV differs from the v6.3 catalog depth by up to {dz} km")

    rows, phase_rows = [], []
    for r in j.itertuples(index=False):
        d = dict(ID=r.ID, block=r.block, nobs_class=r.nobs_class, nobs_km=r.nobs_km, loc_pass=r.loc_pass,
                 tile=r.tile, coh_tile=r.coh_tile, lat=r.lat, lon=r.lon, zV=r.zV, sig_z=r.sig_z,
                 above_surface=r.above_surface, surface_km=r.surface_km)
        reason = ""
        if not r.joined:
            reason = "no row in the v6.3 hypo table"
        elif r.loc_pass not in PASSES:
            reason = f"loc_pass {r.loc_pass!r} has no final-pass folder"
        if not reason:
            hl = find_files(r.ID, r.loc_pass, r.tile, r.coh_tile)
            d["n_hyp_found"] = len(hl)
            if len(hl) == 0:
                reason = "final-pass .hyp missing"
            elif len(hl) > 1:
                reason = "several final-pass .hyp files"
            else:
                hp = hl[0]
                sp = hp.with_name(hp.name[:-len(".hyp")] + ".scat")
                d["hyp_path"], d["scat_path"] = str(hp), str(sp) if sp.exists() else ""
                if not sp.exists():
                    reason = "final-pass .scat missing"
        if not reason:
            h = parse_hyp(hp)
            d.update(hyp_status=h["status"], public_id=h["public_id"], hyp_depth_flat=h["hyp_depth"],
                     hyp_z_flat=h["hyp_z"], hyp_lat=h["hyp_lat"], hyp_lon=h["hyp_lon"], exp_z_flat=h["exp_z"])
            d["depth_relation_err_km"] = float(unflatten(h["hyp_depth"]) - r.depth)
            d["ml_depth_minus_catalog_km"] = float(h["hyp_depth"] - r.depth)
            d["epi_err_deg"] = float(max(abs(h["hyp_lat"] - r.lat), abs(h["hyp_lon"] - r.lon)))
            if h["status"] != "LOCATED":
                reason = f".hyp status {h['status']}"
            elif h["public_id"] != f"v4_{r.ID}":
                reason = f"PUBLIC_ID {h['public_id']} is not v4_{r.ID}"
        if not reason:
            n, size_ok, sc = read_scat(sp)
            d.update(scat_n_header=n, scat_size_ok=size_ok)
            if sc is None or not size_ok:
                reason = ".scat sample count does not match its size"
        if not reason:
            z = sc[:, 2].astype(float)
            d["scat_mean_z_minus_expz"] = float(z.mean() - h["exp_z"])
            # label 1: S pick, Weight > 0, station within 10 km of the catalog epicentre
            ph = pd.DataFrame(h["phases"])
            if len(ph):
                ph["in_meta"] = ph.sta.isin(st.index)
                ph["dist_km"] = np.where(ph.in_meta,
                                         hav_km(r.lat, r.lon, st.lat.reindex(ph.sta).values, st.lon.reindex(ph.sta).values),
                                         np.nan)
                ph["dx_km"] = np.where(ph.in_meta, ph.sx - st.x.reindex(ph.sta).values, np.nan)
                ph["dy_km"] = np.where(ph.in_meta, ph.sy - st.y.reindex(ph.sta).values, np.nan)
                ph["dzsta_km"] = np.where(ph.in_meta, ph.sz - st.depth_km.reindex(ph.sta).values, np.nan)
                ph["isS"] = ph.pha.str.upper().str.startswith("S")
                ph["ID"] = r.ID
                phase_rows.append(ph)
                sS = ph[ph.isS & (ph.weight > 0)]
                d["n_phases"] = len(ph)
                d["n_used"] = int((ph.weight > 0).sum())
                d["n_sta_not_in_meta"] = int((~ph.in_meta).sum())
                d["n_S_used"] = len(sS)
                d["n_S_given_le10"] = int((ph.isS & (ph.dist_km <= S_DIST_KM)).sum())
                d["n_S_used_le10"] = int((sS.dist_km <= S_DIST_KM).sum())
                if sS.dist_km.notna().any():
                    k = sS.dist_km.idxmin()
                    d["nearest_S_sta"], d["nearest_S_km"] = sS.sta[k], float(sS.dist_km[k])
                    d["nearest_S_sdist_nll_km"] = float(sS.sdist[k])
                    d["nearest_S_le10_by_nll_sdist"] = bool(sS.sdist.min() <= S_DIST_KM)
                if (~sS.in_meta).any():
                    reason = "S-pick station not in the station metadata"
            else:
                d.update(n_phases=0, n_used=0, n_S_used=0, n_sta_not_in_meta=0)
        if not reason:
            d["label1"] = bool(d.get("nearest_S_km", np.inf) <= S_DIST_KM)
            for tag, zz in (("", z), ("_true", unflatten(z))):
                z16, z84 = np.percentile(zz, [16, 84])
                d[f"z16{tag}"], d[f"z84{tag}"], d[f"width{tag}"] = z16, z84, z84 - z16
                d[f"label2{tag}"] = bool(z84 - z16 <= WIDTH_KM)
                sm = second_minimum(zz)
                for k, v in sm.items():
                    d[f"{k}{tag}"] = v
                d[f"label3{tag}"] = sm["n_second"] == 0
            d["scat_n"] = len(z)
            d["resolved"] = d["label1"] and d["label2"] and d["label3"]
            d["resolved_true"] = d["label1"] and d["label2_true"] and d["label3_true"]
        d["computable"] = reason == ""
        d["reason"] = reason
        rows.append(d)
    L = pd.DataFrame(rows)

    # stop rule: the .hyp hypocentre must reproduce the catalog hypocentre (exact relation: unflatten)
    ok = L.depth_relation_err_km.notna()
    max_dz = float(L.depth_relation_err_km[ok].abs().max()) if ok.any() else np.nan
    max_de = float(L.epi_err_deg[ok].max()) if ok.any() else np.nan
    phases = pd.concat(phase_rows, ignore_index=True) if phase_rows else pd.DataFrame()
    checks = dict(
        rows=len(L), joined=int(j.joined.sum()), computable=int(L.computable.sum()),
        reasons=L.reason[L.reason != ""].value_counts().to_dict(),
        max_abs_unflatten_hyp_depth_minus_catalog_km=max_dz,
        max_abs_hyp_depth_minus_catalog_km=float(L.ml_depth_minus_catalog_km[ok].abs().max()) if ok.any() else np.nan,
        max_abs_hyp_epicentre_minus_catalog_deg=max_de,
        max_abs_hypocenter_z_minus_geographic_depth_km=float((L.hyp_z_flat - L.hyp_depth_flat).abs().max()),
        max_abs_scat_mean_z_minus_ExpectZ_km=float(L.scat_mean_z_minus_expz.abs().max()),
        scat_size_mismatch=int((L.get("scat_size_ok", pd.Series(dtype=bool)) == False).sum()),  # noqa: E712
        phase_names=phases.pha.value_counts().to_dict() if len(phases) else {},
        phase_stations_not_in_meta=int((~phases.in_meta).sum()) if len(phases) else 0,
        max_abs_staloc_x_minus_meta_km=float(phases.dx_km.abs().max()) if len(phases) else np.nan,
        max_abs_staloc_y_minus_meta_km=float(phases.dy_km.abs().max()) if len(phases) else np.nan,
        max_abs_staloc_z_minus_meta_km=float(phases.dzsta_km.abs().max()) if len(phases) else np.nan,
        coh_tile_equals_hypo_tile=int((L[L.loc_pass == "coherence"].coh_tile == L[L.loc_pass == "coherence"].tile).sum()),
        coherence_rows=int((L.loc_pass == "coherence").sum()),
        label1_nll_sdist_disagrees=int((L.computable & L.nearest_S_le10_by_nll_sdist.notna()
                                        & (L.nearest_S_le10_by_nll_sdist.astype("boolean") != L.label1.astype("boolean"))).sum()),
        nearest_S_within_0p05_of_10km=int(((L.nearest_S_km - S_DIST_KM).abs() <= 0.05).sum()),
        width_within_0p05_of_4km=int(((L.width - WIDTH_KM).abs() <= 0.05).sum()),
        flips_true_frame=dict(label2=int((L.computable & (L.label2 != L.label2_true)).sum()),
                              label3=int((L.computable & (L.label3 != L.label3_true)).sum()),
                              resolved=int((L.computable & (L.resolved != L.resolved_true)).sum())),
    )
    # 20 random events: ML depth relation and scat sample count (the requested sanity check)
    rng = np.random.default_rng(SEED)
    comp = L[L.computable]
    pick = comp.iloc[np.sort(rng.choice(len(comp), size=min(20, len(comp)), replace=False))]
    sanity = pick[["ID", "loc_pass", "hyp_path", "hyp_depth_flat", "zV", "depth_relation_err_km",
                   "ml_depth_minus_catalog_km", "scat_n_header", "scat_n", "scat_size_ok"]].copy()
    write_csv(sanity, OUT / "sanity_20_events.csv")
    # depth: .hyp Depth printed to 1e-6 km; epicentre: the hypo table stores lat, lon to 7 significant digits
    # (-127.0116 for the .hyp's -127.011597), so 1e-5 deg (about 1 m) is the storage precision, not a tolerance on
    # location (first run 16:31 used 1e-6 deg and stopped on this rounding; label_stop_1631_tolerance.md)
    if not (max_dz <= 1e-5 and max_de <= 1e-5):
        dev = OUT / "DEVIATION.md"
        dev.write_text(f"# DEVIATION ({now()})\n\nThe final-pass .hyp hypocentre does not reproduce the v6.3 catalog "
                       f"hypocentre: max |unflatten(hyp depth) - catalog depth| = {max_dz} km, max epicentre "
                       f"difference {max_de} deg. Labels not written; no Lange number computed.\n")
        os.chmod(dev, 0o600)
        write_json(checks, OUT / "label_checks.json")
        raise SystemExit("stop: hyp depth relation fails; see DEVIATION.md")

    cols = ["ID", "block", "nobs_class", "nobs_km", "loc_pass", "tile", "coh_tile", "hyp_path", "scat_path",
            "computable", "reason", "lat", "lon", "zV", "above_surface", "surface_km",
            "hyp_status", "public_id", "hyp_depth_flat", "depth_relation_err_km", "scat_n_header", "scat_n",
            "n_phases", "n_used", "n_S_used", "n_S_given_le10", "n_S_used_le10", "n_sta_not_in_meta",
            "nearest_S_sta", "nearest_S_km", "nearest_S_sdist_nll_km", "label1",
            "z16", "z84", "width", "sig_z", "label2",
            "main_peak_km", "n_bins", "n_second", "second_peak_km", "second_mass", "second_trough_ratio", "label3",
            "resolved",
            "z16_true", "z84_true", "width_true", "label2_true", "main_peak_km_true", "n_second_true",
            "second_peak_km_true", "second_mass_true", "second_trough_ratio_true", "label3_true", "resolved_true"]
    for c in cols:
        if c not in L.columns:
            L[c] = np.nan
    L = L[cols]
    lab = OUT / "labels_PRIVATE.csv"
    write_csv(L, lab)
    meta = dict(written=now(), labels=str(lab), labels_md5=md5(lab), rules=str(RULES), rules_md5=RULES_MD5,
                s3_columns_read=S3_COLS_NO_LANGE, s3_columns_not_read=[c for c in hdr if c not in S3_COLS_NO_LANGE],
                stations=str(STATIONS), stations_md5=md5(STATIONS), checks=checks, seconds=round(time.time() - t0, 1))
    write_json(meta, OUT / "labels_meta.json")
    print(json.dumps(meta, indent=1, default=str))


# ----------------------------------------------------------------------------------------------- scoring
def rank_avg(x):
    from scipy.stats import rankdata
    return rankdata(x, method="average")


def spearman(x, y):
    if len(x) < 3:
        return np.nan
    rx, ry = rank_avg(x), rank_avg(y)
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return np.nan
    return float(np.mean((rx - rx.mean()) * (ry - ry.mean())) / (sx * sy))


def measures(zv, zl, w=None):
    if w is not None:
        zv, zl = np.repeat(zv, w), np.repeat(zl, w)
    n = len(zv)
    if n < MIN_N_RESAMPLE:
        return n, np.nan, np.nan
    return n, spearman(zv, zl), float(np.median(zv - zl))


def boot(df, cells, draws, cell_col="cell_i"):
    """df: events of one reading with columns cell_col, group, zV, zL. Returns per-resample rho, med per group."""
    out = {g: dict(rho=np.full(len(draws), np.nan), med=np.full(len(draws), np.nan), n=np.zeros(len(draws), int))
           for g in ("resolved", "other")}
    for b, dr in enumerate(draws):
        cnt = np.bincount(dr, minlength=len(cells))
        for g in ("resolved", "other"):
            e = df[df.group == g]
            w = cnt[e[cell_col].values]
            n, rho, med = measures(e.zV.values, e.zL.values, w)
            out[g]["n"][b] = n
            if n >= MIN_N_RESAMPLE:
                out[g]["rho"][b], out[g]["med"][b] = rho, med
    return out


def q(v):
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def score_stage(a):
    t0 = time.time()
    meta = json.loads((OUT / "labels_meta.json").read_text())
    lab_path = OUT / "labels_PRIVATE.csv"
    if md5(lab_path) != meta["labels_md5"]:
        raise SystemExit("labels_PRIVATE.csv changed since the label stage")
    L = pd.read_csv(lab_path)
    lange = pd.read_csv(S3, usecols=LANGE_COLS)            # first read of the Lange columns
    t_lange = now()
    s3all = pd.read_csv(S3, usecols=["ID", "block"])
    cells = np.array(sorted(s3all.block.unique()))
    E = L.merge(lange, on="ID", how="left", validate="1:1")
    E["group"] = np.where(~E.computable, "not computable", np.where(E.resolved.astype(bool), "resolved", "other"))
    E["cell_i"] = pd.Series(pd.Categorical(E.block, categories=cells).codes, index=E.index)
    E["gridtop"] = E.L_flag_gridtop.astype("boolean").fillna(False).astype(bool)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(cells), size=(NBOOT, len(cells)))

    readings = {"bsl": "zL1", "bsf": "zL2"}
    srows, boots, counts = [], {}, []

    def cnt(section, key, n, reading="", group=""):
        counts.append(dict(section=section, key=key, reading=reading, group=group, n=int(n)))

    def score_set(sub, reading, setname, draws_, cells_=None, cell_col="cell_i"):
        bt = boot(sub, cells if cells_ is None else cells_, draws_, cell_col)
        res = {}
        for g in ("resolved", "other"):
            e = sub[sub.group == g]
            n, rho, med = measures(e.zV.values, e.zL.values)
            rlo, rhi = q(bt[g]["rho"])
            mlo, mhi = q(bt[g]["med"])
            res[g] = dict(reading=reading, set=setname, group=g, n=n, n_cells=int(e.block.nunique()), rho=rho,
                          rho_lo=rlo, rho_hi=rhi, med_offset_km=med, med_lo=mlo, med_hi=mhi,
                          resamples_skipped=int(np.sum(~np.isfinite(bt[g]["rho"]))),
                          resamples_skipped_n_lt_10=int(np.sum(bt[g]["n"] < MIN_N_RESAMPLE)))
        dd = bt["resolved"]["rho"] - bt["other"]["rho"]
        dlo, dhi = q(dd)
        d = dict(reading=reading, set=setname, group="resolved - other",
                 n=np.nan, n_cells=np.nan, rho=res["resolved"]["rho"] - res["other"]["rho"], rho_lo=dlo, rho_hi=dhi,
                 med_offset_km=res["resolved"]["med_offset_km"] - res["other"]["med_offset_km"],
                 med_lo=q(bt["resolved"]["med"] - bt["other"]["med"])[0],
                 med_hi=q(bt["resolved"]["med"] - bt["other"]["med"])[1],
                 resamples_skipped=int(np.sum(~np.isfinite(dd))), resamples_skipped_n_lt_10=np.nan)
        return [res["resolved"], res["other"], d], bt

    verdict = {}
    for rd, col in readings.items():
        sub = E[E.computable & E[col].notna()].assign(zL=lambda x, c=col: x[c])
        rows, bt = score_set(sub, rd, "all", draws)
        srows += rows
        boots[rd] = bt
        r_res, r_oth = rows[0], rows[1]
        nc = r_res["n"] < MIN_RESOLVED or r_res["n_cells"] < MIN_CELLS
        verdict[rd] = dict(n_resolved=r_res["n"], cells_resolved=r_res["n_cells"], not_computable=bool(nc),
                           rho_resolved_lo=r_res["rho_lo"], rho_other_hi=r_oth["rho_hi"],
                           separated=bool(np.isfinite(r_res["rho_lo"]) and np.isfinite(r_oth["rho_hi"])
                                          and r_res["rho_lo"] > r_oth["rho_hi"]))
        sub2 = sub[~sub.gridtop]
        rows2, _ = score_set(sub2, rd, "without L_flag_gridtop", draws)
        srows += rows2
        # post hoc (added 2026-12-15 16:35 PST after the first score run at 16:34, no effect on the pass): the brief said 43 cells hold
        # Lange depths; 33 do. Same resampling drawing 33 cells from the 33 cells that hold Lange events.
        lc = np.array(sorted(sub.block.unique()))
        sub33 = sub.assign(cell33=pd.Categorical(sub.block, categories=lc).codes)
        d33 = np.random.default_rng(SEED).integers(0, len(lc), size=(NBOOT, len(lc)))
        rows4, _ = score_set(sub33, rd, f"post hoc: {len(lc)} Lange cells", d33, lc, "cell33")
        srows += rows4
        for sd in SEED_CHECK:
            d2 = np.random.default_rng(sd).integers(0, len(cells), size=(NBOOT, len(cells)))
            rows3, _ = score_set(sub, rd, f"seed check {sd}", d2)
            srows += rows3
        for g in ("resolved", "other"):
            cnt("per reading", "events with Lange depth and computable", (sub.group == g).sum(), rd, g)
            cnt("per reading", "cells", sub[sub.group == g].block.nunique(), rd, g)
            cnt("per reading", "L_flag_gridtop events", (sub[sub.group == g].gridtop).sum(), rd, g)
    any_nc = any(v["not_computable"] for v in verdict.values())
    passed = (not any_nc) and all(v["separated"] for v in verdict.values())
    result = "not computable" if any_nc else ("pass" if passed else "fail")
    S = pd.DataFrame(srows)
    write_csv(S, OUT / "scores.csv")

    # counts
    cnt("input", "S3 rows", len(L))
    for rd, col in readings.items():
        cnt("input", f"Lange pairs ({col} present)", E[col].notna().sum(), rd)
        cnt("input", f"Lange pairs cells", E[E[col].notna()].block.nunique(), rd)
    cnt("input", "joined to v6.3 hypo table", (L.reason != "no row in the v6.3 hypo table").sum())
    for p, n in L.loc_pass.value_counts(dropna=False).items():
        cnt("input", f"loc_pass {p}", n)
    cnt("computable", "computable", L.computable.sum())
    for rsn, n in L.reason[~L.computable].value_counts().items():
        cnt("computable", f"not computable: {rsn}", n)
    C = E[E.computable]
    l1, l2, l3 = C.label1.astype(bool), C.label2.astype(bool), C.label3.astype(bool)
    cnt("labels", "label1 fails (no S pick within 10 km)", (~l1).sum())
    cnt("labels", "label2 fails (68 % width > 4 km)", (~l2).sum())
    cnt("labels", "label3 fails (second minimum)", (~l3).sum())
    for a1 in (True, False):
        for a2 in (True, False):
            for a3 in (True, False):
                key = "label1 " + ("holds" if a1 else "fails") + ", label2 " + ("holds" if a2 else "fails") + \
                      ", label3 " + ("holds" if a3 else "fails")
                cnt("labels combination", key, ((l1 == a1) & (l2 == a2) & (l3 == a3)).sum())
    cnt("labels", "resolved", (C.group == "resolved").sum())
    cnt("labels", "other", (C.group == "other").sum())
    cnt("labels", "resolved with unflattened .scat z (beside)", C.resolved_true.astype(bool).sum())
    for rd, col in readings.items():
        Cr = C[C[col].notna()]
        a1, a2, a3 = Cr.label1.astype(bool), Cr.label2.astype(bool), Cr.label3.astype(bool)
        cnt("labels with Lange", "label1 fails", (~a1).sum(), rd)
        cnt("labels with Lange", "label2 fails", (~a2).sum(), rd)
        cnt("labels with Lange", "label3 fails", (~a3).sum(), rd)
        cnt("labels with Lange", "label1 holds, label2 fails", (a1 & ~a2).sum(), rd)
        cnt("labels with Lange", "label1 and label2 hold, label3 fails", (a1 & a2 & ~a3).sum(), rd)
    for cl, g in E.groupby(E.nobs_class.fillna("no OBS distance")):
        for grp in ("resolved", "other", "not computable"):
            cnt("per nearest-OBS class", str(cl), (g.group == grp).sum(), "", grp)
            for rd, col in readings.items():
                cnt("per nearest-OBS class, with Lange", str(cl), ((g.group == grp) & g[col].notna()).sum(), rd, grp)
    for cl, g in E.groupby("block"):
        for grp in ("resolved", "other", "not computable"):
            cnt("per cell", str(cl), (g.group == grp).sum(), "", grp)
    for grp in ("resolved", "other", "not computable"):
        g = E[E.group == grp]
        cnt("above surface", "catalog above_surface True", g.above_surface.astype("boolean").fillna(False).sum(), "", grp)
        cnt("above surface", "zV < -surface_km (recomputed)", (g.zV < -g.surface_km).sum(), "", grp)
    nets = C[C.group == "resolved"].nearest_S_sta.str.split(".").str[-1].value_counts()
    for nt, n in nets.items():
        cnt("resolved: network of the nearest S station", nt, n)
    write_csv(pd.DataFrame(counts), OUT / "counts.csv")

    depth_range = {grp: dict(zV_min=float(E[E.group == grp].zV.min()), zV_max=float(E[E.group == grp].zV.max()),
                             zV_median=float(E[E.group == grp].zV.median()))
                   for grp in ("resolved", "other", "not computable") if (E.group == grp).any()}
    summary = dict(result=result, verdict=verdict, lange_first_read=t_lange, finished=now(),
                   labels_md5=meta["labels_md5"], cells=len(cells), nboot=NBOOT, seed=SEED,
                   depth_range=depth_range, seconds=round(time.time() - t0, 1))
    write_json(summary, OUT / "summary.json")
    figures(E)
    manifest(meta, summary)
    print(json.dumps(summary, indent=1, default=str))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(S.round(3).to_string(index=False))


# ----------------------------------------------------------------------------------------------- figures
def read_coast():
    segs, cur = [], []
    for line in COAST.read_text().splitlines():
        if line.startswith(">"):
            if len(cur) > 1:
                segs.append(np.array(cur))
            cur = []
        else:
            p = line.split()
            cur.append((float(p[0]), float(p[1])))
    if len(cur) > 1:
        segs.append(np.array(cur))
    return segs


def figures(E):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 16, "axes.titlesize": 17, "axes.labelsize": 16, "legend.fontsize": 14,
                         "xtick.labelsize": 15, "ytick.labelsize": 15})
    S = pd.read_csv(OUT / "scores.csv")
    S = S[S.set == "all"]
    col = {"resolved": "#257de0", "other": "#7a7a7a"}
    fig, ax = plt.subplots(2, 2, figsize=(13, 12.5), sharex=True, sharey=True)
    vals = pd.concat([E.zV[E.computable], E.zL1, E.zL2]).dropna()
    hi = float(np.ceil(np.percentile(vals, 99.5) / 5) * 5)
    for i, (rd, c) in enumerate((("bsl", "zL1"), ("bsf", "zL2"))):
        for k, g in enumerate(("resolved", "other")):
            a = ax[i, k]
            e = E[(E.group == g) & E[c].notna()]
            gt = e.gridtop
            a.scatter(e[c][~gt], e.zV[~gt], s=9, color=col[g], alpha=0.5, lw=0, label="Lange below 3.0 km grid top")
            a.scatter(e[c][gt], e.zV[gt], s=14, facecolor="none", edgecolor="#f47230", lw=0.8,
                      label="Lange at grid top (3.0 km)")
            a.plot([0, hi], [0, hi], color="k", lw=1.2)
            a.set_xlim(0, hi)
            a.set_ylim(hi, 0)
            r = S[(S.reading == rd) & (S.group == g)].iloc[0]
            out = int(((e[c] > hi) | (e.zV > hi)).sum())
            a.set_axisbelow(True)
            a.text(0.97, 0.03, f"n = {len(e):,}\nrho {r.rho:.2f} [{r.rho_lo:.2f}, {r.rho_hi:.2f}]\n"
                   f"median zV - zL {r.med_offset_km:+.1f} km" + (f"\n{out} beyond axes" if out else ""),
                   transform=a.transAxes, va="bottom", ha="right", fontsize=14,
                   bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
            a.set_title(f"{g}, Lange read {rd}")
            if i == 1:
                a.set_xlabel("Lange depth (km below sea level)")
            if k == 0:
                a.set_ylabel("v6.3 depth (km below sea level)")
            a.grid(color="#e6e6e6", lw=0.6)
    ax[0, 0].legend(loc="upper right", markerscale=2, fontsize=14)
    fig.suptitle("v6.3 against Lange 2026 at Blanco", fontsize=19)
    fig.tight_layout()
    fig.savefig(OUT / "F1_depth_vs_lange.png", dpi=150)
    os.chmod(OUT / "F1_depth_vs_lange.png", 0o600)
    plt.close(fig)

    # map
    st = read_stations()
    used = set()
    lab = pd.read_csv(OUT / "labels_PRIVATE.csv", usecols=["ID", "hyp_path", "computable"])
    for p in lab.hyp_path[lab.computable].dropna():
        for ph in parse_hyp(p)["phases"]:
            if ph["weight"] > 0:
                used.add(ph["sta"])
    lo0, lo1 = E.lon.min() - 0.4, E.lon.max() + 0.4
    la0, la1 = E.lat.min() - 0.3, E.lat.max() + 0.3
    inb = st[(st.lon.between(lo0, lo1)) & (st.lat.between(la0, la1))]
    fig, a = plt.subplots(figsize=(13, 9))
    for s in read_coast():
        a.plot(s[:, 0], s[:, 1], color="#9a9a9a", lw=1.0)
    if AXES.exists():
        ax_ = pd.read_csv(AXES)
        for _, g in ax_.groupby("section", sort=False):
            a.plot(g.lon, g.lat, color="k", lw=1.0)
    for grp, c, s, m in (("other", "#9a9a9a", 6, "o"), ("resolved", "#257de0", 12, "o"),
                         ("not computable", "#d62728", 20, "x")):
        e = E[E.group == grp]
        if len(e):
            a.scatter(e.lon, e.lat, s=s, color=c, marker=m, lw=0.8 if m == "x" else 0, alpha=0.8,
                      label=f"{grp} ({len(e):,})", zorder=3)
    obs = inb[inb.depth_km > 0]
    land = inb[inb.depth_km <= 0]
    ou = obs[obs.index.isin(used)]
    lu = land[land.index.isin(used)]
    x9 = ou.index.str.endswith(".X9")
    a.scatter(ou[x9].lon, ou[x9].lat, marker="^", s=100, facecolor="#f47230", edgecolor="k", lw=0.6, zorder=4,
              label=f"X9 OBS with used arrivals ({int(x9.sum())})")
    a.scatter(ou[~x9].lon, ou[~x9].lat, marker="v", s=90, facecolor="#666666", edgecolor="k", lw=0.6, zorder=4,
              label=f"other OBS with used arrivals ({int((~x9).sum())})")
    a.scatter(obs[~obs.index.isin(used)].lon, obs[~obs.index.isin(used)].lat, marker="^", s=60, facecolor="none",
              edgecolor="#f47230", lw=0.8, zorder=4, label=f"OBS, no used arrival ({(~obs.index.isin(used)).sum()})")
    a.scatter(lu.lon, lu.lat, marker="s", s=60, facecolor="#00b894", edgecolor="k", lw=0.6, zorder=4,
              label=f"land with used arrivals ({len(lu)})")
    a.set_xlim(lo0, lo1)
    a.set_ylim(la0, la1)
    a.set_aspect(1 / np.cos(np.radians(0.5 * (la0 + la1))))
    a.set_xlabel("longitude")
    a.set_ylabel("latitude")
    a.set_title("Blanco: resolved and other v6.3 events")
    a.legend(loc="lower left", fontsize=14, framealpha=0.9)
    a.set_axisbelow(True)
    a.grid(color="#e6e6e6", lw=0.6)
    fig.tight_layout()
    fig.savefig(OUT / "F2_map.png", dpi=150)
    os.chmod(OUT / "F2_map.png", 0o600)
    plt.close(fig)


def manifest(meta, summary):
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), *args], capture_output=True,
                                  text=True).stdout.strip()
        except Exception:
            return "unknown"
    import scipy
    import matplotlib
    m = dict(name="DB209 step 1 resolved-depth check", written=now(), script=str(Path(__file__).resolve()),
             script_md5=md5(Path(__file__).resolve()), git_commit=git("rev-parse", "HEAD"),
             git_dirty=bool(git("status", "--porcelain", "--", str(Path(__file__).resolve()))),
             python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
             matplotlib=matplotlib.__version__, ledger_plan="EL-324", privacy="private-unpublished",
             inputs={str(p): md5(p) for p in (RULES, S3, HYPO, COH, STATIONS, GRID_MANIFEST)},
             nlloc=dict(run_json=str(RUN / "it2" / "run.json"),
                        nll_md5=json.loads((RUN / "it2" / "run.json").read_text()).get("nll_md5"),
                        grid_manifest_md5=json.loads((RUN / "it2" / "run.json").read_text()).get("grid_manifest_md5")),
             outputs={p.name: md5(p) for p in sorted(OUT.glob("*")) if p.is_file() and p.name != "manifest.json"},
             labels_md5=meta["labels_md5"], result=summary["result"])
    write_json(m, OUT / "manifest.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["label", "score"])
    a = ap.parse_args()
    {"label": label_stage, "score": score_stage}[a.stage](a)


if __name__ == "__main__":
    main()
