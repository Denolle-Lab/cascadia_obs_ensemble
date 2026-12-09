"""N1a step 1: fixed event sets and fixed reference pairs (PRIVATE; outputs in SCR and TAB, never git).

Event sets (kept fixed across every arm):
  * nootka: G2 population "Explorer seaward" (g2_eval.py): master.parquet region == "Explorer" (v4 epicentre label)
    and v6.3 surface_km < -1.5 at the v6.3 epicentre, v6.3 loc_source nll3d.
  * blanco: master region == "Blanco", v6.3 nll3d: every Ren-matched and near-OBS S-P event, a random subsample of the
    Lange-matched events stratified by Lange segment and production tile (N_LANGE Lange-matched in all; Lange matches
    11,741 events, twice the budget), and N_OTHER events without any match stratified by tile (seed 20261208).
Reference pairs: references loaded as d_local.py loads them (main tree script, read only; its loader lines are repeated
here because importing it would rewrite local_matches.parquet), matched one-to-one to the v6.3 nll3d catalog with
event_matching.py (McBrearty bipartite assignment, distance='epicentral', 10 s / 50 km, D-B171). Pairs are fixed from the
v6.3 epicentres and times, so every arm is scored on the same pairs. Hutchinson's seafloor (loc_elev, earth_relief 30 s as
d_local.py) defines its seaward subset (loc_elev < -2 km, the G2 CP-NE-3 rule).
Near-OBS S-P reference: depth_alt/sp_obs pairs (v4B epicentre distance d_b <= 5 km, kept picks b1b/b1b), per-event median
S-P depth (km bsl) under the Kuna (= v0.5.0 Blanco column) and Ren columns.
"""
import io
import sys
import zipfile

import numpy as np
import pandas as pd

from n1a_common import CAT63, MASTER, PROD_ROOT, SCR, TAB, json_dump, log, md5

sys.path.insert(0, "/wd1/mdenolle_data/paper_plan/tools/event_matching")
from event_matching import match_catalogs  # noqa: E402

S = "/wd1/mdenolle_data/paper_plan/cascade_driven/depth_lit/sources"
INBOX = "/home/mdenolle/cascadia_obs_ensemble/paper_inbox"
SP = "/wd4/mdenolle_depthalt/sp_obs/spdepth_v4bepi_blanco_m0g.parquet"
TARGET_BLANCO = 5500
N_LANGE, N_OTHER = 4500, 1000


def strat(d, by, k, rng):
    """k IDs of d drawn without replacement, proportional allocation over the groups `by` (randomised rounding)."""
    frac = min(1.0, k / max(len(d), 1))
    out = []
    for _, g in d.groupby(by, observed=True):
        n = int(np.floor(frac * len(g) + rng.random()))
        if n:
            out += list(rng.choice(g.ID.values, size=min(n, len(g)), replace=False))
    return out
SEED = 20261208


def references():
    """Hutchinson 2023, Ren 2023, Lange 2026 as d_local.py reads them (z_bsl in km below sea level)."""
    cats = []
    h = pd.read_csv(f"{S}/nootka_explorer/Hutchinson2023_OSF_Table_A2_hypocentres.txt", sep=r"\s+", header=None)
    t = pd.to_datetime(dict(year=h[10], month=h[11], day=h[12], hour=h[13], minute=h[14]), utc=True) + \
        pd.to_timedelta(h[15] / 100, unit="s")
    cats.append(pd.DataFrame(dict(src="Hutchinson", time=t, lat=h[1], lon=h[2], z=h[3], datum="bsl")))
    r = pd.read_csv(f"{INBOX}/2022jb026045-sup-0002-data set si-s01.dat", sep=r"\s+", comment="#", header=None)
    cats.append(pd.DataFrame(dict(src="Ren", time=pd.to_datetime(r[0] + " " + r[1], utc=True), lat=r[2], lon=r[3], z=r[4],
                                  datum="bsf")))
    with zipfile.ZipFile(f"{S}/blanco/lange2025_zenodo16879726.zip") as zf:
        txt = zf.read("ZENODO-DATASUBMISSION-BLANCO-SEISMICITY/HYPOCENTERS-BLANCO/"
                      "BLANCO-DLANGE-ETAL-2025-ABSOLUTE-LOCATIONS.dat").decode()
    lines = [x for x in txt.splitlines() if x and not x.startswith("#") and len(x.split()) >= 5]
    l = pd.read_csv(io.StringIO("\n".join(lines)), sep=r"\s+", header=None, usecols=range(12), names=range(12),
                    engine="python")
    cats.append(pd.DataFrame(dict(src="Lange", time=pd.to_datetime(l[0] + " " + l[1], utc=True), lat=l[2], lon=l[3],
                                  z=l[4], datum="bsl")))
    L = pd.concat(cats, ignore_index=True)
    import pygmt
    import xarray as xr
    grid = pygmt.datasets.load_earth_relief(resolution="30s", region=[-133, -118, 38, 52.5], registration="gridline")
    L["elev"] = grid.interp(lon=xr.DataArray(L.lon.values, dims="p"), lat=xr.DataArray(L.lat.values, dims="p")).values / 1000
    L["z_bsl"] = np.where(L.datum == "bsf", L.z - L.elev.clip(upper=0), L.z)
    return L


def main():
    SCR.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(CAT63, usecols=["ID", "time", "lat", "lon", "depth", "surface_km", "loc_source", "dist_min"],
                    low_memory=False)
    m = pd.read_parquet(MASTER, columns=["ID", "region"])
    c = c.merge(m, on="ID", how="left")
    nll = c[(c.loc_source.astype(str) == "nll3d") & c.depth.notna()].reset_index(drop=True)
    nll["t"] = pd.to_datetime(nll.time, utc=True, format="mixed")
    ev = pd.read_parquet(PROD_ROOT / "plan" / "events.parquet")[["ID", "tile", "job", "n_obs"]]
    # ------------------------------------------------------------------ references and fixed pairs
    L = references()
    B = np.c_[nll.lat, nll.lon, np.zeros(len(nll)), nll.t.astype("int64") / 1e9]
    pairs = []
    for src, g in L.groupby("src"):
        g = g.reset_index(drop=True)
        A = np.c_[g.lat, g.lon, -1000 * g.z_bsl, g.time.astype("int64") / 1e9]
        mm, res = match_catalogs(A, B, temporal_win=10.0, spatial_win=50e3, distance="epicentral")
        p = pd.DataFrame(dict(src=src, ID=nll.ID.values[mm[:, 1]], ref_lat=g.lat.values[mm[:, 0]],
                              ref_lon=g.lon.values[mm[:, 0]], ref_z_bsl=g.z_bsl.values[mm[:, 0]],
                              ref_elev=g.elev.values[mm[:, 0]], ref_time=g.time.values[mm[:, 0]],
                              dt_s=res[:, 3], v63_depth=nll.depth.values[mm[:, 1]], v63_region=nll.region.values[mm[:, 1]]))
        p["dx_km"] = 111.19 * np.hypot(p.ref_lat - nll.lat.values[mm[:, 1]],
                                       (p.ref_lon - nll.lon.values[mm[:, 1]]) * np.cos(np.radians(p.ref_lat)))
        log(f"{src}: {len(g)} reference events, {len(p)} matched to v6.3 nll3d (epicentral, 10 s / 50 km)")
        pairs.append(p)
    P = pd.concat(pairs, ignore_index=True)
    P["seaward_hutch"] = (P.src == "Hutchinson") & (P.ref_elev < -2)
    # ------------------------------------------------------------------ near-OBS S-P reference
    sp = pd.read_parquet(SP)
    sp = sp[(sp.d_b <= 5) & (sp.src_pair == "b1b/b1b") & sp.model.isin(["kuna", "ren"])]
    spe = sp.groupby(["event_ID", "model"]).agg(z_bsl=("z_bsl", "median"), n_obs=("station", "nunique"),
                                               d_b=("d_b", "min"), zone=("zone", "first")).reset_index()
    spe = spe.pivot_table(index=["event_ID", "zone"], columns="model", values=["z_bsl", "n_obs", "d_b"]).reset_index()
    spe.columns = ["ID", "zone"] + [f"{a}_{b}" for a, b in spe.columns[2:]]
    spe = spe[spe.ID.isin(nll.ID)]
    log(f"near-OBS S-P reference: {len(spe)} events with an OBS within 5 km (v4B epicentre), kept picks")
    # ------------------------------------------------------------------ event sets
    noot = nll[(nll.region == "Explorer") & (nll.surface_km < -1.5)]
    bl = nll[nll.region == "Blanco"]
    # Lange matches 11,741 v6.3 events (more than the ~5,500 budget): keep every Ren and S-P event, a random subsample of
    # the other Lange-matched events stratified by Lange segment and production tile (N_LANGE in all), and a random
    # sample of events without any match stratified by production tile (N_OTHER), so the set has both populations.
    rng = np.random.default_rng(SEED)
    must = (set(P.ID[P.src == "Ren"]) | set(spe.ID)) & set(bl.ID)
    lp = P[(P.src == "Lange") & P.ID.isin(bl.ID) & ~P.ID.isin(must)].merge(ev[["ID", "tile"]], on="ID")
    lp["seg"] = pd.cut(lp.ref_lon, [-131.0, -129.3, -128.75, -128.45, -127.1, -126.0],
                       labels=["West", "Surveyor", "Cascadia Depression", "Blanco Ridge", "Gorda Depression"])
    samp_l = strat(lp, ["seg", "tile"], N_LANGE - len(must & set(P.ID[P.src == "Lange"])), rng)
    matched = set(P.ID[P.src.isin(["Lange", "Ren"])]) | set(spe.ID)
    rest = bl[~bl.ID.isin(matched)].merge(ev[["ID", "tile"]], on="ID")
    samp_o = strat(rest, ["tile"], N_OTHER, rng)
    samp = samp_l + samp_o
    bset = sorted(must | set(samp))
    sets = pd.concat([pd.DataFrame(dict(ID=sorted(noot.ID), set="nootka")),
                      pd.DataFrame(dict(ID=bset, set="blanco"))], ignore_index=True)
    sets["why"] = ""
    for s_, ids in [("Lange", set(P.ID[P.src == "Lange"])), ("Ren", set(P.ID[P.src == "Ren"])),
                    ("Hutchinson", set(P.ID[P.src == "Hutchinson"])), ("SP", set(spe.ID))]:
        sets.loc[sets.ID.isin(ids), "why"] += s_ + ";"
    sets.loc[(sets.set == "blanco") & sets.ID.isin(samp_o), "why"] += "unmatched_sample;"
    sets = sets.merge(ev, on="ID", how="left")
    if sets.tile.isna().any():
        raise SystemExit(f"{int(sets.tile.isna().sum())} selected events not in the production plan")
    if sets.ID.duplicated().any():
        raise SystemExit("an event is in both sets")
    sets.to_csv(SCR / "event_sets.csv", index=False)
    P.to_csv(SCR / "ref_pairs.csv", index=False)
    spe.to_csv(SCR / "ref_sp.csv", index=False)
    summ = dict(nootka=int((sets.set == "nootka").sum()), blanco=int((sets.set == "blanco").sum()),
                blanco_must_ren_sp=len(must), blanco_lange_sample=len(samp_l), blanco_unmatched_sample=len(samp_o), blanco_region_nll3d=len(bl),
                tiles_nootka=int(sets[sets.set == "nootka"].tile.nunique()),
                tiles_blanco=int(sets[sets.set == "blanco"].tile.nunique()),
                pairs={s_: int((P.src == s_).sum()) for s_ in P.src.unique()},
                pairs_in_sets={s_: int(P[(P.src == s_)].ID.isin(sets.ID).sum()) for s_ in P.src.unique()},
                hutch_seaward_pairs=int(P.seaward_hutch.sum()),
                hutch_seaward_pairs_in_nootka=int(P[P.seaward_hutch].ID.isin(noot.ID).sum()),
                sp_events=len(spe), sp_in_blanco=int(spe.ID.isin(bset).sum()),
                seed=SEED, target_blanco=TARGET_BLANCO, catalog=str(CAT63), catalog_md5=md5(CAT63),
                matching="event_matching.match_catalogs epicentral, temporal_win 10 s, spatial_win 50 km")
    json_dump(summ, SCR / "event_sets.json")
    (TAB / "n1a_event_sets_summary.csv").write_text(
        "key,value\n" + "".join(f"{k_},{v}\n" for k_, v in summ.items() if not isinstance(v, dict)) +
        "".join(f"{k_}_{a},{b}\n" for k_, v in summ.items() if isinstance(v, dict) for a, b in v.items()))
    log(json_dump.__name__, summ)


if __name__ == "__main__":
    main()
