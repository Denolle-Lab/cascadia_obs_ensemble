"""F2a stage 2: fixed reference pairs for the 163 tile events (RULES.md section 3). DRAFT/TEST RUN. PRIVATE outputs.

  python sl2_refs.py      # -> SCR/ref_pairs.csv, tables/reference_inventory.csv, checks/reference_spikes.csv

Each reference is matched one-to-one to the whole v6.3 nll3d catalog (catalog_b4_v6.3.csv) with I. McBrearty's
bipartite matcher (D-B171; /wd1/mdenolle_data/paper_plan/tools/event_matching, private), distance='epicentral',
10 s / 50 km, as N1a's n1a_select.py; only pairs whose v6.3 event is one of the 163 tile events are kept. Reference
depths: Hutchinson 2023 bsl; Morton 2023 ds01 (ERZ <= 10 km; exactly 7.00 km excluded) with two readings (as given,
station-surface datum; plus the merged-surface seafloor depth at the Morton epicentre); ComCat anss_2010-15 bsl (fixed
default depths 10.00 / 35.00 km without a depth error excluded); ComCat moment-tensor centroids (mt_depth). Morton's
model region (SI Fig. S8) is not in ds01: a Morton pair gets region 'unassigned' and is listed, not pooled (RULES.md).
Near-OBS S-P: counted (events with a picked OBS within 5 km of the C0 it0 epicentre); built only if >= 5.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sl2_common import CAT63, CHK, PROD_ROOT, SCR, TAB, TILE, json_dump, log, md5

sys.path.insert(0, "/wd1/mdenolle_data/paper_plan/tools/event_matching")
from event_matching import match_catalogs  # noqa: E402

S = "/wd1/mdenolle_data/paper_plan/cascade_driven/depth_lit/sources"
FILES = dict(Hutchinson=f"{S}/nootka_explorer/Hutchinson2023_OSF_Table_A2_hypocentres.txt",
             Morton=f"{S}/jdf_forearc/morton2023_zenodo_ds01.xlsx",
             ComCat="/home/mdenolle/cascadia_obs_ensemble/data/datasets_anss/anss_2010-15.csv",
             ComCatMT="/home/mdenolle/cascadia_obs_ensemble/data/focal/comcat_mt.csv")


def references():
    import b4_catalog as BC
    out, excl = [], []
    h = pd.read_csv(FILES["Hutchinson"], sep=r"\s+", header=None)
    t = pd.to_datetime(dict(year=h[10], month=h[11], day=h[12], hour=h[13], minute=h[14]), utc=True) + \
        pd.to_timedelta(h[15] / 100, unit="s")
    out.append(pd.DataFrame(dict(src="Hutchinson", time=t, lat=h[1], lon=h[2], ref_z=h[3], ref_z_bsl=h[3])))
    mo = pd.read_excel(FILES["Morton"])
    n0 = len(mo)
    mo = mo[mo.ERZ <= 10]
    n_erz = len(mo)
    fixed = np.isclose(mo.DEPTH, 7.0, atol=0.005)
    excl.append(dict(src="Morton", rule="ERZ > 10 km", n=n0 - n_erz))
    excl.append(dict(src="Morton", rule="depth exactly 7.00 km (fixed trial depth)", n=int(fixed.sum())))
    mo = mo[~fixed]
    t = pd.to_datetime(dict(year=mo.YEAR, month=mo.MONTH, day=mo.DAY, hour=mo.HOUR, minute=mo.MINUTE), utc=True) + \
        pd.to_timedelta(mo.SECOND, unit="s")
    sfk = BC.surface_km(mo.LAT.values, mo.LON.values)
    out.append(pd.DataFrame(dict(src="Morton", time=t.values, lat=mo.LAT.values, lon=mo.LON.values, ref_z=mo.DEPTH.values,
                                 ref_z_bsl=mo.DEPTH.values + np.clip(-sfk, 0, None),
                                 ref_region="unassigned", ref_plate=mo["PLATE DESIGNATION"].values)))
    a = pd.read_csv(FILES["ComCat"])
    a = a[a.type == "earthquake"] if "type" in a else a
    fx = (np.isclose(a.depth, 10.0, atol=0.005) | np.isclose(a.depth, 35.0, atol=0.005)) & \
        (a.depthError.isna() | (a.depthError == 0))
    excl.append(dict(src="ComCat", rule="fixed default depth 10.00 or 35.00 km without a depth error", n=int(fx.sum())))
    a = a[~fx]
    out.append(pd.DataFrame(dict(src="ComCat", time=pd.to_datetime(a.time, utc=True, format="ISO8601").values,
                                 lat=a.latitude.values, lon=a.longitude.values, ref_z=a.depth.values,
                                 ref_z_bsl=a.depth.values, ref_net=a.net.values, ref_id=a.id.values)))
    m = pd.read_csv(FILES["ComCatMT"])
    out.append(pd.DataFrame(dict(src="ComCatMT", time=pd.to_datetime(m.time, utc=True, format="ISO8601").values,
                                 lat=m.lat.values, lon=m.lon.values, ref_z=m.mt_depth.values, ref_z_bsl=m.mt_depth.values,
                                 ref_id=m.id.values, ref_mt_source=m.mt_source.values)))
    return out, excl


def main():
    c = pd.read_csv(CAT63, usecols=["ID", "time", "lat", "lon", "depth", "loc_source"], low_memory=False)
    nll = c[(c.loc_source.astype(str) == "nll3d") & c.depth.notna()].reset_index(drop=True)
    nll["t"] = pd.to_datetime(nll.time, utc=True, format="mixed")
    from n1a_common import read_blocks
    tile_ids = {int(b.split("\n", 1)[0].split()[1].split("_")[1]) for b in read_blocks(PROD_ROOT / "plan" / "obs" / f"{TILE}.obs")}
    B = np.c_[nll.lat, nll.lon, np.zeros(len(nll)), nll.t.astype("int64") / 1e9]
    refs, excl = references()
    pairs, inv = [], []
    for g in refs:
        src = g.src.iloc[0]
        g = g.dropna(subset=["lat", "lon", "time"]).reset_index(drop=True)
        tt = pd.to_datetime(g.time, utc=True)
        A = np.c_[g.lat, g.lon, np.zeros(len(g)), tt.astype("int64") / 1e9]
        mm, res = match_catalogs(A, B, temporal_win=10.0, spatial_win=50e3, distance="epicentral")
        p = g.iloc[mm[:, 0]].reset_index(drop=True).rename(columns=dict(lat="ref_lat", lon="ref_lon", time="ref_time"))
        p["ID"] = nll.ID.values[mm[:, 1]]
        p["dt_s"] = res[:, 3]
        p["dx_km"] = 111.19 * np.hypot(p.ref_lat - nll.lat.values[mm[:, 1]],
                                       (p.ref_lon - nll.lon.values[mm[:, 1]]) * np.cos(np.radians(p.ref_lat)))
        pt = p[p.ID.isin(tile_ids)].copy()
        inv.append(dict(src=src, reference_events=len(g), matched_to_v63_nll3d=len(p), pairs_in_tile=len(pt)))
        pairs.append(pt)
        log(f"{src}: {len(g)} events, {len(p)} matched to v6.3 nll3d, {len(pt)} in tile {TILE}")
    P = pd.concat(pairs, ignore_index=True)
    # Hutchinson seaward subset (reference seafloor below -2 km; N1a used earth_relief 30 s, here the merged surface)
    import b4_catalog as BC
    P["ref_surface_km"] = BC.surface_km(P.ref_lat.values, P.ref_lon.values)
    # compare the Hutchinson pairs with N1a's fixed pairs (same matcher, same catalog); seaward subset by N1a's rule
    # (earth_relief 30 s elevation at the Hutchinson epicentre below -2 km, column ref_elev of N1a's ref_pairs.csv)
    n1a = pd.read_csv("/wd4/mdenolle_depthfix/N/ref_pairs.csv")
    n1a = n1a[(n1a.src == "Hutchinson") & n1a.ID.isin(tile_ids)]
    mine = P[P.src == "Hutchinson"]
    same = set(zip(n1a.ID, n1a.ref_lat.round(5))) == set(zip(mine.ID, mine.ref_lat.round(5)))
    if not same:
        raise SystemExit("Hutchinson pairs differ from N1a's fixed pairs: stop and trace")
    el = dict(zip(n1a.ID, n1a.ref_elev))
    P["ref_elev_relief30s"] = [el.get(i) if s == "Hutchinson" else np.nan for i, s in zip(P.ID, P.src)]
    P["hutch_seaward"] = (P.src == "Hutchinson") & (P.ref_elev_relief30s < -2)
    # spikes: depth values held by >= 3 matched pairs of one reference
    sp = []
    for src, g in P.groupby("src"):
        vc = g.ref_z.round(2).value_counts()
        for v, n in vc[vc >= 3].items():
            sp.append(dict(src=src, depth_value=v, pairs=int(n)))
    spikes = pd.DataFrame(sp, columns=["src", "depth_value", "pairs"])
    P["spike"] = [((s, round(z, 2)) in set(zip(spikes.src, spikes.depth_value))) for s, z in zip(P.src, P.ref_z)]
    # near-OBS S-P: picked OBS within 5 km of the C0 it0 epicentre
    st = pd.read_csv("/wd4/mdenolle_depthfix/N/stations.csv").set_index("sta")
    obs = st[st.cls != "land"]
    from n1a_common import parse_event_hyp
    near = 0
    for f in sorted((SCR / "arms" / "C0" / "it0" / TILE).glob("loc.*_v4_*.grid0.loc.hyp")):
        e, a = parse_event_hyp(f)
        s = sorted({x["sta"] for x in a} & set(obs.index))
        if s:
            d = 111.19 * np.hypot(obs.loc[s].lat - e["lat"], (obs.loc[s].lon - e["lon"]) * np.cos(np.radians(e["lat"])))
            near += int(d.min() <= 5.0)
    inv.append(dict(src="near-OBS S-P", reference_events=None, matched_to_v63_nll3d=None, pairs_in_tile=near,
                    note="events with a picked OBS within 5 km of the C0 it0 epicentre; built only if >= 5"))
    P.to_csv(SCR / "ref_pairs.csv", index=False)
    pd.DataFrame(inv).to_csv(TAB / "reference_inventory.csv", index=False)
    pd.DataFrame(excl).to_csv(CHK / "reference_exclusions.csv", index=False)
    spikes.to_csv(CHK / "reference_spikes.csv", index=False)
    json_dump(dict(inventory=inv, exclusions=excl, spikes=sp, hutchinson_pairs_equal_n1a=bool(same),
                   n1a_hutchinson_pairs_in_tile=len(n1a), catalog=str(CAT63), catalog_md5=md5(CAT63),
                   files={k: dict(path=v, md5=md5(v)) for k, v in FILES.items()},
                   matcher="/wd1/mdenolle_data/paper_plan/tools/event_matching/event_matching.py",
                   matcher_md5=md5("/wd1/mdenolle_data/paper_plan/tools/event_matching/event_matching.py"),
                   matching="match_catalogs(distance='epicentral', temporal_win=10 s, spatial_win=50 km) against v6.3 nll3d"),
              CHK / "reference_pairs.json")
    log(f"pairs: {P.src.value_counts().to_dict()}; Hutchinson pairs equal to N1a's: {same}; near-OBS S-P events: {near}")


if __name__ == "__main__":
    main()
