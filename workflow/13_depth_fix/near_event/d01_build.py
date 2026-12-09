"""D1 step 1: event and arrival tables at independent reference positions.

Reuses VW1-B work tables (production it0 picks of v6.3 in v0.5.2; reference matches by I. McBrearty's matcher,
epicentral, 10 s / 50 km; ComCat joined by ID). Adds the Blanco local OBS catalogs (Lange 2026, Ren 2023) from the
shelf_regions matches (same matcher, D-B171), as secondary references. Keeps reference events with dx <= 20 km and at
least one OBS arrival (VW1-B kept only events with a margin-OBS arrival).
Classes: land; OBS shelf/slope landward of the deformation front (< 2.0 km bsl); OBS shallow seaward (< 2.0 km, ridge
crests); deep OBS (>= 2.0 km). Regions: Nootka-Explorer, WA/OR margin, Blanco, Gorda/Mendocino (others kept, labelled).
ComCat depth flags: fixed or operator-assigned depths; datum era (geoid datum from 2015-10-07, model datum before).
Writes WORK/events.parquet (one row per reference and event) and WORK/arrivals.parquet (one row per arrival)."""
import numpy as np
import pandas as pd

from common import MASTER, OPASSIGNED, SHELF, VB, WORK, proj

W = VB / "work"


def main():
    H = pd.read_parquet(W / "it0_hyp.parquet")
    A = pd.read_parquet(W / "it0_arr.parquet")
    R = pd.read_parquet(W / "refs_matched.parquet")
    R["group"] = np.where(R.src.str.startswith("ComCat"), "ComCat", R.src)
    m = pd.read_parquet(MASTER, columns=["ID", "region", "mag_61", "mag_cc", "time_61", "comcat_id", "surface_km", "dist_min"])
    # Blanco local OBS catalogs (secondary references) from the shelf_regions matches
    S = pd.read_csv(SHELF / "out" / "matches.csv")
    S = S[S.ref_src.isin(["Lange2026", "Ren2023"])]
    S = pd.DataFrame(dict(src=S.ref_src, ref_lat=S.ref_lat, ref_lon=S.ref_lon, z_bsl=S.ref_z_bsl, ID=S.ID,
                          ref_ot=pd.to_datetime(S.ref_time, utc=True, format="ISO8601").astype("int64") / 1e9, dx_km=S.dx_km, group=S.ref_src))
    R = pd.concat([R, S], ignore_index=True)
    print("references matched (all dx):", R.src.value_counts().to_dict())
    # station classes (shelf_regions station_class: obs flag and landward-of-front)
    sc = pd.read_csv(SHELF / "out" / "station_class.csv").drop_duplicates("sta").set_index("sta")
    st = A.drop_duplicates("sta")[["sta", "sx", "sy", "sz"]].set_index("sta")
    st = st.join(sc[["obs", "landward_of_front"]], how="left")
    miss = st.obs.isna()
    print("stations without a shelf_regions class:", int(miss.sum()), "(classified by depth only)")
    st.loc[miss, "obs"] = st.loc[miss, "sz"] > 0.1
    st.loc[miss, "landward_of_front"] = True
    obs = st.obs.astype(bool); lw = st.landward_of_front.astype(bool)
    st["cls"] = np.select([~obs, obs & (st.sz >= 2.0), obs & lw, obs & ~lw], ["land", "deep", "shelfslope", "shallowseaward"], "land")
    print("station classes:", st.cls.value_counts().to_dict())
    A = A.join(st[["cls"]], on="sta")
    # events: dx <= 20 km, at least one OBS arrival
    has_obs = set(A.ID[A.cls != "land"])
    R = R[(R.dx_km <= 20) & R.ID.isin(has_obs) & R.ID.isin(set(H.ID[H.located]))].reset_index(drop=True)
    R = R.merge(m, on="ID", how="left")
    # region
    reg = np.select([R.region.isin(["Blanco"]), R.region.isin(["Gorda", "Mendocino"]),
                     (R.src == "Hutchinson2023") | R.region.isin(["Explorer"]) |
                     (R.region.isin(["Offshore forearc", "JdF ridge/plate"]) & (R.ref_lat >= 48.5)),
                     R.region.isin(["Offshore forearc", "JdF ridge/plate"]),
                     R.region.isin(["Axial", "Endeavour"])],
                    ["Blanco", "Gorda/Mendocino", "Nootka-Explorer", "WA/OR margin", "ridge"], "onshore")
    R["reg"] = reg
    # ComCat depth flags
    op = pd.read_csv(OPASSIGNED)
    op_ids = set(op.event_id[op.prop_depth_type.astype(str).str.lower().str.contains("operator")])
    cc = R.group == "ComCat"
    R["zfix"] = cc & ((R.z_bsl.sub(10.0).abs() < 1e-6) | (R.z_bsl.sub(5.0).abs() < 1e-6) & (R.src == "ComCat_us")
                      | (R.zerr == 0) | (R.zerr >= 30) | R.comcat_id.isin(op_ids))
    t = pd.to_datetime(R.time_61, errors="coerce", utc=True, format="ISO8601")
    R["cc_era"] = np.where(~cc, "", np.where(t < pd.Timestamp("2015-10-07", tz="UTC"), "model-datum", "geoid"))
    R["mag"] = R.mag_cc.where(cc & R.mag_cc.notna(), R.mag_61)
    x, y = proj()(R.ref_lon.values, R.ref_lat.values)
    R["rx"] = x / 1000; R["ry"] = y / 1000
    h = H.set_index("ID").loc[R.ID]
    R["it0_x"] = h.x.values; R["it0_y"] = h.y.values; R["it0_z"] = h.z.values; R["it0_ot"] = h.ot.values
    R["key"] = np.arange(len(R))
    print("events kept (dx <= 20 km, >= 1 OBS arrival):", R.group.value_counts().to_dict())
    print(pd.crosstab(R.reg, R.group))
    print("ComCat fixed/operator depths:", int(R.zfix.sum()), "of", int(cc.sum()))
    R.to_parquet(WORK / "events.parquet")
    Ak = A[A.ID.isin(set(R.ID))].copy()
    print("arrivals of kept events:", len(Ak), " w == 0:", int((Ak.w <= 0).sum()))
    Ak.to_parquet(WORK / "arrivals.parquet")
    st.to_parquet(WORK / "stations.parquet")


if __name__ == "__main__":
    main()
