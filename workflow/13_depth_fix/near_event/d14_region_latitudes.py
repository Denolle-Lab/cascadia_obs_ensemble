"""D1 revision 2 (VLD2-B, EL-138): latitude labels for the D1 regions. Read-only: no residual, grid or fit is computed.

The D1 regions were named from the region-config units (d01_build.py): "WA/OR margin" is the "Offshore forearc" and
"JdF ridge/plate" units south of 48.5 N, "Gorda/Mendocino" the "Gorda" and "Mendocino" units. This script reports,
for every set a D1 statistic used, the reference-event and station latitudes, so each D1 statement can be labelled
by the latitudes that carry it (VLD2-B, EL-138).

Sets:
  events      every D1 reference event of a region (dz fits, swap fits, origin-time tables);
  pattern     events and stations per region x station class x phase x distance bin (pattern tables, d12);
  margin      d13 sets: deep-water OBS, S, margin sources (solid top <= 2 km) and deep-water sources, near < 30 km and
              far 70-150 km (within-event decay, S-P tests);
  stations    the per-station contrast sets of d10 (station_S_per_station.csv) and the absorbed set (< 50 km, >= 3
              events per station).
Writes RES/tables/region_latitudes.csv and RES/tables/station_set_latitudes.csv (private; not for git)."""
import numpy as np
import pandas as pd

from common import RES, WORK, proj

T = RES / "tables"
REGS = ["Nootka-Explorer", "WA/OR margin", "Blanco", "Gorda/Mendocino"]
BINS = [0, 30, 70, 150, 1e4]; BL = ["0-30", "30-70", "70-150", ">=150"]
NORTH = 42.0          # latitude north of which a path or station is outside the Mendocino-Gorda segment (VLD2-B t6)


def q(s, p):
    s = pd.Series(s).dropna()
    return float(np.percentile(s, p)) if len(s) else np.nan


def latrow(ev_lat, st_lat=None):
    d = dict(ev_lat_min=q(ev_lat, 0), ev_lat_p05=q(ev_lat, 5), ev_lat_p50=q(ev_lat, 50), ev_lat_p95=q(ev_lat, 95),
             ev_lat_max=q(ev_lat, 100), n_ev_lat_gt_42=int((pd.Series(ev_lat) > NORTH).sum()))
    if st_lat is not None:
        d.update(sta_lat_p05=q(st_lat, 5), sta_lat_p50=q(st_lat, 50), sta_lat_p95=q(st_lat, 95),
                 n_arr_sta_lat_gt_42=int((pd.Series(st_lat) > NORTH).sum()))
    return d


def main():
    E = pd.read_parquet(WORK / "fits.parquet", columns=["key", "ID", "reg", "region", "ref_lat"]).drop_duplicates("key")
    S = pd.read_parquet(WORK / "stations.parquet").reset_index()[["sta", "sx", "sy"]].drop_duplicates("sta")
    lon, lat = proj()(S.sx.values * 1000, S.sy.values * 1000, inverse=True)
    S["sta_lat"] = lat; S["sta_lon"] = lon
    slat = S.set_index("sta").sta_lat
    R = pd.read_parquet(WORK / "resid.parquet", columns=["key", "ID", "sta", "pha", "cls", "epi_km", "reg", "solid_top"])
    R = R[R.reg.isin(REGS)].merge(E[["key", "ref_lat"]], on="key")
    R["sta_lat"] = slat.reindex(R.sta).values
    R["db"] = pd.cut(R.epi_km, BINS, labels=BL, right=False)
    out = []
    # events
    for reg, g in E[E.reg.isin(REGS)].groupby("reg"):
        r = dict(set="events", reg=reg, cls="", pha="", src="", bin="", n_ev=g.key.nunique(), n_arr=np.nan,
                 units=str(g.region.value_counts().to_dict()))
        r.update(latrow(g.ref_lat)); out.append(r)
    # pattern cells
    for (reg, cl, ph, db), g in R[R.cls.isin(["deep", "shelfslope", "land"])].groupby(["reg", "cls", "pha", "db"], observed=True):
        r = dict(set="pattern", reg=reg, cls=cl, pha=ph, src="", bin=db, n_ev=g.key.nunique(), n_arr=len(g), units="")
        r.update(latrow(g.drop_duplicates("key").ref_lat, g.sta_lat)); out.append(r)
    # d13 margin and deep-water source sets, deep-water OBS, S
    M = R[(R.cls == "deep") & (R.pha == "S")].copy()
    M["src"] = np.where(M.solid_top > 2, "deep-water", "margin")
    for (reg, src), g in M.groupby(["reg", "src"]):
        for lab, sel in [("near <30", g.epi_km < 30), ("far 70-150", (g.epi_km >= 70) & (g.epi_km < 150))]:
            h = g[sel]
            r = dict(set="margin_d13", reg=reg, cls="deep", pha="S", src=src, bin=lab, n_ev=h.key.nunique(),
                     n_arr=len(h), units="")
            r.update(latrow(h.drop_duplicates("key").ref_lat, h.sta_lat)); out.append(r)
    O = pd.DataFrame(out)
    O.round(3).to_csv(T / "region_latitudes.csv", index=False)
    # station sets (d10)
    P = pd.read_csv(T / "station_S_per_station.csv")
    P["sta_lat"] = slat.reindex(P.sta).values
    st = []
    for (b, cl, reg), g in P.groupby(["binning", "cls", "reg"]):
        u = g.drop_duplicates("sta")
        st.append(dict(set="contrast", binning=b, cls=cl, reg=reg, n_sta=len(u), sta_lat_min=u.sta_lat.min(),
                       sta_lat_p50=u.sta_lat.median(), sta_lat_max=u.sta_lat.max(),
                       n_sta_lat_gt_42=int((u.sta_lat > NORTH).sum()), stations=" ".join(sorted(u.sta))))
    A = R[R.cls.isin(["shelfslope", "deep"]) & (R.pha == "S") & (R.epi_km < 50)]
    A = A.sort_values("key").drop_duplicates(["ID", "sta", "pha"])
    for (cl, reg), g in A.groupby(["cls", "reg"]):
        n = g.groupby("sta").ID.nunique()
        u = n[n >= 3].index
        la = slat.reindex(u)
        st.append(dict(set="absorbed", binning="lt50_min3", cls=cl, reg=reg, n_sta=len(u), sta_lat_min=la.min(),
                       sta_lat_p50=la.median(), sta_lat_max=la.max(), n_sta_lat_gt_42=int((la > NORTH).sum()),
                       stations=" ".join(sorted(u))))
    ST = pd.DataFrame(st)
    ST.round(3).to_csv(T / "station_set_latitudes.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_colwidth", 60)
    print(O[O.set != "pattern"].round(2).to_string())
    print(O[(O.set == "pattern") & (O.cls != "land") & (O.pha == "S")].drop(columns=["units", "src"]).round(2).to_string())
    print(ST.drop(columns=["stations"]).round(2).to_string())


if __name__ == "__main__":
    main()
