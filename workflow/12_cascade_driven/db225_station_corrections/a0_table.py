"""One table: McBrearty's P and S station corrections with coordinates, our own station terms, sediment thickness and measured sediment delays."""
import numpy as np, pandas as pd, xarray as xr
W="/wd1/mdenolle_data/"; H="/home/mdenolle/cascadia_obs_ensemble/data/"; O=W+"paper_plan/station_corrections_1218/"
d=pd.read_csv(H+"station_corrections.txt",skipinitialspace=True); d.columns=["station","P","S"]; d["station"]=d.station.str.strip(); d=d[(d.P!=0)|(d.S!=0)]
b=pd.read_csv(W+"tomo_v1/b1_dataset/stations.csv").set_index("station"); t=pd.read_csv(W+"tomo_v1/checks/pick_timing_v6/inputs/stations.csv").set_index("station")
d=d.set_index("station"); d["lat"]=b.lat.reindex(d.index).fillna(t.lat.reindex(d.index)); d["lon"]=b.lon.reindex(d.index).fillna(t.lon.reindex(d.index)); d["elev_km"]=b.elevation_km.reindex(d.index).fillna(-t.z_km.reindex(d.index))
for f in ("v0.5","x"): pass
a=pd.read_csv(W+"tomo_v1/b1_dataset/station_terms_analysis.csv").set_index("station"); d["own_P"]=a.term_P.reindex(d.index); d["own_S"]=a.term_S.reindex(d.index)
v=pd.read_csv(W+"catalog_v6/v6.3_staging/station_terms_v6.3.in",sep=r"\s+",header=None,names=["k","station","ph","n","term"]); v=v.pivot(index="station",columns="ph",values="term"); d["v63_P"]=v.P.reindex(d.index); d["v63_S"]=v.S.reindex(d.index)
n=pd.read_csv(H+"tomo_v1/obs_check/obs_near_station_S_terms_p1.csv").set_index("station"); d["near_S"]=n.S_static_proposed.reindex(d.index)
p=pd.read_csv(H+"catalog_v4B/Cascadia_picks_ver_2.csv",skipinitialspace=True,usecols=["station","phase"]).groupby(["station","phase"]).size().unstack(fill_value=0); d["nP"]=p.P.reindex(d.index); d["nS"]=p.S.reindex(d.index)
g=xr.open_dataset(W+"external_geo/globsed_v3/extract/GlobSed-v3.nc"); z=g[[k for k in g.data_vars if g[k].ndim==2][0]]; print(g); la,lo=[k for k in z.dims if "lat" in k.lower() or k=="y"][0],[k for k in z.dims if "lon" in k.lower() or k=="x"][0]
ok=d.lat.notna(); d.loc[ok,"globsed_m"]=z.interp({la:xr.DataArray(d.lat[ok].values),lo:xr.DataArray(d.lon[ok].values)}).values
s=pd.read_csv(W+"paper_plan/distill/runs/cascadia/20261208-depth-fix/P/sediment_delays.csv"); s.index=s.station+"."+s.network
for c in ("cls","setting","plate","psp_flag","psp_tS_s","psp_tS_lo_s","psp_tS_hi_s","psp_tP_s","psp_H_model_km","tS_hv_k_s","lit_rychert_dT_s","lit_rychert_tS_s","lit_zhu_tS_s","water_depth_km","w1_b_tS_2","plate_boundary_dist_km"): d[c]=s[c].reindex(d.index)
d["obs"]=d.elev_km<-0.02; d.to_csv(O+"corrections_table.csv"); print(len(d),"with coordinates",int(ok.sum()),"seafloor",int(d.obs.sum()),"missing",d.index[~ok].tolist())
