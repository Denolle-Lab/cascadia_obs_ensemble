"""Survey thickness (reflection, refraction, drilling) at OBS sites within 10 km, against the two grids, the measured Ps-P delays, the S-P corrections and the models. Rule of RULES.md: surveys within 10 km; the nearest point of each source."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, theilslopes
from pyproj import Geod
import t5_usgs_grid as U
O="/wd1/mdenolle_data/paper_plan/sediment_models_1219/"; G=Geod(ellps="WGS84"); p=pd.read_csv("/wd4/mdenolle_sediment_surveys/survey_points.csv"); rng=np.random.default_rng(41)
p["src"]=p.key.str.replace(r"^(dsdp|odp|iodp)\w*",lambda m:m.group(0),regex=True); p["m"]=p.thickness_km*1000; p["from_twt"]=p.m.isna()&p.twt_s.notna()
tz=lambda t: 1000*(1.4*(t/2)+0.5*(t/2)**2)   # km relation of the USGS report read with the quadratic term in km
q=p[p.m.notna()].copy(); q["usgs"]=U.grid(q.lon,q.lat)
import xarray as xr
g=xr.open_dataset("/wd1/mdenolle_data/external_geo/globsed_v3/extract/GlobSed-v3.nc"); v=[k for k in g.data_vars][0]; la=[c for c in g.coords if "lat" in c.lower() or c=="y"][0]; lo=[c for c in g.coords if "lon" in c.lower() or c=="x"][0]
gl=lambda lon,lat: g[v].interp({lo:xr.DataArray(np.asarray(lon),dims="k"),la:xr.DataArray(np.asarray(lat),dims="k")}).values
q["globsed"]=gl(q.lon,q.lat); print("points with thickness",len(q),q.key.value_counts().head(12).to_dict())
for k,s in [("all",q)]+list(q.groupby("method")):
    for c in ("usgs","globsed"):
        z=s[s[c].notna()]
        if len(z)>4: print(f"{k:16s} {c:8s} n={len(z):3d} rank {spearmanr(z.m,z[c])[0]:+.2f} median grid/survey {np.median(z[c]/z.m):.2f} [5-95 % {np.percentile(z[c]/z.m,5):.2f},{np.percentile(z[c]/z.m,95):.2f}]")
q.to_csv(O+"survey_points_with_grids.csv",index=False)
def near(d):
    out=[]
    for n,r in d.iterrows():
        a=G.inv(np.full(len(q),r.lon),np.full(len(q),r.lat),q.lon.values,q.lat.values)[2]/1000; j=np.argmin(a); out.append((q.m.values[j],a[j],q.key.values[j],q.method.values[j]) if a[j]<=10 else (np.nan,a[j],"",""))
    return pd.DataFrame(out,index=d.index,columns=["survey_m","survey_km","survey_key","survey_method"])
def sc(y,t):
    ok=np.isfinite(y)&np.isfinite(t); y,t=y[ok],t[ok]; n=len(y)
    if n<10: return f"n={n} (too few)"
    b=[spearmanr(y[k],t[k])[0] for k in (rng.integers(0,n,n) for _ in range(2000))]; s=theilslopes(y,t); a=np.nanpercentile(b,[2.5,97.5]); return f"n={n} rho {spearmanr(y,t)[0]:+.2f} [{a[0]:+.2f},{a[1]:+.2f}] slope {s[0]:+.2f} [{s[2]:+.2f},{s[3]:+.2f}]"
for nm,f,y in (("Ps-P delay","sites_rychert_usgs.csv","lit_rychert_dT_s"),("S-P correction","sites_regions_usgs.csv","C")):
    d=pd.read_csv(O+f,index_col=0); d=d.join(near(d)); d.to_csv(O+f.replace("_usgs","_surveys")); m=d.survey_m.notna(); print(f"\n{nm}: sites {len(d)}, with a survey point within 10 km {m.sum()}", d.survey_key[m].value_counts().to_dict())
    print("  survey thickness (km)",sc(d[y][m].values,d.survey_m[m].values/1000))
    for c in ("usgs_m","globsed_m"): print("  same sites,",c,sc(d[y][m].values,d[c][m].values/1000))
    for c in ("v0.4.2|SP5","v0.5.3-B|SP5"): print("  same sites, model",c,sc(d[y][m].values,d[c][m].values),"| model against survey thickness",sc(d[c][m].values,d.survey_m[m].values/1000))
