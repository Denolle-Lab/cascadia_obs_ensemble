"""Cross-check of digitised survey points against printed values nearby; thickness-to-delay rate of Zhu et al. 2020 (printed table)."""
import numpy as np, pandas as pd
from pyproj import Geod
from scipy.stats import theilslopes
O="/wd1/mdenolle_data/paper_plan/sediment_models_1219/"; G=Geod(ellps="WGS84"); q=pd.read_csv(O+"survey_points_with_grids.csv"); pr=q[q.value_origin.str.contains("printed")]; print("printed",len(pr),"read from a figure",(q.value_origin=="read from a figure").sum(),"data file",(q.value_origin=="data file").sum())
for k in ("han2016","han2018","rathnayaka2019","p138bzra"):
    r=[]
    for _,a in q[q.key==k].iterrows():
        d=G.inv(np.full(len(pr),a.lon),np.full(len(pr),a.lat),pr.lon.values,pr.lat.values)[2]/1000; j=d.argmin()
        if d[j]<=5: r.append((a.m/pr.m.values[j],pr.key.values[j]))
    if r: v=np.array([x[0] for x in r]); print(f"{k}: {len(v)} points within 5 km of a printed value, ratio median {np.median(v):.2f} [5-95 % {np.percentile(v,5):.2f}, {np.percentile(v,95):.2f}]",pd.Series([x[1] for x in r]).value_counts().to_dict())
s=pd.read_csv("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/P/sediment_delay_literature.csv"); z=s[(s.paper_key=="zhu2020")&(s.quantity=="Ps-P")].copy(); z["v"]=pd.to_numeric(z.value,errors="coerce"); pz=q[q.key=="zhu2020"]
z["H"]=[(lambda d: pz.m.values[d.argmin()]/1000 if d.min()<.2 else np.nan)(G.inv(np.full(len(pz),a.lon),np.full(len(pz),a.lat),pz.lon.values,pz.lat.values)[2]/1000) for _,a in z.iterrows()]
t=z[["v","H","lat","lon"]].dropna(); t.to_csv(O+"zhu_delay_thickness.csv",index=False); sl=theilslopes(t.v,t.H); r=(t.v/t.H)[t.H>.2]; print("Zhu 2020 printed table: sites",len(t),"slope s/km",np.round(sl[0],2),np.round(sl[2:],2),"| ratio delay/thickness median",round(r.median(),2),"n",len(r)); a=t[t.H>=2]; print("  thickness >= 2 km: n",len(a),"median delay",round(a.v.median(),2),"median thickness",round(a.H.median(),2))
g=q[q.usgs.notna()]; rg=np.random.default_rng(3); c=(g.lat//.5).astype(int)*1000+(g.lon//.5).astype(int); u=c.unique(); b=[np.median(np.concatenate([(g.usgs/g.m).values[c==k] for k in rg.choice(u,len(u))])) for _ in range(1000)]; print("USGS grid / survey: median",round((g.usgs/g.m).median(),2),np.round(np.percentile(b,[2.5,97.5]),2),"blocks",len(u))
for lo,hi in ((0,.3),(.3,1),(1,2),(2,4)): k=(g.m/1000>=lo)&(g.m/1000<hi); print(f"  {lo}-{hi} km: n {k.sum()} ratio {(g.usgs/g.m)[k].median():.2f}; globsed {(g.globsed/g.m)[k].median():.2f}")
h=pd.read_csv(O+"sites_rychert_usgs.csv",index_col=0); h=h[h.usgs_m.notna()]; f=(g.usgs/g.m).median(); sl=theilslopes(h.lit_rychert_dT_s,h.usgs_m/1000/f); print("Ps-P against grid thickness corrected by the surveys: s/km",np.round(sl[0],2),np.round(sl[2:],2))
