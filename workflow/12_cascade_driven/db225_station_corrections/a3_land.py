"""Land stations: local S-P correction against the vertical S-P time of the top kilometres in the CRESCENT Gen0 shear model."""
import numpy as np, pandas as pd, xarray as xr; from scipy.stats import spearmanr, theilslopes; from scipy.spatial import cKDTree
H="/home/mdenolle/cascadia_obs_ensemble/data/tomography/"; O="/wd1/mdenolle_data/paper_plan/station_corrections_1218/"; d=pd.read_csv(O+"corrections_table.csv",index_col=0); d=d[(d.nP>=50)&(d.nS>=50)&d.lat.notna()].copy(); d["SP"]=d.S-d.P
def tsp(f,var,zmax,d):
    g=xr.open_dataset(H+f)[var]; z=np.arange(0,zmax+.01,.25); out=np.full(len(d),np.nan)
    v=g.interp(latitude=xr.DataArray(d.lat.values,dims="s"),longitude=xr.DataArray(d.lon.values,dims="s"),depth=z).transpose("s","depth").values; v=np.where((v<.2)|~np.isfinite(v),np.nan,v)
    vp=0.9409+2.0947*v-0.8206*v**2+0.2683*v**3-0.0251*v**4      # Brocher (2005)
    t=1/v-1/vp; return np.where(np.isfinite(t).sum(1)>.8*len(z),np.nanmean(t,1)*zmax,np.nan),np.where(np.isfinite(v[:,:9]).any(1),np.nanmean(v[:,:9],1),np.nan)
q=d[~d.obs].copy(); xy=np.c_[(q.lon+123)*111.19*np.cos(np.radians(45)),(q.lat-45)*111.19]; T=cKDTree(xy)
def loc(v,R):
    o=np.full(len(v),np.nan)
    for i,n in enumerate(T.query_ball_point(xy,R)):
        n=[j for j in n if j!=i and np.isfinite(v[j])]
        if len(n)>=4 and np.isfinite(v[i]): o[i]=v[i]-np.median(v[n])
    return o
for f,var in (("CRESCENT_Gen0.nc","Vs"),("Delph2018.nc","vs")):
    for zm in (3,5,10):
        t,v2=tsp(f,var,zm,q); q[f"{f[:4]}_{zm}"]=t; r=pd.DataFrame(dict(a=q.SP.values,t=t)).dropna(); s=theilslopes(r.a,r.t); m=f"{f[:8]} top {zm} km raw n={len(r)} rho={spearmanr(r.a,r.t)[0]:+.2f} slope={s[0]:+.2f} [{s[2]:+.2f},{s[3]:+.2f}]"
        for R in (60,100,150):
            r=pd.DataFrame(dict(a=loc(q.SP.values,R),t=loc(t,R))).dropna(); s=theilslopes(r.a,r.t); m+=f" | {R} km n={len(r)} rho={spearmanr(r.a,r.t)[0]:+.2f} slope={s[0]:+.2f} [{s[2]:+.2f},{s[3]:+.2f}]"
        print(m)
    q[f"{f[:4]}_vs2"]=v2
# co-located land stations (same place within 1 km): how repeatable is S-P
pr=[(i,j) for i,j in T.query_pairs(1.0)]; dd=np.array([abs(q.SP.values[i]-q.SP.values[j]) for i,j in pr]); dP=np.array([abs(q.P.values[i]-q.P.values[j]) for i,j in pr]); print("land pairs within 1 km",len(pr),"median |dSP| %.2f 90%% %.2f ; median |dP| %.2f"%(np.median(dd),np.percentile(dd,90),np.median(dP))); print([(q.index[i],q.index[j],round(x,2)) for (i,j),x in zip(pr,dd)][:30])
B={"Seattle and Tacoma basins":(47.0,47.95,-122.9,-121.95),"Willapa Bay and Grays Harbor":(46.4,47.3,-124.2,-123.4),"Willamette Valley and Portland":(44.0,45.8,-123.4,-122.4),"Olympic core":(47.4,48.1,-124.3,-123.1),"Klamath Mountains":(41.0,42.9,-124.2,-122.7),"Franciscan, Cape Mendocino":(39.5,40.9,-124.5,-123.2),"High Cascades":(42.0,48.9,-122.3,-121.2),"Oregon Coast Range (Siletzia)":(43.0,45.9,-124.2,-123.3)}
rng=np.random.default_rng(3)
for k,(a,b,c,e) in B.items():
    s=q[q.lat.between(a,b)&q.lon.between(c,e)]; bs=[np.median(rng.choice(s.SP.values,len(s))) for _ in range(2000)]; print(f"{k:34s} n={len(s):3d} S-P {s.SP.median():+.2f} [{np.percentile(bs,2.5):+.2f},{np.percentile(bs,97.5):+.2f}] P {s.P.median():+.2f} S {s.S.median():+.2f}  Vs top 2 km CRESCENT {s.CRES_vs2.median():.2f}")
q.to_csv(O+"land_table.csv")
