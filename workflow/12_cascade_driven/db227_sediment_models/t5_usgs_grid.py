"""Thickness from the USGS seismic-reflection grid (Wong & Grim 2015, OFR 2015-1118) at the OBS sites; compared with GlobSed, corrections and Ps-P delays."""
import numpy as np, pandas as pd
from PIL import Image
from pyproj import Transformer
from scipy.stats import spearmanr, theilslopes
O="/wd1/mdenolle_data/paper_plan/sediment_models_1219/"; T="/wd4/mdenolle_sediment_surveys/downloads/usgs_ofr2015_1118/cowthkg_tif/cowthkg.tif"
a=np.array(Image.open(T)).astype(float); a[a<-1e10]=np.nan; X0,Y0=-125563.2853669158,5368467.3152317721; tr=Transformer.from_crs(4326,32610,always_xy=True)
def grid(lon,lat):
    x,y=tr.transform(np.asarray(lon),np.asarray(lat)); j=np.round((x-X0)/1000).astype(int); i=np.round((Y0-y)/1000).astype(int); ok=(i>=0)&(i<a.shape[0])&(j>=0)&(j<a.shape[1]); r=np.full(len(x),np.nan); r[ok]=a[i[ok],j[ok]]; return r
rng=np.random.default_rng(23)
def sc(y,t):
    ok=np.isfinite(y)&np.isfinite(t); y,t=y[ok],t[ok]; n=len(y)
    if n<10: return dict(n=n)
    b=[spearmanr(y[k],t[k])[0] for k in (rng.integers(0,n,n) for _ in range(2000))]; s=theilslopes(y,t); q=np.nanpercentile(b,[2.5,97.5]); return dict(n=n,rho=spearmanr(y,t)[0],lo=q[0],hi=q[1],slope=s[0],sl_lo=s[2],sl_hi=s[3])
if __name__=="__main__":
    g=pd.read_csv(O+"sites_regions.csv",index_col=0); h=pd.read_csv(O+"sites_rychert.csv",index_col=0)
    for d in (g,h): d["usgs_m"]=grid(d.lon,d.lat)
    g.to_csv(O+"sites_regions_usgs.csv"); h.to_csv(O+"sites_rychert_usgs.csv"); dg=-g.elev_km; dh=-h.elev_km
    ok=g.usgs_m.notna(); print("sites",len(g),"on the grid",ok.sum(),"| Ps-P sites",len(h),"on the grid",h.usgs_m.notna().sum())
    print("USGS minus GlobSed (m) median, 5-95 %:",np.round(np.nanpercentile(g.usgs_m-g.globsed_m,[50,5,95]),0),"rank",round(spearmanr(g.usgs_m[ok],g.globsed_m[ok])[0],2)); R=[]
    for nm,d,y,m in (("C all",g,g.C,ok),("C water>=2km",g,g.C,ok&(dg>=2)),("C water<2km",g,g.C,ok&(dg<2)),("PsP all",h,h.lit_rychert_dT_s,h.usgs_m.notna()),("PsP water>=2km",h,h.lit_rychert_dT_s,h.usgs_m.notna()&(dh>=2))):
        for t in ("usgs_m","globsed_m"): R.append(dict(data=nm,thickness=t,**sc(y[m].values,d[t][m].values/1000)))
    for t in ("v0.4.2","v0.5.2","v0.5.3-B"):
        c=[k for k in g.columns if k.startswith(t) and k.endswith("|SP5")]
        for k in c: R.append(dict(data="model "+k,thickness="usgs_m",**sc(g[k][ok].values,g.usgs_m[ok].values/1000)))
    R=pd.DataFrame(R); R.to_csv(O+"scores_usgs.csv",index=False); print(R.round(2).to_string(index=False)); rc=[c for c in g.columns if c.lower() in ("region","reg")]; print(rc)
    if rc: print(g.groupby(rc[0])[["usgs_m","globsed_m","C"]].median().round(2))
