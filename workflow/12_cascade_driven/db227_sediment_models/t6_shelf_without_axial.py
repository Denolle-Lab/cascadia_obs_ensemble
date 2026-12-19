"""Correction: the class 'shelf/slope OBS' is set by water depth and held the 9 Axial sites (1.5 km deep, on the ridge). Scores again with Axial apart."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, theilslopes
O="/wd1/mdenolle_data/paper_plan/sediment_models_1219/"; g=pd.read_csv(O+"sites_regions_usgs.csv",index_col=0); rng=np.random.default_rng(31); mad=lambda v:1.4826*np.median(abs(v-np.median(v)))
G={"shelf and slope":g.reg.str.startswith("shelf"),"shelf and slope plus Axial (old class)":g.cls=="shelf/slope OBS","Axial":g.reg=="Axial","deep water":~g.reg.str.startswith("shelf")&(g.reg!="Axial")}; R=[]
for k,m in G.items():
    for t in ("v0.3.1|SP5","v0.4.1|SP5","v0.4.2|SP5","v0.5.2|SP5","v0.5.3-A|SP5","v0.5.3-B|SP5","v0.5.3-fast|SP5","globsed_m"):
        q=g[m&g.C.notna()&g[t].notna()]; a=q.C.values; x=q[t].values/(1000 if t=="globsed_m" else 1); n=len(a)
        if n<12: continue
        b=np.array([(spearmanr(a[i],x[i])[0],mad(a[i]-x[i])-mad(a[i])) for i in (rng.integers(0,n,n) for _ in range(2000))]); s=theilslopes(a,x); p=np.nanpercentile(b,[2.5,97.5],axis=0)
        R.append(dict(group=k,model=t,n=n,rho=spearmanr(a,x)[0],lo=p[0,0],hi=p[1,0],slope=s[0],sl_lo=s[2],sl_hi=s[3],mad_data=mad(a),mad_after=mad(a-x),d_lo=p[0,1],d_hi=p[1,1]))
R=pd.DataFrame(R); R.to_csv(O+"scores_shelf_corrected.csv",index=False); print(R.round(2).to_string(index=False)); print(g.groupby("reg")[["C","v0.4.2|SP5","v0.5.3-B|SP5"]].agg(["median","count"]).round(2).to_string())
