"""Feasibility look (2026-12-19): can our depths put an earthquake above or below the oceanic Moho? Label = published catalog, in events matched to it.
Moho = 6 km below the seafloor (oceanic crust west of the trench). Area under the ROC curve: 0.5 = no skill, 1 = perfect. Intervals: bootstrap over days."""
import numpy as np, pandas as pd, geopandas as gp
D="/wd1/mdenolle_data/paper_plan/catalog_compare_1214/data/B/"; rng=np.random.default_rng(1); M=6.0
def auc(x,y):
    r=pd.Series(x).rank().values; n1=y.sum(); n0=len(y)-n1; return np.nan if min(n1,n0)<5 else (r[y].sum()-n1*(n1+1)/2)/(n1*n0)
def ci(x,y,day,B=400):
    u,k=np.unique(day,return_inverse=True); ix=[np.where(k==i)[0] for i in range(len(u))]; o=[]
    for _ in range(B):
        j=np.concatenate([ix[i] for i in rng.integers(0,len(u),len(u))]); o.append(auc(x[j],y[j]))
    return np.nanpercentile(o,[2.5,97.5])
rows=[]
for ref,reading in (("lange","bsl"),("lange","bsf"),("ren","bsf"),("hutchinson","bsl"),("gong","bsl"),("morton","bsl"),("niksejel","bsf")):
    d=pd.read_parquet(D+f"match_{ref}.parquet"); off=d.sf_bsl>1.6                                   # oceanic side only (deeper than 1.6 km)
    d=d[off&(d.depth_ok|(ref=="ren"))].copy(); d["zr"]=d.dep-d.sf_bsl if reading=="bsl" else d.dep
    d["day"]=(d.t//86400).astype(int)
    for reg,g in d.groupby("region"):
        for nm,col,sf in (("v4B","v4b_zA","v4b_sf_bsl"),("v6.3","v63_z","v63_sf_bsl")):
            q=g[g[col].notna()].copy(); q["z"]=q[col]-q[sf]
            for lab,s in (("all",q),("OBS <15 km",q[q.d_obs<15])):
                for zone,w in (("all",s),("2 km away from Moho",s[(s.zr-M).abs()>2])):
                    y=(w.zr>M).values
                    if min(y.sum(),(~y).sum())<15: continue
                    x=w.z.values; a=auc(x,y); lo,hi=ci(x,y,w.day.values); 
                    ba=((x[y]>M).mean()+(x[~y]<=M).mean())/2
                    rows.append((ref,reading,reg,nm,lab,zone,len(w),round(100*y.mean()),round(100*(x>M).mean()),round(a,2),round(lo,2),round(hi,2),round(100*ba)))
o=pd.DataFrame(rows,columns="ref datum region ours subset zone n mantle_ref% mantle_ours% AUC lo hi balanced%".split()); o.to_csv("/wd1/mdenolle_data/paper_plan/moho_class_1219/skill.csv",index=False); pd.set_option("display.width",220); print(o.to_string(index=False))
