"""Where the S-P corrections follow the sediment delay and where they do not: regional medians, differences inside regions, and our own station terms put on the same footing."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, theilslopes
from scipy.spatial import cKDTree
O="/wd1/mdenolle_data/paper_plan/sediment_models_1219/"; g=pd.read_csv(O+"sites.csv",index_col=0); rng=np.random.default_rng(7)
g["own"]=g.v63_S-g.v63_P+g["v0.5.2|SP5"]; g["T"]=g["v0.5.3-B|SP5"]; g["dep"]=-g.elev_km
def reg(r):
    if r.dep<2.0 and r.lon>-125.9: return "shelf and slope, "+("N of 46.5" if r.lat>46.5 else "43 to 46.5" if r.lat>43 else "S of 43")
    if r.lat<42.6 and r.lon>-127.6: return "Gorda plate and ridge"
    if r.lat<44.9 and r.lon<-126.2: return "Blanco and west"
    if abs(r.lat-45.95)<.35 and abs(r.lon+130)<.5: return "Axial"
    return "Juan de Fuca plate"
g["reg"]=g.apply(reg,axis=1); ci=lambda v:(np.nanmedian(v),*np.nanpercentile([np.nanmedian(rng.choice(v,len(v))) for _ in range(1000)],[2.5,97.5]))
print(f"{'region':34s}  n   C median [95%]        model v0.5.3-B   v0.4.2  GlobSed m  PsP(n)")
for k,q in g.groupby("reg"):
    c=ci(q.C.dropna().values); print(f"{k:34s} {len(q):3d} {c[0]:+.2f} [{c[1]:+.2f},{c[2]:+.2f}]   {q['T'].median():.2f}  {q['v0.4.2|SP5'].median():.2f}  {q.globsed_m.median():6.0f}  {q.psp.median():.2f} ({q.psp.notna().sum()})")
def rs(a,t):
    r=pd.DataFrame(dict(a=a,t=t)).dropna(); a,t=r.a.values,r.t.values; n=len(a)
    if n<10: return f"n={n}"
    b=[spearmanr(a[k],t[k])[0] for k in (rng.integers(0,n,n) for _ in range(1500))]; s=theilslopes(a,t); return f"n={n:3d} rho={spearmanr(a,t)[0]:+.2f} [{np.nanpercentile(b,2.5):+.2f},{np.nanpercentile(b,97.5):+.2f}] slope={s[0]:+.2f} [{s[2]:+.2f},{s[3]:+.2f}]"
R=g.copy(); cols=["C","own","T","v0.4.2|SP5","v0.5.2|SP5","psp","globsed_m"]
for c in cols: R[c]=g[c]-g.groupby("reg")[c].transform("median")
R["globsed_m"]/=1000
print("\ninside regions (regional medians removed)")
for a in ("C","own"):
    for t in ("T","v0.5.2|SP5","v0.4.2|SP5","psp","globsed_m"): print(f"{a:4s} vs {t:12s} all {rs(R[a],R[t])} | shelf {rs(R[a][R.reg.str.startswith('shelf')],R[t][R.reg.str.startswith('shelf')])}")
print("C vs own total, raw", rs(g.C,g.own)); print("C vs own total, inside regions", rs(R.C,R.own)); print("own raw vs PsP",rs(g.own,g.psp),"| C raw vs PsP",rs(g.C,g.psp))
for k,q in R.groupby("reg"): print(f"{k:34s} C~T {rs(q.C,q['T'])} || C~own {rs(q.C,q.own)} || C~PsP {rs(q.C,q.psp)}")
d=pd.read_csv("/wd1/mdenolle_data/paper_plan/station_corrections_1218/corrections_table.csv",index_col=0); d=d[d.obs&(d.nP>=50)&(d.nS>=50)]; d["C"]=d.S-d.P; w=d[d.index.str.endswith(".7D")].copy(); w["site"]=[k[:-4] for k in w.index]; w=w[w.groupby("site").C.transform("size")>1]; print("within-site sd of C over years",round(float(np.sqrt(w.groupby('site').C.var().mean())),2),"n sites",w.site.nunique())
g.to_csv(O+"sites_regions.csv")
