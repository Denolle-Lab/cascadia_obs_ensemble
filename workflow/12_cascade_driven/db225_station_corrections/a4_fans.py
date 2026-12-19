"""Deep stations on the Juan de Fuca plate: S-P correction against sediment thickness (GlobSed) and measured Ps-P delay."""
import numpy as np, pandas as pd; from scipy.stats import spearmanr, theilslopes
O="/wd1/mdenolle_data/paper_plan/station_corrections_1218/"; d=pd.read_csv(O+"corrections_table.csv",index_col=0); s=pd.read_csv("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/P/sediment_delays.csv"); s.index=s.station+"."+s.network; d["psp"]=s.psp_s.reindex(d.index); d["SP"]=d.S-d.P; d["h"]=d.globsed_m/1e3
rng=np.random.default_rng(5)
for nm,q in (("Juan de Fuca plate, 44-48.5 N, water > 2.3 km, 50+ picks",d[(d.lat.between(44,48.5))&(d.elev_km<-2.3)&(d.nP>=50)&(d.nS>=50)]),("same, 20+ picks",d[(d.lat.between(44,48.5))&(d.elev_km<-2.3)&(d.nP>=20)&(d.nS>=20)]),("Gorda plate, 40.3-43 N, water > 2.3 km",d[(d.lat.between(40.3,43))&(d.elev_km<-2.3)&(d.nP>=50)&(d.nS>=50)]),("shelf and slope, water < 2 km",d[(d.elev_km.between(-2,-.02))&(d.lon>-126)&(d.nP>=50)&(d.nS>=50)])):
    for x in ("h","psp","elev_km"):
        for y in ("SP","P","S"):
            r=q[[x,y]].dropna()
            if len(r)<12: continue
            b=[np.polyfit(*r.iloc[rng.integers(0,len(r),len(r))].values.T,1)[0] for _ in range(1000)]; t=theilslopes(r[y],r[x]); print(f"{nm[:34]:34s} {y:2s} vs {x:8s} n={len(r):3d} rho={spearmanr(r[x],r[y])[0]:+.2f} slope={t[0]:+.2f} [{t[2]:+.2f},{t[3]:+.2f}] LS [{np.percentile(b,2.5):+.2f},{np.percentile(b,97.5):+.2f}] intercept {t[1]:+.2f}")
    r=q.dropna(subset=["h"]); print("   median S-P by thickness",r.groupby(pd.cut(r.h,[0,.2,.4,.8,1.2,4]),observed=True).SP.agg(["median","size"]).round(2).to_dict())
