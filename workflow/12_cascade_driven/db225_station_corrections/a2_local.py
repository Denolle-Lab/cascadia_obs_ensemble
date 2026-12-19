"""Local part of the S-P correction (station minus the median of its neighbours) against sediment and measured P-to-S delays."""
import numpy as np, pandas as pd; from scipy.stats import spearmanr, theilslopes; from scipy.spatial import cKDTree
O="/wd1/mdenolle_data/paper_plan/station_corrections_1218/"; d=pd.read_csv(O+"corrections_table.csv",index_col=0); s=pd.read_csv("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/P/sediment_delays.csv"); s.index=s.station+"."+s.network
d["psp"]=s.psp_s.reindex(d.index); d["ryc"]=s.lit_rychert_dT_s.reindex(d.index); print(d.psp_flag.value_counts(dropna=False))
d=d[(d.nP>=50)&(d.nS>=50)&d.lat.notna()].copy(); d["SP"]=d.S-d.P; xy=np.c_[(d.lon+125)*111.19*np.cos(np.radians(45)),(d.lat-45)*111.19]
def loc(q,c,R): 
    T=cKDTree(xyq); out=np.full(len(q),np.nan); v=q[c].values
    for i,n in enumerate(T.query_ball_point(xyq,R)):
        n=[j for j in n if j!=i and np.isfinite(v[j])]
        if len(n)>=4 and np.isfinite(v[i]): out[i]=v[i]-np.median(v[n])
    return out
for o in (True,False):
    q=d[d.obs==o].copy(); xyq=xy[(d.obs==o).values]
    for R in (60,100,150):
        for c in ("P","S","SP","globsed_m","psp","ryc","elev_km","near_S","v63_S","v63_P"): q[f"{c}_l"]=loc(q,c,R)
        for x,y,f in (("SP_l","globsed_m_l",None),("SP_l","psp_l",("A","B")),("SP_l","psp_l",("A","B","C")),("SP_l","ryc_l",None),("SP_l","elev_km_l",None),("S_l","near_S_l",None),("S_l","v63_S_l",None),("P_l","v63_P_l",None)):
            r=q if f is None else q[q.psp_flag.isin(f)]; r=r[[x,y]].dropna()
            if len(r)>=10: t=theilslopes(r[x],r[y]); print("OBS " if o else "land",R,"km",f"{x} vs {y} {f or ''} n={len(r)} rho={spearmanr(r[x],r[y])[0]:+.2f} slope={t[0]:+.4f} [{t[2]:+.4f},{t[3]:+.4f}]")
    m=theilslopes(q.S_l.dropna(),q.P_l[q.S_l.notna()]); print("S_l on P_l slope",np.round(m,2), "std local P,S,SP",q[["P_l","S_l","SP_l"]].std().round(2).to_dict())
for c in ("psp","ryc"):
    r=d[d.obs][["SP",c,"psp_flag","plate","lat"]].dropna(subset=["SP",c]); print(c,len(r)); print(r.groupby(pd.cut(r.lat,[39,42,44,46,48,51]),observed=True).apply(lambda g:pd.Series(dict(n=len(g),SP=g.SP.median(),c=g[c].median(),rho=spearmanr(g.SP,g[c])[0]))))
# repeated deployments: same site, different year
d["site"]=[k.split(".")[0][:-1] if k.endswith(".7D") else k for k in d.index]; g=d[d.index.str.endswith(".7D")].groupby("site").filter(lambda x:len(x)>1); r=g.groupby("site").SP.agg(["size",lambda x:x.max()-x.min()]); print("same site, other year: range of S-P",r.iloc[:,1].describe().round(2).to_dict()); rP=g.groupby("site").P.agg(lambda x:x.max()-x.min()); print("P range",rP.describe().round(2).to_dict())
