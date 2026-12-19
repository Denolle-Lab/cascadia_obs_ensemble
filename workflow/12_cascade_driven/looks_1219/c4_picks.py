"""Crust or mantle at Blanco from the picks: S minus P at the nearest station, our depths, and both. Labels: Lange 2026 (below sea level reading) and Niksejel & Zhang 2026.
Held-out test: 0.25 degree blocks along the transform, never trained on."""
import numpy as np, pandas as pd
from pyproj import Proj
O="/wd1/mdenolle_data/paper_plan/moho_class_1219/"; D="/wd1/mdenolle_data/paper_plan/catalog_compare_1214/data/B/"; rng=np.random.default_rng(3)
L=pd.read_parquet(D+"match_lange.parquet"); N=pd.read_parquet(D+"match_niksejel.parquet"); L=L[L.depth_ok&L.v63_ID.notna()&L.v4b_ID.notna()].drop_duplicates("v63_ID"); L["ID"]=L.v63_ID.astype(int); L["zL"]=L.dep-L.sf_bsl; N=N[N.depth_ok&N.v63_ID.notna()].drop_duplicates("v63_ID"); L["zN"]=L.ID.map(N.set_index(N.v63_ID.astype(int)).dep)
p=pd.read_parquet(O+"picks_subset.parquet"); st=pd.read_csv("/wd1/mdenolle_data/picks_share/stations/stations_ver5_v6.csv"); st["station"]=st.station+"."+st.network; st=st.drop_duplicates("station").set_index("station")
w=p[p.event_ID.isin(L.ID)].pivot_table(index=["event_ID","station"],columns="phase",values="t").reset_index().merge(st[["lat","lon"]],left_on="station",right_index=True).merge(L[["ID","v63_lat","v63_lon"]],left_on="event_ID",right_on="ID")
w["r"]=np.hypot((w.lat-w.v63_lat)*111.2,(w.lon-w.v63_lon)*111.2*np.cos(np.radians(w.v63_lat))); w["sp"]=w.S-w.P; q=w[w.sp.between(.05,20)].sort_values("r").drop_duplicates("event_ID").set_index("event_ID"); L=L.set_index("ID").join(q[["r","sp"]])
L["z4"]=L.v4b_zA-L.v4b_sf_bsl; L["z6"]=L.v63_z-L.v63_sf_bsl; K=6.2/(1.78-1)                                    # km per second of S minus P in oceanic crust
L["zsp"]=np.sqrt(np.clip((K*L.sp)**2-L.r**2,0,None)); L["ang"]=np.arctan2(L.zsp,L.r); L["blk"]=np.floor(L.lon/.25).astype(int)
def auc(x,y): r=pd.Series(np.asarray(x)).rank().values; a=y.sum(); b=len(y)-a; return (r[y].sum()-a*(a+1)/2)/(a*b) if min(a,b)>4 else np.nan
def fit(X,y,l=1.):
    b=np.zeros(X.shape[1])
    for _ in range(40):
        m=1/(1+np.exp(-X@b)); g=X.T@(y-m)-l*np.r_[0,b[1:]]; H=(X*(m*(1-m))[:,None]).T@X+l*np.eye(len(b)); s=np.linalg.solve(H,g); b+=s
        if abs(s).max()<1e-6: break
    return b
def design(q,c):
    X=q[c].values.astype(float); X=(X-X.mean(0))/X.std(0); n=X.shape[1]; return np.hstack([np.ones((len(X),1)),X]+[X[:,[i]]*X[:,[j]] for i in range(n) for j in range(i,n)])
for lab in ("zL","zN","both"):
    for rmax in (10,15,30):
        s=L[(L.r<rmax)&L.sp.notna()&L.z6.notna()&L.z4.notna()]; s=s[s.zL.notna()&s.zN.notna()&((s.zL>6)==(s.zN>6))] if lab=="both" else s[s[lab].notna()]; y=((s.zL if lab=="both" else s[lab])>6).values; far=((s.zL if lab!="zN" else s.zN)-6).abs().values>2
        if min(y.sum(),(~y).sum())<30: continue
        sets={"all features":["z6","z4","sp","r","v63_sig_z"],"picks only":["sp","r"]}; P={k:np.full(len(s),np.nan) for k in sets}
        for k,c in sets.items():
            X=design(s,c)
            for b in s.blk.unique(): te=(s.blk==b).values; P[k][te]=X[te]@fit(X[~te],y[~te].astype(float))
        r=dict(v4B=auc(s.z4,y),v63=auc(s.z6,y),SminusP=auc(s.zsp,y),**{k+" (held out)":auc(v,y) for k,v in P.items()}); rf=dict(v63_far=auc(s.z6[far],y[far]),SminusP_far=auc(s.zsp[far],y[far]),all_far=auc(P["all features"][far],y[far]))
        v=P["all features"]; pr=1/(1+np.exp(-v)); hi=(pr>.8)|(pr<.2); r["sure %"]=100*hi.mean(); r["right when sure %"]=100*((pr>.5)==y)[hi].mean(); print(f"{lab:5s} <{rmax:2d} km n={len(s):5d} mantle {100*y.mean():3.0f}% blocks {s.blk.nunique():2d} |"," ".join(f"{k}={x:.2f}" if x<=1 else f"{k}={x:.0f}" for k,x in {**r,**rf}.items()))
print("events with S minus P within 10/15/30 km:",[int((L.r<k).sum()) for k in (10,15,30)],"of",len(L))
