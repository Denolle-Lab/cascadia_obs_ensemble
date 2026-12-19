"""Arm "space": station terms learned at the reference events of one half of a region, scored on the other half. python r7_space.py MODEL"""
import sys
import r4_nll as r
from r0_common import *
m=sys.argv[1]; r.FX=pd.read_parquet(O+"fixed_times.parquet"); r.FX=r.FX[r.FX.model==m]; E=r.E[r.E.reg!="SH"].copy(); E["x"],E["y"]=xy(E.rlon.values,E.rlat.values); E["half"]=-1; d=f'{O}terms/{m.replace(" ","_")}/'
for g in r.REG:
    k=E.grp==g; X=E.loc[k,["x","y"]].values; X=X-X.mean(0); p=X@np.linalg.svd(X,full_matrices=False)[2][0]; E.loc[k,"half"]=(p>np.median(p)).astype(int); print(g,"half sizes",np.bincount(E.loc[k,"half"]),"distance between the halves' medians %.0f km"%abs(np.median(p[p>np.median(p)])-np.median(p[p<=np.median(p)])),flush=True)
out=[]
for f in (0,1):
    S,tf={},{}
    for g in r.REG:
        e=E[E.grp==g]; T=r.ref_terms(m,g,e[e.half!=f].event_ID); tf[g]=r.write(T,f"{d}space{f}_{g}.in"); T.to_csv(f"{d}space{f}_{g}.csv",index=False); S[g]=e[e.half==f].event_ID.values
    ev,ar=r.nll(m,f"space{f}",S,tf); out.append(ev.assign(arm="space",half=f))
pd.concat(out,ignore_index=True).assign(model=m).to_parquet(f'{O}loc/space_{m.replace(" ","_")}.parquet')
