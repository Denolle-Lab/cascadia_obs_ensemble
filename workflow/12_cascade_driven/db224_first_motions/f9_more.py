"""Descriptive follow-ups: strike that vertical left-lateral slip needs; same-station signs in the two groups; kept counts."""
import re, numpy as np, pandas as pd
src=open("/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/fm/code/f7_score.py").read(); exec(src[:src.index("GR={")])
g=np.random.default_rng(7)
def radiate(s,d,l,i,a):
    n,u=vec(np.asarray(s,float),np.asarray(d,float),np.asarray(l,float)); r=np.stack([np.sin(i)*np.cos(a),np.sin(i)*np.sin(a),np.cos(i)],0); return (n@r)*(u@r)
for nm,q in (("S",p[p.zone=="S"]),("T",p[p.zone=="T"]),("N",p[p.zone=="N"])):
    q=q.reset_index(drop=True); a=np.radians(q.az.values); st=np.arange(0,180,2); res={}
    for lab,rk in (("left",0),("right",180)):
        M=np.stack([np.sign(radiate(st,np.full(len(st),90),np.full(len(st),rk),np.radians(takeoff(MOD[m],z,q.dist.values)),a))!=q.pol.values for m in MOD for z in ZS]).mean(0)  # strike x obs, sign does not depend on takeoff for a vertical fault
        mis_=M.mean(1); b=mis_.min(); bs=[]
        ids=q.station.unique(); ix=[np.flatnonzero(q.station==s) for s in ids]
        for _ in range(1000):
            k=np.concatenate([ix[j] for j in g.integers(0,len(ids),len(ids))]); v=M[:,k].mean(1); bs.append(np.mean(st[v<=v.min()+1e-9]))
        res[lab]=(round(b,3),st[mis_<=b+1e-9].min(),st[mis_<=b+1e-9].max(),np.percentile(bs,[2.5,97.5]).round(0),round(float(mis_[st==112][0]),3))
    print(nm,"n",len(q),{k:dict(best_misfit=v[0],best_strike=(v[1],v[2]),interval=list(v[3]),misfit_at_112=v[4]) for k,v in res.items()})
w=p.pivot_table(index="station",columns="zone",values="pol",aggfunc=["mean","size"]); w.columns=[f"{a}_{b}" for a,b in w.columns]; w["az"]=p.groupby("station").az.median(); w["dist"]=p.groupby("station").dist.median(); w["sf"]=p.groupby("station").seafloor.first()
b=w.dropna(subset=["mean_S","mean_T"]); b=b[(b.mean_S.abs()>=.5)&(b.mean_T.abs()>=.5)]; print("stations with a clear sign in both groups",len(b),"opposite",int((np.sign(b.mean_S)!=np.sign(b.mean_T)).sum())); print(w.sort_values("az").round(1).to_string())
