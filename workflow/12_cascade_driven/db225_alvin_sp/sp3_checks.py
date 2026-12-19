"""What carries the S/P result: common offset between the groups, mixed hypotheses, node floor, single stations."""
import sys; sys.path.insert(0,"/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/sp/code")
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): from sp2_score import *
import sp2_score as sc
ev=e.loc[sorted(set(d.ID))]; print(ev[[c for c in ev.columns if c in ("time","M","magnitude","zone","lat","lon","z","depth")]].join(d.groupby("ID").agg(zone=("zone","first"),n=("lr","size"),lr=("lr","median")),rsuffix="_").to_string())
def rad_f(dist,az,mod,zs,fl):
    i=np.radians(takeoff(MOD[mod],zs,dist)); a=np.radians(az); g=np.stack([np.sin(i)*np.cos(a),np.sin(i)*np.sin(a),np.cos(i)],0); gn,gu=n_@g,u_@g; fp=2*gn*gu; fs=np.sqrt(np.maximum((gn**2+gu**2)-4*gn**2*gu**2,0)); return np.log10(np.maximum(fs,fl)*VPVS3/np.maximum(np.abs(fp),fl))
FAM={"thrust":THR,"fault":FLT}; rng=np.random.default_rng(1218); ns_=len(j); W=rng.multinomial(ns_,np.ones(ns_)/ns_,1000).astype("f4")/ns_
us,ut=PS.station.unique(),PT.station.unique(); wS=rng.multinomial(len(us),np.ones(len(us))/len(us),1000); wT=rng.multinomial(len(ut),np.ones(len(ut))/len(ut),1000); iS=PS.station.map({s:i for i,s in enumerate(us)}).values; iT=PT.station.map({s:i for i,s in enumerate(ut)}).values
def run(fl=.1,free=False,polw=1.,mask=None,boot=True):
    obs=j.obs.values.copy(); mk=np.ones(ns_,bool) if mask is None else mask; res={}; bo={}
    for a in FAM:
        for b in FAM: res[a,b]=(9,9,9,""); bo[a,b]=np.full(1000,9e9)
    for mod in MOD:
        for zs in ZS:
            rS,rT=rad_f(j.dist_S.values,j.az_S.values,mod,zs,fl),rad_f(j.dist_T.values,j.az_T.values,mod,zs,fl); mS,mT=pm(PS,mod,zs),pm(PT,mod,zs); nS=np.stack([np.bincount(iS,m,len(us)) for m in mS]); nT=np.stack([np.bincount(iT,m,len(ut)) for m in mT]); cS,cT=np.bincount(iS),np.bincount(iT)
            for a,ia in FAM.items():
                for b,ib in FAM.items():
                    raw=((rS[ia][:,None]-rT[ib][None])-obs)[...,mk].astype("f4"); raw=raw-np.median(raw,-1,keepdims=True) if free else raw; dif=np.abs(raw); pl=(nS[ia].sum(1)[:,None]+nT[ib].sum(1)[None])/(len(PS)+len(PT)); sp_=dif.mean(-1); c=polw*pl+sp_/.3; k=np.unravel_index(c.argmin(),c.shape)
                    if c[k]<res[a,b][0]: res[a,b]=(round(float(c[k]),3),round(float(pl[k]),3),round(float(sp_[k]),3),f"{S[ia[k[0]]]}/{D[ia[k[0]]]}/{L[ia[k[0]]]} | {S[ib[k[1]]]}/{D[ib[k[1]]]}/{L[ib[k[1]]]}")
                    if boot:
                        fd=dif.reshape(-1,mk.sum()); den=wS@cS+wT@cT; A=((nS[ia]@wS.T)[:,None]+(nT[ib]@wT.T)[None])/den
                        for k0 in range(0,1000,100): s_=slice(k0,k0+100); bo[a,b][s_]=np.minimum(bo[a,b][s_],(polw*A[...,s_].reshape(-1,100)+(fd@W[s_][:,mk].T)/.3).min(0))
    ci_=lambda x,y:"[%.2f, %.2f]"%tuple(np.percentile(bo[x]-bo[y],[2.5,97.5])) if boot else ""
    return res,ci_
for nm,kw in (("rule (floor 10 %)",{}),("floor 5 %",dict(fl=.05)),("floor 20 %",dict(fl=.2)),("common offset between the groups left free",dict(free=True))):
    r,c=run(**kw); print("\n"+nm); [print("  end %-6s trace %-6s score %.3f polarity %.3f ratio %.3f  %s"%(a,b,*v)) for (a,b),v in r.items()]; print("  fault,fault minus thrust,thrust:",c(("fault","fault"),("thrust","thrust")),"| end fault minus end thrust, trace thrust:",c(("fault","thrust"),("thrust","thrust")),"| end thrust, trace fault minus both thrust:",c(("thrust","fault"),("thrust","thrust")))
print("\nleave one station out, fault minus thrust:",{s:round(run(mask=j.index.values!=s,boot=False)[0]["fault","fault"][0]-run(mask=j.index.values!=s,boot=False)[0]["thrust","thrust"][0],2) for s in j.index})
