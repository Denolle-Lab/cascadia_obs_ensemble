"""Score the kept polarities against the hypotheses (RULES_FM.md) and describe the free solutions."""
import numpy as np, pandas as pd, itertools, json
R="/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/fm/"; rng=np.random.default_rng(1218)
p=pd.read_parquet(R+"polarities.parquet"); p=p[~p.station.isin(["HBO.UW","RER.UW"])].copy(); rev=p.station.isin(["B024.PB","B031.PB","MPO.UW"]); p.loc[rev,"pol"]*=-1; p=p[p.dist<=250].reset_index(drop=True)
p.to_parquet(R+"polarities_used.parquet",index=False)
OR3=[(0,2.5),(2.25,4.25),(6.9,4.9),(10.68,5.8),(14.88,7.0),(19.88,8.0)]
MOD={"OR3":OR3,"OR3, mantle at 30 km":OR3[:-1]+[(30,8.0)],"OR3, thick lower crust":[(0,2.5),(2.25,4.25),(6.9,5.6),(10.68,6.2),(20,6.8),(35,8.0)]}; ZS=[5,8,11,14,17,20]
def takeoff(mod,zs,x):
    z=np.array([a for a,_ in mod]+[1e3],float); v=np.array([b for _,b in mod]); s=np.searchsorted(z,zs,side="right")-1; vs=v[s]
    th=np.r_[[z[k+1]-z[k] for k in range(s)],zs-z[s]]; vv=v[:s+1]; pp=np.linspace(0,1/vv.max()*(1-1e-9),40000); q=np.sqrt(1/vv[:,None]**2-pp**2); X=(th[:,None]*pp/q).sum(0); T=(th[:,None]/vv[:,None]**2/q).sum(0)
    td=np.interp(x,X,T); pd_=np.interp(x,X,pp); far=x>X[-1]; td=np.where(far,T[-1]+(x-X[-1])/vv.max(),td); i=180-np.degrees(np.arcsin(np.clip(pd_*vs,0,1))); best=td.copy(); ang=np.where(far&(vv.max()>vs),i,i)
    for k in range(s+1,len(v)):
        if v[k]<=v[:k].max(): continue
        c=lambda j:np.sqrt(1/v[j]**2-1/v[k]**2); tau=sum((z[j+1]-z[j])*c(j) for j in range(s))+(zs-z[s])*c(s)+(z[s+1]-zs)*c(s)+sum((z[j+1]-z[j])*c(j) for j in range(s+1,k)); tau+=0
        # up leg crosses layer s fully and all above; down leg from the source to interface k
        up=sum((z[j+1]-z[j])*c(j) for j in range(0,k)); dn=(z[s+1]-zs)*c(s)+sum((z[j+1]-z[j])*c(j) for j in range(s+1,k)); t=x/v[k]+up+dn
        g=lambda j:(1/v[k])/c(j); xc=sum((z[j+1]-z[j])*g(j) for j in range(0,k))+(z[s+1]-zs)*g(s)+sum((z[j+1]-z[j])*g(j) for j in range(s+1,k))
        ok=(x>=xc)&(t<best); best=np.where(ok,t,best); ang=np.where(ok,np.degrees(np.arcsin(vs/v[k])),ang)
    return ang
S,D,L=[a.ravel() for a in np.meshgrid(np.arange(0,360,10),np.arange(5,91,5),np.arange(-180,180,10),indexing="ij")]
def vec(s,d,l):
    s,d,l=map(np.radians,(s,d,l)); n=np.stack([-np.sin(d)*np.sin(s),np.sin(d)*np.cos(s),-np.cos(d)],-1); u=np.stack([np.cos(l)*np.cos(s)+np.cos(d)*np.sin(l)*np.sin(s),np.cos(l)*np.sin(s)-np.cos(d)*np.sin(l)*np.cos(s),-np.sin(l)*np.sin(d)],-1); return n,u   # north, east, down
def frame(s,d,l): n,u=vec(s,d,l); t=(n+u)/np.sqrt(2); q=(n-u)/np.sqrt(2); return np.stack([t,q,np.cross(t,q)],-1)
G=frame(S,D,L); n_,u_=vec(S,D,L)
def kagan(ref):
    F=frame(*[np.array(float(a)) for a in ref]); m=np.full(len(S),999.)
    for sg in ([1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]): tr=np.einsum("nij,ij->n",G,F*np.array(sg)); m=np.minimum(m,np.degrees(np.arccos(np.clip((tr-1)/2,-1,1))))
    return m
REF={"thrust 2004 July (23/27/112)":(23,27,112),"thrust 2004 August (7/29/119)":(7,29,119),"thrust 2017 and 2012 (5/45/90)":(5,45,90),"left-lateral on 112":(112,90,0),"right-lateral on 112":(112,90,180),"strike-slip 2004 July (81/87/-175)":(81,87,-175),"strike-slip 2004 August (159/87/8)":(159,87,8)}
K={k:np.flatnonzero(kagan(v)<=20) for k,v in REF.items()}; THR=np.unique(np.concatenate([K[k] for k in list(K)[:3]])); FLT=np.unique(np.concatenate([K[k] for k in ("left-lateral on 112","right-lateral on 112")]))
def mis(q,mod,zs):
    i=np.radians(takeoff(MOD[mod],zs,q.dist.values)); a=np.radians(q.az.values); g=np.stack([np.sin(i)*np.cos(a),np.sin(i)*np.sin(a),np.cos(i)],0); return np.sign((n_@g)*(u_@g))!=q.pol.values
GR={"fault end, all":p[p.zone=="S"],"fault end, 2012":p[(p.zone=="S")&(p.t.dt.year==2012)],"fault end, 2014-2015":p[(p.zone=="S")&(p.t.dt.year>2012)],"on the trace, Jan 2013":p[p.zone=="T"],"northern, Apr 2012":p[p.zone=="N"]}
for ID,q in p.groupby("ID"): GR[f"event {ID} {q.t.iloc[0]:%Y-%m-%d} M{q.M.iloc[0]:.1f} {q.zone.iloc[0]}"]=q
def az_pl(v): v=v*np.sign(v[...,2:3]+1e-12); return np.degrees(np.arctan2(v[...,1],v[...,0]))%360,np.degrees(np.arcsin(np.clip(v[...,2],-1,1)))
rows=[]; free={}
for nm,q in GR.items():
    q=q.reset_index(drop=True); M=np.stack([mis(q,m,z) for m in MOD for z in ZS]); cfg=[(m,z) for m in MOD for z in ZS]; nobs=len(q); st=q.station.unique(); r=dict(group=nm,n=nobs,stations=len(st)); tot=M.mean(2)
    for k,ix in K.items(): r[k]=round(tot[:,ix].min(),3)
    r["free best"]=round(tot.min(),3); r["thrust"]=round(tot[:,THR].min(),3); r["fault"]=round(tot[:,FLT].min(),3)
    sid=q.station.map({s:i for i,s in enumerate(st)}).values; P=np.zeros((nobs,len(st))); P[np.arange(nobs),sid]=1
    MT,MF=(M[:,ix].reshape(-1,nobs).astype("f4")@P.astype("f4") for ix in (THR,FLT)); W=rng.multinomial(len(st),np.ones(len(st))/len(st),1000).astype("f4"); den=W@P.sum(0)
    d=(MF@W.T).min(0)/den-(MT@W.T).min(0)/den; r["fault minus thrust lo"],r["fault minus thrust hi"]=np.round(np.percentile(d,[2.5,97.5]),3)
    c=int(tot.min(1).argmin()); ok=np.argwhere(tot<=tot.min()+max(.02,1/nobs-1e-9)*1.0); mi=ok[:,1]; pa,pp_=az_pl(G[mi][:,:,1]); ta,tp=az_pl(G[mi][:,:,0]); ax=lambda a,w:(np.degrees(np.angle(np.sum(w*np.exp(2j*np.radians(a)))))/2)%180
    ft=np.where(tp>=52,"thrust",np.where(pp_>=52,"normal",np.where((tp<35)&(pp_<35),"strike-slip","oblique"))); r.update(n_ok=len(mi),P_az=round(ax(pa,np.cos(np.radians(pp_))**2)),P_pl=round(np.median(pp_)),T_az=round(ax(ta,np.cos(np.radians(tp))**2)),T_pl=round(np.median(tp)),types=json.dumps({k:round(float((ft==k).mean()),2) for k in ("thrust","normal","strike-slip","oblique")}),cfg=str(cfg[c]))
    b=np.unravel_index(tot.argmin(),tot.shape); r["best"]=f"{S[b[1]]}/{D[b[1]]}/{L[b[1]]}"; rows.append(r); free[nm]=ok
    if not nm.startswith("event"): print("\n"+nm,"misfit by configuration (thrust | fault):"," ".join(f"{m[:4]}{'*' if 'mantle' in m else '+' if 'thick' in m else ''}z{z}:{tot[i][THR].min():.2f}|{tot[i][FLT].min():.2f}" for i,(m,z) in enumerate(cfg)))
o=pd.DataFrame(rows); o.to_csv(R+"scores.csv",index=False); pd.set_option("display.width",250); print(); print(o.set_index("group").T.to_string())
