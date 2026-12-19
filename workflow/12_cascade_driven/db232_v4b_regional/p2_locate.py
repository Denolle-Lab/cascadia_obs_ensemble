"""Grids for stations the pilot did not need, travel times at the anchor positions, station terms (all anchors; two folds by day), locations. Recipe: r4_nll.py of the pilot, 60 events per job."""
from p0 import *
import glob, time, shutil, r2_grids as g2, r4_nll as r4
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
E=pd.read_parquet(PR+"events.parquet"); A=pd.read_parquet(PR+"anchors.parquet"); Q=pd.read_parquet(PR+"picks.parquet"); st=stations(); A["day"]=(A.rt//86400).astype(int); NP=90
def grids():
    J=[]
    for r in REGS:
        m=MODEL[r]; os.makedirs(f"{BIG}grids/{r}/{g2.key(m)}/in",exist_ok=True); [g2.field(m,r,ph) for ph in "PS"]; J+=[(m,r,ph,s,st.x[s],st.y[s],float(st.zf[s])) for s in sorted(Q[Q.reg==r].station.unique()) for ph in "PS"]
    with ThreadPoolExecutor(60) as ex: t=np.array(list(ex.map(g2.one,J)))
    print("grids",len(J),"new",int((t>0).sum()),"failed",int((t<0).sum()),flush=True); assert (t>=0).all()
def tt(a):
    r,ph,s=a; g=Q[(Q.reg==r)&(Q.station==s)&(Q.phase==ph)&Q.event_ID.isin(AID[r])]
    if not len(g): return None
    ev=A[A.reg==r].drop_duplicates("event_ID").set_index("event_ID").loc[g.event_ID]; x,y=xy(ev.rlon.values,ev.rlat.values); i0,i1,j0,j1=cube(r); n=(i1-i0,j1-j0,NXYZ[2]); b=np.memmap(f"{BIG}grids/{r}/{g2.key(MODEL[r])}/cascadia3d.{ph}.{s}.time.buf",dtype="<f4",mode="r",shape=n); u=np.c_[x-(X0+i0),y-(Y0+j0),zf(ev.rdep.values)-Z0]; c=np.floor(u).astype(int); w=u-c; o=np.zeros(len(ev)); ok=((c>=0)&(c<np.array(n)-1)).all(1); c=np.where(ok[:,None],c,0)
    for d in np.ndindex(2,2,2): o+=np.prod(np.where(d,w,1-w),axis=1)*b[c[:,0]+d[0],c[:,1]+d[1],c[:,2]+d[2]]
    return pd.DataFrame(dict(reg=r,model=MODEL[r],phase=ph,station=s,event_ID=g.event_ID.values,t=g.t.values,tt=np.where(ok,o,np.nan),dist=np.hypot(x-st.x[s],y-st.y[s])))
def setup():                                                                                      # hand the production events and picks to the pilot's code
    vx,vy=xy(r1pos.v_lon.values,r1pos.v_lat.values); r4.E=r1pos.assign(grp=r1pos.reg,vx=vx,vy=vy); q=Q[Q.event_ID.isin(set(r1pos.event_ID))]; cl=np.select([q.prob>=.6,q.prob>=.3,q.prob.isna()],[2,1,1],0); err=np.array([.15,.10,.05])[cl]*np.where(q.phase=="S",2,1); r4.BLK.clear(); L=[r4.line(*z) for z in zip(q.station,q.phase,q.t,err)]
    for (r,i),g in pd.Series(L).groupby([q.reg.values,q.event_ID.values]): r4.BLK[r,i]=f"PUBLIC_ID v4_{i}\n"+"\n".join(g)
def chunks(r,ids):
    e=r4.E[(r4.E.grp==r)&r4.E.event_ID.isin(ids)].drop_duplicates("event_ID").copy(); e["c"]=(e.vx//60).astype(int)*1000+(e.vy//60).astype(int); return [g.iloc[k:k+60] for _,g in e.groupby("c") for k in range(0,len(g),60)]
def locate(lab,sets,tf):
    out=[]
    for m in sorted(set(MODEL.values())):
        s={r:v for r,v in sets.items() if MODEL[r]==m}; ev,ar=r4.nll(m,lab,s,tf); out.append(ev.assign(model=m)); ar.assign(model=m).to_parquet(PR+f"loc/arr_{lab}_{g2.key(m)}.parquet")
    d=pd.concat(out,ignore_index=True); d.to_parquet(PR+f"loc/{lab}.parquet"); return d
if __name__=="__main__":
    AID={r:set(A[A.reg==r].event_ID) for r in REGS}; r4.chunks=chunks; r4.NP=NP; r4.RUN=BIG+"nll_production/"; grids(); J=[(r,ph,s) for r in REGS for ph in "PS" for s in sorted(Q[Q.reg==r].station.unique())]
    with ThreadPoolExecutor(48) as ex: FX=pd.concat([x for x in ex.map(tt,J) if x is not None],ignore_index=True)
    FX.to_parquet(PR+"anchor_times.parquet"); r4.FX=FX; cols=["reg","event_ID","v_lat","v_lon"]; all5=E[E.nP+E.nS>=5].rename(columns=dict(lat="v_lat",lon="v_lon")); r1pos=pd.concat([all5[cols],A[cols]]).drop_duplicates(["reg","event_ID"]); setup(); T={}
    for lab,pick in (("final",lambda a:a),("fold0",lambda a:a[a.day%2!=0]),("fold1",lambda a:a[a.day%2!=1])):
        T[lab]={}
        for r in REGS: x=r4.ref_terms(MODEL[r],r,pick(A[A.reg==r]).event_ID); x.to_csv(PR+f"terms/{lab}_{r}.csv",index=False); T[lab][r]=r4.write(x,PR+f"terms/{lab}_{r}.in"); print(lab,r,"anchors",len(pick(A[A.reg==r])),"stations with a term",x.sta.nunique(),"of",Q[Q.reg==r].station.nunique(),flush=True)
    for f in (0,1): locate(f"fold{f}",{r:A[(A.reg==r)&(A.day%2==f)].event_ID.values for r in REGS},T[f"fold{f}"])
    locate("final",{r:all5[all5.reg==r].event_ID.values for r in REGS},T["final"]); print("ALL_OK",time.strftime("%T"))
