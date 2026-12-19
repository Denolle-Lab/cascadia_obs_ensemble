"""Part B: NonLinLoc relocation of v4B picks at events with an independent position. Recipe of v6.3 (control lines, pick errors, floor, term rule), 1 km grids, box of 60 km around groups of events.
Arms: none (no terms), self1..5 (terms from the locations themselves, as v6.3), ref (terms from the reference positions, two folds by day). python r4_nll.py run MODEL... | smoke"""
import sys, re, time, shutil, subprocess, calendar
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from r0_common import *
sys.path.insert(0,"/home/mdenolle/wt_depth_fix/workflow/13_depth_fix/nll_terms"); from n1a_common import parse_event_hyp
ENV={k:v for k,v in os.environ.items() if k!="LD_LIBRARY_PATH"}; NP=int(os.environ.get("NP","72")); RUN=BIG+"nll/"; REG=["AX","BL","NK","GO","MG"]
E=pd.read_parquet(O+"events.parquet"); E["grp"]=E.reg.replace("SH","MG"); Q=pd.read_parquet(O+"picks.parquet"); Q["grp"]=Q.reg.replace("SH","MG"); Q=Q.drop_duplicates(["grp","event_ID","station","phase"]); E["day"]=(E.rt//86400).astype(int); E["vx"],E["vy"]=xy(E.v_lon.values,E.v_lat.values)
cl=np.select([Q.prob>=.6,Q.prob>=.3,Q.prob.isna()],[2,1,1],0); Q["err"]=np.array([.15,.10,.05])[cl]*np.where(Q.phase=="S",2,1)
CTL="""CONTROL 1 54321
TRANS LAMBERT WGS-84 45.0 -125.8 41.0 49.0 0.0
LOCSIG pilot 2026-12-19
LOCCOM v4B picks
LOCFILES {wd}/events.obs NLLOC_OBS {grid} {wd}/loc
LOCHYPOUT SAVE_NLLOC_ALL NLL_FORMAT_VER_2 FILENAME_PUBLIC_ID
LOCMETH EDT_OT_WT 9999.0 5 -1 -1 -1 {mem} -1.0 1
LOCGAU 0.2 0.0
LOCPHASEID P P p Pg Pn
LOCPHASEID S S s Sg Sn
LOCQUAL2ERR 0.05 0.1 0.15 0.3 99999.9
LOCPHSTAT 9999.0 -1 9999.0 1.0 1.0 9999.9 -9999.9 9999.9
LOCANGLES ANGLES_NO 5
LOCTOPO_SURFACE /wd1/mdenolle_data/reloc_v5/topo/topo_15s_cons_merged_eft.bin 0
{terms}
LOCGRID {nx} {ny} 86 {x0:.1f} {y0:.1f} -5.0 1.0 1.0 1.0 PROB_DENSITY SAVE
LOCSEARCH OCT {cx} {cy} 9 0.02 40000 2000 0 1
"""
def line(s,ph,t,err):
    g=time.gmtime(int(t//60)*60); return f"{s:<10s} ?    ?    ? {ph}      ? {g.tm_year:04d}{g.tm_mon:02d}{g.tm_mday:02d} {g.tm_hour:02d}{g.tm_min:02d} {t-(t//60)*60:7.4f} GAU {err:9.2e} -1.00e+00 -1.00e+00 -1.00e+00 1.0"
BLK={}
for (r,i),g in Q.groupby(["grp","event_ID"]): BLK[r,i]=f"PUBLIC_ID v4_{i}\n"+"\n".join(line(s,ph,t,x) for s,ph,t,x in zip(g.station,g.phase,g.t,g.err))
def chunks(r,ids):
    e=E[(E.grp==r)&E.event_ID.isin(ids)].drop_duplicates("event_ID").copy(); e["c"]=(e.vx//60).astype(int)*1000+(e.vy//60).astype(int); out=[]
    for _,g in e.groupby("c"):
        for k in range(0,len(g),12): out.append(g.iloc[k:k+12])
    return out
def job(a):
    r,m,lab,k,g,tf=a; wd=f'{RUN}{m.replace(" ","_")}/{lab}/{r}_{k:03d}'; shutil.rmtree(wd,ignore_errors=True) if wd.startswith(RUN) else None; os.makedirs(wd); open(wd+"/events.obs","w").write("\n\n".join(BLK[r,i] for i in g.event_ID)+"\n\n"); i0,i1,j0,j1=cube(r)
    x0=max(X0+i0,np.floor(g.vx.min()-60)); x1=min(X0+i1-1,np.ceil(g.vx.max()+60)); y0=max(Y0+j0,np.floor(g.vy.min()-60)); y1=min(Y0+j1-1,np.ceil(g.vy.max()+60)); nx,ny=int(x1-x0)+1,int(y1-y0)+1
    open(wd+"/nlloc.in","w").write(CTL.format(wd=wd,grid=f'{BIG}grids/{r}/{m.replace(" ","_")}/cascadia3d',mem=12 if r in("MG","BL") else 20,terms=f"INCLUDE {tf}" if tf else "",nx=nx,ny=ny,x0=x0,y0=y0,cx=max(6,nx//11),cy=max(6,ny//11)))
    p=subprocess.run([BIN+"NLLoc",wd+"/nlloc.in"],stdout=open(wd+"/nlloc.log","w"),stderr=subprocess.STDOUT,env=ENV,cwd=wd); return wd,r,p.returncode
def parse(a):
    import glob; wd,r,rc=a; ev,ar=[],[]
    for f in glob.glob(wd+"/loc.*_v4_*.grid0.loc.hyp"):
        x,y=parse_event_hyp(f)
        if "ID" in x: x["grp"]=r; ev.append(x); ar+=[dict(z,ID=x["ID"],grp=r) for z in y]
    return ev,ar,rc
def nll(m,lab,sets,terms):                                                                        # sets {region: ids}; terms {region: file or None}
    J=[(r,m,lab,k,g,terms.get(r)) for r,ids in sets.items() for k,g in enumerate(chunks(r,ids))]; J.sort(key=lambda a:-len(a[4])); t=time.time()
    with ThreadPoolExecutor(NP) as ex: D=list(ex.map(job,J))
    with ProcessPoolExecutor(32) as ex: P=list(ex.map(parse,D))
    ev=pd.DataFrame([x for p in P for x in p[0]]); ar=pd.DataFrame([x for p in P for x in p[1]]); ev["dep"]=zu(ev.zflat); print(m,lab,"jobs",len(J),"failed",sum(p[2]!=0 for p in P),"events",len(ev),"located",int((ev.status=="LOCATED").sum()),"%.0f s"%(time.time()-t),flush=True); shutil.rmtree(f'{RUN}{m.replace(" ","_")}/{lab}',ignore_errors=True); return ev,ar
def write(T,f): open(f,"w").write("\n".join(f"LOCDELAY {s} {ph} {int(n)} {t:.4f}" for s,ph,n,t in zip(T.sta,T.phase,T.n,T["T"]))+"\n"); return f
def self_terms(ev,ar,r):                                                                          # rule of v6.3: 8 phases, gap 270, rms 0.6 s, damping 10 picks, zero mean per phase; shots never used
    shot=set(E[E.reg=="SH"].event_ID); ok=ev[(ev.grp==r)&(ev.status=="LOCATED")&(ev.nphs>=8)&(ev.gap<=270)&(ev.rms<=.6)&~ev.ID.isin(shot)]; x=ar[(ar.grp==r)&ar.ID.isin(ok.ID)&(ar.w>0)].copy(); x["r"]=x.res+x.tcorr; T=x.groupby(["sta","phase"]).r.agg(n="size",med="median").reset_index(); T=T[T.n>=3].copy(); T["T"]=T.n/(T.n+10)*T.med
    for ph in "PS":
        k=T.phase==ph
        if k.any(): T.loc[k,"T"]-=np.average(T.loc[k,"T"],weights=T.loc[k,"n"])
    return T,len(ok)
def ref_terms(m,r,ids):                                                                           # residuals at the reference positions; origin time and terms solved in turn; P terms zero mean, S shifted by the same constant
    d=FX[(FX.model==m)&(FX.reg==r)&FX.event_ID.isin(ids)&FX.tt.notna()].copy(); d["o"]=d.t-d.tt; d["T"]=0.; d=d[d.dist<200]
    for _ in range(30): d["t0"]=(d.o-d["T"]).groupby(d.event_ID).transform("median"); g=(d.o-d.t0).groupby([d.station,d.phase]); d["T"]=g.transform("median")
    T=d.assign(q=d.o-d.t0).groupby(["station","phase"]).q.agg(n="size",med="median").reset_index().rename(columns={"station":"sta"}); T=T[T.n>=3].copy(); c=np.average(T[T.phase=="P"].med,weights=T[T.phase=="P"].n); T["T"]=T.n/(T.n+3)*(T.med-c); return T
def model(m):
    d=f'{O}terms/{m.replace(" ","_")}/'; os.makedirs(d,exist_ok=True); ids={r:E[E.grp==r].event_ID.unique() for r in REG}; out=[]; AR=[]
    ev,ar=nll(m,"none",ids,{}); out.append(ev.assign(arm="none")); AR.append(ar.assign(arm="none"))
    for k in range(1,6):
        tf={}
        for r in REG:
            T,n=self_terms(ev,ar,r)
            if len(T): tf[r]=write(T,f"{d}self{k}_{r}.in"); T.to_csv(f"{d}self{k}_{r}.csv",index=False)
            if k==1: print("   terms",r,"from",n,"events,",len(T),"station-phases",flush=True)
        ev,ar=nll(m,f"self{k}",ids,tf)
    out.append(ev.assign(arm="self")); AR.append(ar.assign(arm="self"))
    for f in (0,1):
        S,tf={},{}
        for r in REG:
            e=E[(E.grp==r)&(E.reg!="SH")]; tr=e[e.day%2!=f].event_ID; te=e[e.day%2==f].event_ID; te=np.r_[te,E[(E.grp==r)&(E.reg=="SH")].event_ID] if f==0 else te.values; T=ref_terms(m,r,tr); tf[r]=write(T,f"{d}ref{f}_{r}.in"); T.to_csv(f"{d}ref{f}_{r}.csv",index=False); S[r]=te
        ev,ar=nll(m,f"ref{f}",S,tf); out.append(ev.assign(arm="ref")); AR.append(ar.assign(arm="ref"))
    pd.concat(out,ignore_index=True).assign(model=m).to_parquet(f'{O}loc/{m.replace(" ","_")}.parquet'); pd.concat(AR,ignore_index=True).assign(model=m).to_parquet(f'{O}loc/arr_{m.replace(" ","_")}.parquet')
if __name__=="__main__":
    os.makedirs(O+"loc",exist_ok=True); os.makedirs(RUN,exist_ok=True)
    if sys.argv[1]=="smoke":
        ids={r:E[E.grp==r].event_ID.unique()[:24] for r in REG}; ev,ar=nll("v0.5.2","smoke",ids,{}); e=ev.merge(E[["grp","event_ID","v_lat","v_lon","rlat","rlon","rdep"]],left_on=["grp","ID"],right_on=["grp","event_ID"]); e["d_v4B"]=np.hypot((e.lat-e.v_lat)*111.2,(e.lon-e.v_lon)*80); e["d_ref"]=np.hypot((e.lat-e.rlat)*111.2,(e.lon-e.rlon)*80); print(e.groupby("grp")[["d_v4B","d_ref","dep","rdep","rms","nphs"]].median().round(2)); print(ev.status.value_counts().to_dict())
    else:
        FX=pd.read_parquet(O+"fixed_times.parquet")
        for m in sys.argv[2:] or list(F):
            if not os.path.exists(f'{O}loc/arr_{m.replace(" ","_")}.parquet'): model(m)
