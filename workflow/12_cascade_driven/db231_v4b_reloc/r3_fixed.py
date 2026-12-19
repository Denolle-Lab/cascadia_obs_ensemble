"""Part A: events fixed at independent positions; observed S minus P against each model, by station. Also event-demeaned P. No relocation."""
import sys
from concurrent.futures import ThreadPoolExecutor
from r0_common import *
pd.set_option("display.width",230,"display.max_columns",40,"display.max_rows",300); e=pd.read_parquet(O+"events.parquet"); q=pd.read_parquet(O+"picks.parquet"); st=stations(); M=[m for m in F]
e["x"],e["y"]=xy(e.rlon.values,e.rlat.values); e["rz"]=np.where(e.rdep2.notna(),(e.rdep+e.rdep2)/2,e.rdep)                      # Blanco: mean of the two published depths
def tt(a):
    r,m,ph,s=a; g=q[(q.reg==r)&(q.station==s)&(q.phase==ph)]; ev=e[e.reg==r].set_index("event_ID").loc[g.event_ID]; R_="MG" if r=="SH" else r; i0,i1,j0,j1=cube(R_); n=(i1-i0,j1-j0,NXYZ[2]); b=np.memmap(f'{BIG}grids/{R_}/{m.replace(" ","_")}/cascadia3d.{ph}.{s}.time.buf',dtype="<f4",mode="r",shape=n)
    u=np.c_[ev.x-(X0+i0),ev.y-(Y0+j0),zf(ev.rz)-Z0]; c=np.floor(u).astype(int); w=u-c; o=np.zeros(len(ev)); ok=((c>=0)&(c<np.array(n)-1)).all(1); c=np.where(ok[:,None],c,0)
    for d in np.ndindex(2,2,2): o+=np.prod(np.where(d,w,1-w),axis=1)*b[c[:,0]+d[0],c[:,1]+d[1],c[:,2]+d[2]]
    return pd.DataFrame(dict(reg=r,model=m,phase=ph,station=s,event_ID=g.event_ID.values,t=g.t.values,tt=np.where(ok,o,np.nan),dist=np.hypot(ev.x-st.x[s],ev.y-st.y[s]).values))
J=[(r,m,ph,s) for (r,ph,s),_ in q.groupby(["reg","phase","station"]) for m in M]
with ThreadPoolExecutor(48) as ex: d=pd.concat(list(ex.map(tt,J)),ignore_index=True)
d.to_parquet(O+"fixed_times.parquet"); p=d.pivot_table(index=["reg","model","station","event_ID"],columns="phase",values=["t","tt"],aggfunc="first"); p.columns=[a+b for a,b in p.columns]; dist=d.drop_duplicates(["reg","station","event_ID"]).set_index(["reg","station","event_ID"]).dist; p=p.dropna().reset_index().merge(dist.reset_index(),on=["reg","station","event_ID"]); p["r"]=(p.tS-p.tP)-(p.ttS-p.ttP); p=p[p.dist.between(5,150)&(p.reg!="SH")]; p["cls"]=p.station.map(st.cls)
G=p.groupby(["reg","cls","station","model"]).r.agg(["median","size"]).reset_index(); G=G[G["size"]>=5]; G.to_csv(O+"partA_stations.csv",index=False); rng=np.random.default_rng(5); S=[]
def score(g,name):
    if g.station.nunique()<5: return                                                                  # empty or too small group
    x=g.pivot_table(index=["reg","station"],columns="model",values="median")[M].dropna(); 
    if len(x)<5: return
    B=np.array([np.sqrt((x.values[rng.integers(0,len(x),len(x))]**2).mean(0)) for _ in range(2000)]); k=M.index("v0.5.2"); rm=np.sqrt((x**2).mean())
    for i,m in enumerate(M): S.append(dict(group=name,model=m,stations=len(x),rms=rm[m],lo=np.percentile(B[:,i],2.5),hi=np.percentile(B[:,i],97.5),d_v052=rm[m]-rm["v0.5.2"],d_lo=np.percentile(B[:,i]-B[:,k],2.5),d_hi=np.percentile(B[:,i]-B[:,k],97.5),median=x[m].median(),mad=1.4826*np.median(abs(x[m]-x[m].median()))))
for c in ("deep sea","shelf/slope","Axial","land"): score(G[G.cls==c],c)
score(G[G.cls.isin(["deep sea","shelf/slope"])],"all seafloor but Axial"); score(G[(G.cls=="land")&(G.reg!="GO")],"land, not Mendocino")
for r in ("BL","NK","MG","GO"):
    for c in ("deep sea","shelf/slope","land"): score(G[(G.reg==r)&(G.cls==c)],f"{NAME[r]}: {c}")
S=pd.DataFrame(S); S.to_csv(O+"partA_scores.csv",index=False); print(S.round(2).to_string(index=False))
