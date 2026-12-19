"""Events with an independent position, and their v4B picks. Writes events.parquet, picks.parquet (private while v4B is unpublished)."""
import sys, numpy as np, pandas as pd, multiprocessing as mp
from r0_common import *
sys.path.insert(0,W+"paper_plan/nootka_1219/code"); import n1_match as n
C=W+"paper_plan/catalog_compare_1214/data/cache_ref_"
v=pd.read_parquet(W+"paper_plan/distill/runs/cascadia/20261207-v4b-downstream/ingest/v4B_events.parquet",columns=["event_id","time","lat","lon","depth_km","magnitude","n_P","n_S","is_earthquake_v4b","v61_ID"]); v["t"]=sec(v.time); V=v[v.is_earthquake_v4b.astype(bool)].rename(columns=dict(magnitude="mag")).sort_values("t").reset_index(drop=True)
c=pd.read_parquet(W+"paper_plan/catalog_compare_1214/data/cache_v63.parquet")
def cut(d,r,m=.4): b=BOX[r]; return d[d.lon.between(b[0]-m,b[1]+m)&d.lat.between(b[2]-m,b[3]+m)].sort_values("t").reset_index(drop=True)
def ref(nm): d=pd.read_parquet(C+nm+".parquet"); d["dep_ref"]=d.z_bsl; return d
def match(a):
    r,nm,tw,sw=a; n.TW,n.SW=tw,sw; x,y=cut(V,r),cut(ref(nm),r,0.); _,_,_,_,M=n.pair(("v",nm,x,y)); kx=dict(zip(zip(x.t.round(3),x.lat.round(5)),x.event_id)); ky=dict(zip(zip(y.t.round(3),y.lat.round(5)),y.dep_ref)); return r,nm,pd.DataFrame(dict(event_ID=[kx[k] for k in zip(M.ta.round(3),M.la.round(5))],rt=M.tb,rlat=M.lab,rlon=M.lob,rdep=[ky[k] for k in zip(M.tb.round(3),M.lab.round(5))],dt=M["dt"],d=M.d))
if __name__=="__main__":
    J=[("BL","lange",10.,50e3),("BL","niksejel",10.,50e3),("AX","mldd",2.,10e3),("NK","hutchinson",10.,50e3),("MG","morton",10.,50e3),("GO","gong",10.,50e3)]
    with mp.Pool(6) as p: R_={(r,nm):m for r,nm,m in p.imap_unordered(match,J)}
    for k,m in R_.items(): print(k,len(m),"median distance v4B to reference %.1f km"%m.d.median())
    a=R_[("BL","lange")].merge(R_[("BL","niksejel")],on="event_ID",suffixes=("","_2")); q=np.hypot((a.rlat-a.rlat_2)*111.2,(a.rlon-a.rlon_2)*111.2*np.cos(np.radians(a.rlat))); a=a[q<3].copy(); a["rlat"]=(a.rlat+a.rlat_2)/2; a["rlon"]=(a.rlon+a.rlon_2)/2; a["rdep2"]=a.rdep_2; E=[a.assign(reg="BL")]+[R_[k].assign(reg=r) for r,k in (("AX",("AX","mldd")),("NK",("NK","hutchinson")),("MG",("MG","morton")),("GO",("GO","gong")))]
    s=pd.read_csv(W+"paper_plan/airgun_1218/airgun_flags_v4B.csv"); s=s[s.shot=="airgun shot"]; E.append(pd.DataFrame(dict(event_ID=s.event_id,rt=sec(s.time),rlat=s.ship_lat,rlon=s.ship_lon,rdep=0.,d=s.ship_km,reg="SH")))
    E=pd.concat(E,ignore_index=True)[["reg","event_ID","rt","rlat","rlon","rdep","rdep2","d"]]
    st=stations(); p=pd.read_parquet(BIG[:-5]+"v4b_picks_231.parquet") if False else pd.read_parquet("/wd4/mdenolle_v4b_picks_231.parquet"); p=p[p.event_ID.isin(E.event_ID)].copy(); p["station"]=p.station.astype(str); p["phase"]=p.phase.astype(str); K=[]
    for r,g in E.groupby("reg"):
        i0,i1,j0,j1=cube("MG" if r=="SH" else r); ok=st[(st.x-X0).between(i0+2,i1-3)&(st.y-Y0).between(j0+2,j1-3)].index; q=p[p.event_ID.isin(g.event_ID)&p.station.isin(ok)].drop_duplicates(["event_ID","station","phase"]); n_=q.groupby("event_ID").phase.agg(nP=lambda x:(x=="P").sum(),nS=lambda x:(x=="S").sum()); g=g.merge(n_,left_on="event_ID",right_index=True); g=g[(g.nP+g.nS>=5)&((g.nS>=2)|(r=="SH"))]; rng=np.random.default_rng(231); mx={"BL":1000,"AX":600,"NK":500,"MG":1000,"GO":600,"SH":99}[r]
        g=g.iloc[np.sort(rng.permutation(len(g))[:mx])]; q=q[q.event_ID.isin(g.event_ID)]; K.append((g,q.assign(reg=r))); print(r,"events",len(g),"stations",q.station.nunique(),"cube",(i1-i0,j1-j0),"picks",len(q),"cells %.1f M"%((i1-i0)*(j1-j0)*86/1e6))
    e=pd.concat([a for a,_ in K],ignore_index=True); q=pd.concat([b for _,b in K],ignore_index=True); vv=V.set_index("event_id"); vv=pd.concat([vv,v[~v.event_id.isin(V.event_id)].rename(columns=dict(magnitude="mag")).set_index("event_id")]); e=e.merge(vv[["lat","lon","depth_km","mag","t","v61_ID"]].rename(columns=dict(lat="v_lat",lon="v_lon",depth_km="v_dep",t="v_t")),left_on="event_ID",right_index=True)
    c=c.drop_duplicates("ID").set_index("ID"); e["n_lat"]=e.v61_ID.map(c.lat); e["n_lon"]=e.v61_ID.map(c.lon); e["n_dep"]=e.v61_ID.map(c.depth); e.to_parquet(O+"events.parquet"); q.to_parquet(O+"picks.parquet"); print("total",len(e),"events",len(q),"picks;",q.groupby("reg").station.nunique().to_dict()); print(e.groupby("reg")[["rdep","v_dep","n_dep","d"]].median().round(1)); os.chmod(O+"events.parquet",0o600); os.chmod(O+"picks.parquet",0o600)
