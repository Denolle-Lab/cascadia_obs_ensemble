"""Scores and delivery file. (1) anchored terms from other days, against the anchor catalog. (2) final positions against catalogs that were not anchors. (3) reach flags and shifts. Rules: ../RULES.md"""
from p0 import *
import sys; sys.path.insert(0,W+"paper_plan/nootka_1219/code"); import n1_match as n, multiprocessing as mp
pd.set_option("display.width",250,"display.max_columns",40); rng=np.random.default_rng(232)
E=pd.read_parquet(PR+"events.parquet"); A=pd.read_parquet(PR+"anchors.parquet"); Q=pd.read_parquet(PR+"picks.parquet"); C6=pd.read_parquet(W+"paper_plan/catalog_compare_1214/data/cache_v63.parquet").drop_duplicates("ID").set_index("ID")
en=lambda la,lo,a,b: ((np.asarray(lo)-b)*111.2*np.cos(np.radians(a)),(np.asarray(la)-a)*111.2)
def boot(day,*cols,N=600):
    u,k=np.unique(day,return_inverse=True); ix=[np.flatnonzero(k==i) for i in range(len(u))]; cols=[np.asarray(c) for c in cols]; B=[]
    for _ in range(N): j=np.concatenate([ix[z] for z in rng.integers(0,len(u),len(u))]); B.append([np.median(c[j]) for c in cols]+[np.median(cols[0][j])-np.median(cols[1][j])])
    return np.percentile(B,[2.5,97.5],axis=0)
def row(name,r,d,la,lo,va,vo,ra,ro,day,ids):                                                           # new, v4B, reference
    dn,dv=km(la,lo,ra,ro),km(va,vo,ra,ro); e1,n1=en(la,lo,ra,ro); e0,n0=en(va,vo,ra,ro); b=boot(day,dn,dv); v=E.set_index("event_ID").v61_ID.reindex(ids); d6=km(v.map(C6.lat).values,v.map(C6.lon).values,ra,ro)
    return dict(test=name,reg=r,n=len(dn),days=len(np.unique(day)),new=np.median(dn),new_lo=b[0][0],new_hi=b[1][0],v4B=np.median(dv),v4B_lo=b[0][1],v4B_hi=b[1][1],change=np.median(dn)-np.median(dv),ch_lo=b[0][2],ch_hi=b[1][2],v63=np.nanmedian(d6),east_new=np.median(e1),north_new=np.median(n1),east_v4B=np.median(e0),north_v4B=np.median(n0),within5_new=100*np.mean(dn<5),within5_v4B=100*np.mean(dv<5))
F_=pd.read_parquet(PR+"loc/final.parquet").rename(columns={"ID":"event_ID"}); S=[]
def fdsn(fs): d=pd.concat([pd.read_csv(f,sep="|") for f in fs]); d.columns=[c.strip("# ") for c in d.columns]; return pd.DataFrame(dict(lat=d.Latitude,lon=d.Longitude,mag=d.Magnitude,t=sec(d.Time)))
if __name__=="__main__":
    ho=pd.concat([pd.read_parquet(PR+f"loc/fold{f}.parquet") for f in (0,1)]).rename(columns={"ID":"event_ID"}); h=ho[ho.status=="LOCATED"].merge(A,left_on=["grp","event_ID"],right_on=["reg","event_ID"],suffixes=("","_a"))
    for r in REGS: g=h[h.reg==r]; S.append(row("anchor catalog, other days",r,None,g.lat,g.lon,g.v_lat,g.v_lon,g.rlat.values,g.rlon.values,(g.rt//86400).values,g.event_ID)); print(r,"held-out located",len(g),"of",int((A.reg==r).sum()))
    # reach
    st_terms={r:set(pd.read_csv(PR+f"terms/final_{r}.csv").sta) for r in REGS}; Q["has"]=[s in st_terms[r] for s,r in zip(Q.station,Q.reg)]; sh=Q.groupby(["reg","event_ID"]).has.mean().rename("share").reset_index(); D=E.merge(F_[["grp","event_ID","status","lat","lon","dep","rms","nphs","gap","len3","model"]].rename(columns=dict(grp="reg",lat="n_lat",lon="n_lon",dep="n_dep")),on=["reg","event_ID"],how="left").merge(sh,on=["reg","event_ID"],how="left"); D["near"]=np.nan
    from scipy.spatial import cKDTree
    for r in REGS: a=A[A.reg==r]; tree=cKDTree(np.c_[tuple(xy(a.rlon.values,a.rlat.values))]); k=(D.reg==r)&D.n_lat.notna(); D.loc[k,"near"]=tree.query(np.c_[tuple(xy(D[k].n_lon.values,D[k].n_lat.values))])[0]
    D["located"]=D.status=="LOCATED"; D["in_reach"]=D.located&(D.share>=.8)&(D.near<=D.reg.map(REACH)); D["shift_km"]=km(D.n_lat,D.n_lon,D.lat,D.lon); D["anchor"]=D.event_ID.isin(A.event_ID); D["east"],D["north"]=en(D.n_lat,D.n_lon,D.lat,D.lon); D.to_parquet(PR+"relocated.parquet"); os.chmod(PR+"relocated.parquet",0o600)
    o=[]
    for r,g in D.groupby("reg"): x=g[g.in_reach]; o.append(dict(reg=r,model=MODEL[r],events=len(g),located=int(g.located.sum()),few_picks=int((g.nP+g.nS<5).sum()),rejected=int((g.status.notna()&~g.located).sum()),terms_short=int((g.located&(g.share<.8)).sum()),far=int((g.located&(g.near>REACH[r])).sum()),in_reach=len(x),pct=100*len(x)/len(g),shift=x.shift_km.median(),shift90=x.shift_km.quantile(.9),east=x.east.median(),north=x.north.median(),rms=x.rms.median(),anchors=int((A.reg==r).sum())))
    o=pd.DataFrame(o); o.to_csv(PR+"summary.csv",index=False); print(o.round(2).to_string(index=False))
    # check catalogs
    sys.path.insert(0,"/home/mdenolle/wt_v4b_ds/workflow/12_cascade_driven"); K=n.load(); ck=lambda k: pd.read_parquet(W+f"paper_plan/catalog_compare_1214/data/cache_ref_{k}.parquet")[["lat","lon","mag","t"]]
    import db218_catalog_compare as d8; dd=d8.ld_ncdd(); tc=[c for c in dd.columns if str(dd[c].dtype).startswith("datetime")][0]; low={c.lower():c for c in dd.columns}; dd=pd.DataFrame(dict(lat=dd[low["lat"]].astype(float),lon=dd[low["lon"]].astype(float),mag=np.nan,t=sec(dd[tc].astype(str))))
    CH=[("AX","Wilcock et al. 2016",ck("wilcock"),2.,10e3),("NK","Littel et al. 2023",K["Littel 2023"],10.,50e3),("NK","Earthquakes Canada",fdsn(sorted(__import__("glob").glob(str(d8.NRC_FULL/"nrcan_20*.txt")))),10.,50e3),("GO","N. California double difference",dd,10.,50e3),("GO","Niksejel & Zhang 2026",ck("niksejel"),10.,50e3)]
    for r,nm,c,tw,sw in CH:
        n.TW,n.SW=tw,sw; b=BOX[r]; x=E[E.reg==r][["lat","lon","mag","t","event_ID"]].sort_values("t").reset_index(drop=True); y=c[c.lon.between(b[0]-.4,b[1]+.4)&c.lat.between(b[2]-.4,b[3]+.4)&c.t.notna()].sort_values("t").reset_index(drop=True); M=n.pair(("v",nm,x,y))[4]; ky=dict(zip(zip(x.t.round(3),x.lat.round(5)),x.event_ID)); M["event_ID"]=[ky[k] for k in zip(M.ta.round(3),M.la.round(5))]; g=M.merge(D[D.in_reach],on="event_ID")
        for lab,q in (("all",g),("not anchors",g[~g.anchor])):
            if len(q)<15: print(nm,r,lab,"only",len(q)); continue
            S.append(row(nm+", "+lab,r,None,q.n_lat,q.n_lon,q.la,q.lo,q.lab.values,q.lob.values,(q.tb//86400).values,q.event_ID))
        a=n.pair(("a",nm,A[A.reg==r][["rlat","rlon","rt"]].rename(columns=dict(rlat="lat",rlon="lon",rt="t")).assign(mag=np.nan).sort_values("t").reset_index(drop=True),y))[4]; print(nm,r,"anchor catalog against it:",len(a),"events, median %.2f km, east %.2f north %.2f"%(a.d.median(),a.de.median(),a.dn.median()) if len(a) else "")
    S=pd.DataFrame(S); S.to_csv(PR+"scores.csv",index=False); print(S.round(2).to_string(index=False)); print("ALL_OK")
