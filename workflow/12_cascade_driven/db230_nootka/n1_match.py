"""Nootka, Explorer and Sovanco: our two catalogs against the Canadian catalogs, epicentres and times only (no depth work, D-B211).
Seafloor arrays: Hutchinson 2020 thesis, SeaJade I (July-September 2010); Hutchinson et al. 2023, both arrays, of which only the 2,866 events of January-November 2014 (SeaJade II) are used here. Regional catalogs: Merrill et al. 2022 (CRESCENT catalog service) and Littel et al. 2023 (Zenodo 6795945); both also used SeaJade stations, so they are not independent of the arrays.
Corrected 2026-12-19: the first version took all 3,918 events of the 2023 list as 2014; 1,052 of them are of 2010.
McBrearty's matcher: one to one, 10 s, 50 km, epicentral. Intervals: resampled days. Writes nootka_matches.parquet (private) and nootka_summary.csv."""
import sys, numpy as np, pandas as pd, multiprocessing as mp
sys.path.insert(0,"/wd1/mdenolle_data/paper_plan/tools/event_matching"); from event_matching import match_catalogs
B="/wd1/mdenolle_data/paper_plan/nootka_1219/"; D=B+"data/"; C="/wd1/mdenolle_data/paper_plan/catalog_compare_1214/data/"; TW=10.; SW=50e3; BOX=(-131.5,-126.0,47.8,50.6)
def hdd(f):                                                                                     # seconds are printed without the decimal point: 1007 is 10.07 s
    a=np.loadtxt(f); s=a[:,15]; t=pd.to_datetime(dict(year=a[:,10],month=a[:,11],day=a[:,12],hour=a[:,13],minute=a[:,14]),utc=True).astype("datetime64[ns, UTC]").astype("int64")/1e9+s/100.; return   pd.DataFrame(dict(lat=a[:,1],lon=a[:,2],dep=a[:,3],mag=a[:,16],t=t))
def cres(f): d=pd.read_csv(f); d["t"]=pd.to_datetime(d.origin_time,utc=True,format="ISO8601").astype("datetime64[ns, UTC]").astype("int64")/1e9; d=d.drop_duplicates(["longitude","latitude","origin_time"]); return d.rename(columns=dict(latitude="lat",longitude="lon",depth="dep",magnitude="mag"))[["lat","lon","dep","mag","t"]]
def reloc(f): a=np.loadtxt(f); t=pd.to_datetime(dict(year=a[:,10],month=a[:,11],day=a[:,12],hour=a[:,13],minute=a[:,14]),utc=True).astype("datetime64[ns, UTC]").astype("int64")/1e9+a[:,15]; return pd.DataFrame(dict(lat=a[:,1],lon=a[:,2],dep=a[:,3],mag=np.nan,t=t))   # seconds with decimals here
def load():
    v=pd.read_parquet("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/ingest/v4B_events.parquet",columns=["event_id","time","lat","lon","magnitude","is_earthquake_v4b"]); v=v[v.is_earthquake_v4b.astype(bool)]; v["t"]=pd.to_datetime(v.time,utc=True).astype("datetime64[ns, UTC]").astype("int64")/1e9; v=v.rename(columns=dict(magnitude="mag"))
    c=pd.read_parquet(C+"cache_v63.parquet").rename(columns=dict(M="mag")); h=pd.read_parquet(C+"cache_ref_hutchinson.parquet")
    K={"this catalog":v,"NonLinLoc":c,"SeaJade I 2010":hdd(D+"hutchinson_2020_thesis/Appendix_Table_A2.txt"),"SeaJade II 2014":h[h.t>=1388534400],"Merrill 2022":cres(D+"merrill_2022/crescent_api_catalog6_sorted.csv"),"Littel 2023":reloc(D+"littel_2023/6795945_hypreloc_fix5_4pr_all.reloc")}
    return {k:d[d.lat.notna()&d.t.between(1262304000,1483228800)][["lat","lon","mag","t"]].sort_values("t").reset_index(drop=True) for k,d in K.items()}
def cutbox(d,m=.6): return d[d.lon.between(BOX[0]-m,BOX[1]+m)&d.lat.between(BOX[2]-m,BOX[3]+m)].reset_index(drop=True)
def pair(a):
    n1,n2,x,y=a; lo,hi=max(x.t.min(),y.t.min())-TW,min(x.t.max(),y.t.max())+TW; x=x[x.t.between(lo,hi)].reset_index(drop=True); y=y[y.t.between(lo,hi)].reset_index(drop=True); T=np.r_[x.t,y.t]; S=np.r_[np.zeros(len(x)),np.ones(len(y))]; I=np.r_[np.arange(len(x)),np.arange(len(y))]; o=np.argsort(T,kind="stable"); cut=np.r_[0,np.flatnonzero(np.diff(T[o])>TW)+1,len(T)]; P=[]
    b=[0]+[c for c in cut[1:-1]]+[len(T)]; keep=[0]
    for c in b[1:]:
        if c-keep[-1]>=3000 or c==len(T): keep.append(c)
    for u,w in zip(keep[:-1],keep[1:]):
        s=o[u:w]; i,j=I[s[S[s]==0]],I[s[S[s]==1]]
        if len(i) and len(j):
            m,_=match_catalogs(np.c_[x.lat[i],x.lon[i],np.zeros(len(i)),x.t[i]],np.c_[y.lat[j],y.lon[j],np.zeros(len(j)),y.t[j]],temporal_win=TW,spatial_win=SW,distance="epicentral",solver="lsa")
            if len(m): P.append(np.c_[i[m[:,0]],j[m[:,1]]])
    P=np.concatenate(P) if P else np.zeros((0,2),int); X,Y=x.iloc[P[:,0]].reset_index(drop=True),y.iloc[P[:,1]].reset_index(drop=True); M=pd.DataFrame(dict(a=n1,b=n2,ta=X.t,la=X.lat,lo=X.lon,ma=X.mag,tb=Y.t,lab=Y.lat,lob=Y.lon,mb=Y.mag)); M["dt"]=M.ta-M.tb; M["de"]=(M.lo-M.lob)*111.2*np.cos(np.radians(M.lab)); M["dn"]=(M.la-M.lab)*111.2; M["d"]=np.hypot(M.de,M.dn); return n1,n2,lo,hi,M
if __name__=="__main__":
    K={k:cutbox(d) for k,d in load().items()}; print({k:len(v) for k,v in K.items()})
    J=[(a,b,K[a],K[b]) for a in ("this catalog","NonLinLoc","Merrill 2022","Littel 2023") for b in ("SeaJade I 2010","SeaJade II 2014")]+[(a,b,K[a],K[b]) for a in ("this catalog","NonLinLoc") for b in ("Merrill 2022","Littel 2023")]
    with mp.Pool(12) as p: R=p.map(pair,J,chunksize=1)
    rng=np.random.default_rng(8); inb=lambda la,lo:(lo.between(BOX[0],BOX[1])&la.between(BOX[2],BOX[3])); S=[]
    for a,b,lo,hi,M in R:
        q=M[inb(M.lab,M.lob)]; x,y=K[a],K[b]; ny=int((inb(y.lat,y.lon)&y.t.between(lo,hi)).sum()); nx=int((inb(x.lat,x.lon)&x.t.between(lo,hi)).sum()); u,k=np.unique((q.tb//86400).values,return_inverse=True); ix=[np.flatnonzero(k==i) for i in range(len(u))]; W=[]
        for _ in range(400 if len(u)>4 else 0): i=np.concatenate([ix[z] for z in rng.integers(0,len(u),len(u))]); W.append((np.median(q.d.values[i]),np.median(q.de.values[i]),np.median(q.dn.values[i])))
        c=np.percentile(W,[2.5,97.5],axis=0).round(1) if W else np.full((2,3),np.nan); S.append(dict(ours=a,reference=b,n_reference=ny,n_ours=nx,matched=len(q),pct_of_reference=round(100*len(q)/max(ny,1)),dist_km=round(q.d.median(),1),dist_lo=c[0,0],dist_hi=c[1,0],east_km=round(q.de.median(),1),east_lo=c[0,1],east_hi=c[1,1],north_km=round(q.dn.median(),1),north_lo=c[0,2],north_hi=c[1,2],dt_s=round(q.dt.median(),2),within10km=round(100*(q.d<10).mean()) if len(q) else np.nan))
    S=pd.DataFrame(S); S.to_csv(B+"nootka_summary.csv",index=False); pd.set_option("display.width",250); print(S.to_string(index=False)); A=pd.concat([r[4] for r in R],ignore_index=True); A.to_parquet(B+"nootka_matches.parquet"); import os; os.chmod(B+"nootka_matches.parquet",0o600)
    for b in ("SeaJade I 2010","SeaJade II 2014"):                                                # the same earthquakes in every catalog
        G={a:A[(A.a==a)&(A.b==b)&inb(A.lab,A.lob)].drop_duplicates(["tb","lab","lob"]).set_index(["tb","lab","lob"]).d for a in ("this catalog","NonLinLoc","Merrill 2022","Littel 2023")}
        for names in (("this catalog","NonLinLoc","Merrill 2022"),("this catalog","NonLinLoc","Merrill 2022","Littel 2023")): q=pd.concat({n:G[n] for n in names},axis=1,join="inner"); print(b,"| same events in",len(names),"catalogs and the seafloor array: n =",len(q),q.median().round(1).to_dict())
