"""Rows of Figure S17: this catalog, the regional relocation and the NonLinLoc comparison catalog on the SAME events. Mendocino is split at 124.6 W (longitude in the check catalog), a split chosen after seeing p6_mendocino.py. Writes compare.csv and the delivery file."""
from p3_score import *
sys.path.insert(0,"/home/mdenolle/wt_v4b_ds/workflow/12_cascade_driven")
D=pd.read_parquet(PR+"relocated.parquet")
def r3(lab,r,n_la,n_lo,v_la,v_lo,ra,ro,day,ids,anc):
    v=E.set_index("event_ID").v61_ID.reindex(ids).values; s=pd.Series(v); a6,o6=s.map(C6.lat).values.astype(float),s.map(C6.lon).values.astype(float); k=np.isfinite(a6); g=[np.asarray(x)[k] for x in (n_la,n_lo,v_la,v_lo,ra,ro,day,a6,o6)]; P={"v4B":(g[2],g[3]),"new":(g[0],g[1]),"v63":(g[7],g[8])}; o=dict(test=lab,reg=r,anchor=anc,n=int(k.sum()),n_all=len(k)); dist={p:km(a,b,g[4],g[5]) for p,(a,b) in P.items()}; u,kk=np.unique(g[6],return_inverse=True); ix=[np.flatnonzero(kk==i) for i in range(len(u))]; B=[]
    for _ in range(600): j=np.concatenate([ix[z] for z in rng.integers(0,len(u),len(u))]); m=[np.median(dist[p][j]) for p in ("v4B","new","v63")]; B.append(m+[m[1]-m[0],m[1]-m[2]])
    c=np.percentile(B,[2.5,97.5],axis=0)
    for i,p in enumerate(("v4B","new","v63")): o[p],o[p+"_lo"],o[p+"_hi"]=np.median(dist[p]),c[0][i],c[1][i]; o["east_"+p]=np.median(en(P[p][0],P[p][1],g[4],g[5])[0])
    o["new_minus_v4B"],o["nv_lo"],o["nv_hi"]=o["new"]-o["v4B"],c[0][3],c[1][3]; o["new_minus_v63"],o["n6_lo"],o["n6_hi"]=o["new"]-o["v63"],c[0][4],c[1][4]; return o
if __name__=="__main__":
    R=[]; ho=pd.concat([pd.read_parquet(PR+f"loc/fold{f}.parquet") for f in (0,1)]).rename(columns={"ID":"event_ID"}); h=ho[ho.status=="LOCATED"].merge(A,left_on=["grp","event_ID"],right_on=["reg","event_ID"],suffixes=("","_a")); W_=-124.6
    def add(lab,r,q,anc): R.append(r3(lab,r,q.n_lat,q.n_lon,q.v_lat,q.v_lon,q.ra.values,q.ro.values,q.day.values,q.event_ID,anc))
    h=h.assign(n_lat=h.lat,n_lon=h.lon,ra=h.rlat,ro=h.rlon,day=h.rt//86400)
    for r in REGS:
        g=h[h.reg==r]
        if r=="GO": add("offshore",r,g[g.ro<W_],True); add("coast and land",r,g[g.ro>=W_],True)
        else: add("",r,g,True)
    import db218_catalog_compare as d8; ck=lambda k: pd.read_parquet(W+f"paper_plan/catalog_compare_1214/data/cache_ref_{k}.parquet")[["lat","lon","mag","t"]]; dd=d8.ld_ncdd(); dd=pd.DataFrame(dict(lat=dd.lat,lon=dd.lon,mag=dd.mag,t=sec(dd.t.astype(str)))); import glob
    for r,nm,c,tw,sw in [("AX","Wilcock et al. 2016",ck("wilcock"),2.,10e3),("NK","Littel et al. 2023",n.load()["Littel 2023"],10.,50e3),("NK","Earthquakes Canada",fdsn(sorted(glob.glob(str(d8.NRC_FULL/"nrcan_20*.txt")))),10.,50e3),("GO","N. California double difference",dd,10.,50e3),("GO","Niksejel & Zhang 2026",ck("niksejel"),10.,50e3)]:
        n.TW,n.SW=tw,sw; b=BOX[r]; x=E[E.reg==r][["lat","lon","mag","t","event_ID"]].sort_values("t").reset_index(drop=True); y=c[c.lon.between(b[0]-.4,b[1]+.4)&c.lat.between(b[2]-.4,b[3]+.4)&c.t.notna()].sort_values("t").reset_index(drop=True); M=n.pair(("v",nm,x,y))[4]; ky=dict(zip(zip(x.t.round(3),x.lat.round(5)),x.event_ID)); M["event_ID"]=[ky[k] for k in zip(M.ta.round(3),M.la.round(5))]; q=M.merge(D[D.in_reach][["event_ID","n_lat","n_lon"]],on="event_ID").assign(v_lat=lambda z:z.la,v_lon=lambda z:z.lo,ra=lambda z:z.lab,ro=lambda z:z.lob,day=lambda z:z.tb//86400)
        if r=="GO": add(nm+", offshore",r,q[q.ro<W_],False); add(nm+", coast and land",r,q[q.ro>=W_],False)
        else: add(nm,r,q,False)
    R=pd.DataFrame(R); R.to_csv(PR+"compare.csv",index=False); print(R[["reg","test","anchor","n","n_all","v4B","new","v63","new_minus_v4B","nv_lo","nv_hi","new_minus_v63","n6_lo","n6_hi","east_v4B","east_new","east_v63"]].round(2).to_string(index=False))
    D["use"]=D.in_reach&~((D.reg=="GO")&(D.lon>=W_)); D.to_parquet(PR+"relocated.parquet"); print(D.groupby("reg")[["located","in_reach","use"]].sum())
