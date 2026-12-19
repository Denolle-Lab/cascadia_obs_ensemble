"""Test B (RULES_SP.md): each station's usual S/P ratio from other earthquakes offshore Oregon and the Blanco east end, 60-250 km away."""
import sys; sys.path.insert(0,"/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/sp/code"); from sp1_measure import *
from obspy.geodetics import gps2dist_azimuth as ga
B="/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/ingest/v4B_events.parquet"
if __name__=="__main__":
    d=pd.read_parquet(R/"sp/ratios.parquet"); d=d[d.ok]; st=pd.read_csv(R/"data/stations.csv").drop_duplicates("station").set_index("station"); sta=[s for s in sorted(set(d.station)) if s in st.index]
    e=pd.read_parquet(B); e=e[e.is_earthquake_v4b.astype(bool)]; a=pd.read_csv("/wd1/mdenolle_data/paper_plan/airgun_1218/airgun_flags_v4B.csv").event_id; e=e[~e.event_id.isin(a)].set_index("event_id"); c=pd.read_parquet(R/"data/events.parquet").set_index("ID"); print("id check",e.loc[26708,["lat","lon","magnitude"]].tolist(),c.loc[26708,["lat","lon","M"]].tolist())
    q=e[e.lat.between(42.8,46)&e.lon.between(-128.2,-124.3)&e.magnitude.between(2.2,4)].copy(); far=np.hypot((q.lat-44.4)*111,(q.lon+124.55)*79)>25; q=q[far]; print("reference events",len(q)); w=picks(q.index); w=w[w.station.isin(sta)]; w["dist"]=[ga(q.lat[i],q.lon[i],st.lat[s],st.lon[s])[0]/1e3 for i,s in zip(w.event_ID,w.station)]; w["az"]=[ga(q.lat[i],q.lon[i],st.lat[s],st.lon[s])[1] for i,s in zip(w.event_ID,w.station)]; w=w[w.dist.between(60,250)]
    w=w.sample(frac=1,random_state=1218).groupby("station").head(60); print("pairs",len(w),"stations",w.station.nunique())
    with ProcessPoolExecutor(32) as ex: o=[x[0] for x in ex.map(one,[(int(r.event_ID),r.station,r.P,r.S,False) for r in w.itertuples()]) if x]
    r=pd.DataFrame(o); print("read",len(r),"errors",r.err.notna().sum() if "err" in r else 0); r["ok"]=(r.aP>=3*r.nP)&(r.aS>=2*r.nS); r["lr"]=np.log10(r.aS/r.aP); r=r.merge(w.rename(columns={"event_ID":"ID"})[["ID","station","dist","az"]],on=["ID","station"]).join(q[["lat","lon","magnitude"]],on="ID"); r.to_parquet(R/"sp/reference.parquet"); g=r[r.ok].groupby("station").lr.agg(["median","size","std"]); g=g[g["size"]>=10]; print(g.round(2).T.to_string())
    d=d.join(g["median"].rename("ref"),on="station").dropna(subset=["ref"]); d["rel"]=d.lr-d.ref; k=d.groupby(["zone","station"]).rel.median().reset_index(); rng=np.random.default_rng(1218)
    for z,x in k.groupby("zone"): v=x.rel.values; b=np.median(v[rng.integers(0,len(v),(1000,len(v)))],1); print(z,"stations",len(v),"median above usual %.2f [%.2f, %.2f]"%(np.median(v),*np.percentile(b,[2.5,97.5])))
    # does the ratio depend on magnitude at fixed station?
    x=r[r.ok&r.station.isin(g.index)].copy(); x["rel"]=x.lr-x.station.map(g["median"]); print("slope of ratio with magnitude: %.2f per unit; with distance %.2f per 100 km; n %d; scatter %.2f"%(np.polyfit(x.magnitude,x.rel,1)[0],np.polyfit(x.dist/100,x.rel,1)[0],len(x),x.rel.std())); k.to_csv(R/"sp/relative_to_usual.csv",index=False)
