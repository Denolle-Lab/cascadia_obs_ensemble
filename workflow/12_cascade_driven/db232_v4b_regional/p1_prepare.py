"""All v4B earthquakes of the three boxes, their picks in the region, and every event matched to the anchor catalog. Private files while v4B is unpublished."""
from p0 import *
import multiprocessing as mp, r1_events as r1
def one(r):
    b=BOX[r]; V=r1.V; e=V[V.lon.between(b[0],b[1])&V.lat.between(b[2],b[3])].rename(columns={"event_id":"event_ID"}).copy(); st=stations(); i0,i1,j0,j1=cube(r); ok=st[(st.x-X0).between(i0+2,i1-3)&(st.y-Y0).between(j0+2,j1-3)].index
    m=r1.match((r,ANCHOR[r][0],ANCHOR[r][1],ANCHOR[r][2]))[2]; ids=set(e.event_ID)|set(m.event_ID); p=pd.read_parquet("/wd4/mdenolle_v4b_picks_231.parquet"); p=p[p.event_ID.isin(ids)].copy(); p["station"]=p.station.astype(str); p["phase"]=p.phase.astype(str); fx=pd.read_parquet(W+"paper_plan/distill/runs/cascadia/20261207-v4b-downstream/ingest/v4B_events.parquet",columns=["event_id","time_fix"]); p.loc[p.event_ID.isin(fx[fx.time_fix!=""].event_id),"t"]+=86400.   # 21 events: the delivered pick file is one day early, as their origin times were
    q=p[p.station.isin(ok)].drop_duplicates(["event_ID","station","phase"]); n=q.groupby("event_ID").phase.agg(nP=lambda x:(x=="P").sum(),nS=lambda x:(x=="S").sum())
    e=e.merge(n,left_on="event_ID",right_index=True,how="left").fillna({"nP":0,"nS":0}); e["reg"]=r; m=m.merge(n,left_on="event_ID",right_index=True); m=m[(m.nP+m.nS>=5)&(m.nS>=2)]; vv=V.set_index("event_id"); m["v_lat"]=m.event_ID.map(vv.lat); m["v_lon"]=m.event_ID.map(vv.lon); m["reg"]=r; return e,m,q.assign(reg=r)
if __name__=="__main__":
    with mp.Pool(3) as P: R=P.map(one,REGS)
    for k,f in enumerate(("events","anchors","picks")): d=pd.concat([x[k] for x in R],ignore_index=True); d.to_parquet(PR+f+".parquet"); os.chmod(PR+f+".parquet",0o600)
    for r,(e,m,q) in zip(REGS,R): print(r,"events",len(e),"with 5 picks",int((e.nP+e.nS>=5).sum()),"| anchors",len(m),"in box",int(m.event_ID.isin(e.event_ID).sum()),"median v4B to anchor %.2f km"%m.d.median(),"| picks",len(q),"stations",q.station.nunique())
