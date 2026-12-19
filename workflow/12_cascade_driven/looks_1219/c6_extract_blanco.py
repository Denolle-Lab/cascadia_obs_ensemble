"""P and S times of every Blanco earthquake of the paper catalog that has a NonLinLoc v6.3 location (one pass over the pick table)."""
import numpy as np, pandas as pd, pyarrow.csv as pc, pyarrow.compute as pq, pyarrow as pa
O="/wd1/mdenolle_data/paper_plan/moho_class_1219/"; C="/wd1/mdenolle_data/paper_plan/catalog_compare_1214/data/"; P="/wd1/mdenolle_data/tomo_v1/checks/pick_timing_v6/Cascadia_picks_catalog_v4.1tc.csv"
v=pd.read_parquet("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/ingest/v4B_events.parquet"); print(list(v.columns)); a=pd.read_parquet(C+"cache_v4b.parquet"); b=pd.read_parquet(C+"cache_v63.parquet"); print("v4b cache",list(a.columns)); print("v63 cache",list(b.columns))
v=v[v.is_earthquake_v4b.astype(bool)].copy(); p0,p1=np.array([-126.60,43.00]),np.array([-130.45,44.52]); c=np.cos(np.radians(43.8)); u=np.array([(p1-p0)[0]*c,(p1-p0)[1]]); Lk=np.hypot(*u)*111.2; u=u/np.hypot(*u)
v["x"]=((v.lon-p0[0])*c*u[0]+(v.lat-p0[1])*u[1])*111.2; v["y"]=((v.lon-p0[0])*c*-u[1]+(v.lat-p0[1])*u[0])*111.2; v["y"]=-v.y
g=v[v.x.between(-15,Lk+15)&(v.y.abs()<40)].copy(); print("frame length km",round(Lk,1),"| Blanco earthquakes of the paper catalog",len(g),"with a v6.x ID",int(g.v61_ID.notna().sum()))
g.to_parquet(O+"blanco_v4b.parquet"); ids=set(g.v61_ID.dropna().astype(int)); w=pa.array(sorted(ids),pa.int64()); out=[]
cols=pd.read_csv(P,nrows=1).columns; ct={n:(pa.float64() if n.strip() in ("event_ID","raw_event_ID") else pa.string()) for n in cols}
with pc.open_csv(P,read_options=pc.ReadOptions(block_size=1<<26),convert_options=pc.ConvertOptions(column_types=ct)) as r:
    k=[n for n in r.schema.names if n.strip()=="event_ID"][0]
    for t in r: out.append(t.filter(pq.is_in(pq.cast(t[k],pa.int64()),value_set=w)).to_pandas().rename(columns=lambda n:n.strip()))
p=pd.concat(out,ignore_index=True); p["event_ID"]=p.event_ID.astype(int); p["pick_prob"]=pd.to_numeric(p.pick_prob,errors="coerce")
for q in ("station","phase"): p[q]=p[q].astype(str).str.strip()
p["t"]=pd.to_datetime(p.pick_datetime.astype(str).str.strip(),format="ISO8601",utc=True).astype("datetime64[ns, UTC]").astype("int64")/1e9
p=p.sort_values("pick_prob",ascending=False).drop_duplicates(["event_ID","station","phase"])[["event_ID","station","phase","t","pick_prob"]]; p.to_parquet(O+"picks_blanco.parquet",index=False); print("picks",len(p),"events",p.event_ID.nunique(),"of",len(ids))
