"""Picks of the airgun shots and of the events matched to Lange and Niksejel at Blanco (one pass over the pick table)."""
import numpy as np, pandas as pd, pyarrow.csv as pc, pyarrow.compute as pq, pyarrow as pa
O="/wd1/mdenolle_data/paper_plan/moho_class_1219/"; D="/wd1/mdenolle_data/paper_plan/catalog_compare_1214/data/B/"
P="/wd1/mdenolle_data/tomo_v1/checks/pick_timing_v6/Cascadia_picks_catalog_v4.1tc.csv"
s=pd.read_csv("/wd1/mdenolle_data/paper_plan/airgun_1218/airgun_flags_v4B.csv"); L=pd.read_parquet(D+"match_lange.parquet"); N=pd.read_parquet(D+"match_niksejel.parquet"); N=N[N.region=="Blanco"]
v=pd.read_parquet("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/ingest/v4B_events.parquet",columns=["event_id","v61_ID"]).dropna(); m=dict(zip(v.event_id,v.v61_ID.astype(int)))
b=L[L.v4b_ID.notna()&L.v63_ID.notna()]; print("v63_ID equals v61_ID of the same v4B event: %.3f"%np.mean([m.get(int(a),-1)==int(c) for a,c in zip(b.v4b_ID,b.v63_ID)]))
ids=set(s.v61_ID.dropna().astype(int))|set(L.v63_ID.dropna().astype(int))|set(N.v63_ID.dropna().astype(int)); w=pa.array(sorted(ids),pa.int64()); out=[]
with pc.open_csv(P,read_options=pc.ReadOptions(block_size=1<<26),convert_options=pc.ConvertOptions(column_types={n:(pa.float64() if n.strip() in ("event_ID","raw_event_ID") else pa.string()) for n in pd.read_csv(P,nrows=1).columns})) as r:
    nm={n:n.strip() for n in r.schema.names}; k=[n for n in r.schema.names if nm[n]=="event_ID"][0]
    for t in r: out.append(t.filter(pq.is_in(pq.cast(t[k],pa.int64()),value_set=w)).to_pandas().rename(columns=nm))
p=pd.concat(out,ignore_index=True); p["event_ID"]=p.event_ID.astype(int); p["pick_prob"]=pd.to_numeric(p.pick_prob,errors="coerce")
for c in ("station","phase"): p[c]=p[c].astype(str).str.strip()
p["t"]=pd.to_datetime(p.pick_datetime.astype(str).str.strip(),format="ISO8601",utc=True).astype("datetime64[ns, UTC]").astype("int64")/1e9
p=p.sort_values("pick_prob",ascending=False).drop_duplicates(["event_ID","station","phase"]); p.to_parquet(O+"picks_subset.parquet",index=False); print(p.columns.tolist()); print("picks",len(p),"events",p.event_ID.nunique(),"of",len(ids))
q=p[p.event_ID.isin(s.v61_ID.dropna().astype(int))]; print("shots: events",q.event_ID.nunique(),q.phase.value_counts().to_dict()); print(q.groupby(["station","phase"]).size().unstack(fill_value=0).sort_values("P",ascending=False).to_string())
