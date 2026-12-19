import numpy as np, pandas as pd
O="/wd1/mdenolle_data/paper_plan/moho_class_1219/"; d=pd.read_parquet(O+"shots/residuals.parquet"); M=["v0.4.2","v0.5.2","v0.5.3-B","v0.5.3-fast"]; d=d[d.model.isin(M)]
def score(d):
    d=d.copy(); f=lambda g: g.r-g.groupby("event_ID").r.transform("median"); d["e"]=d.groupby("model",group_keys=False).apply(f,include_groups=False)
    w=d.pivot_table(index=["event_ID","station"],columns="model",values="e"); w=w[w.abs().min(axis=1)<1.5]; return np.sqrt((w[M]**2).mean()).round(2)
r={"all":score(d)}; sea=d[d.seafloor.astype(str)=="True"].station.unique()
for a in sea: r["without "+a]=score(d[d.station!=a])
r["land only"]=score(d[~d.station.isin(sea)]); print("rms (s)"); print(pd.DataFrame(r).T.to_string())
c=pd.read_csv("/wd1/mdenolle_data/paper_plan/station_corrections_1218/corrections_table.csv"); q=c[c.station.isin(list(sea)+["I02D.TA","BABR.UW","JEDS.UW","B026.PB","B032.PB","I03D.TA","BLOW.UW"])][["station","P","S","nP","nS"]]
g=d[d.model=="v0.5.2"].copy(); g["e"]=g.r-g.groupby("event_ID").r.transform("median"); q["shots_minus_v0.5.2"]=q.station.map(g.groupby("station").e.median()); q["shots_minus_v0.5.3"]=q.station.map((lambda h:(h.r-h.groupby("event_ID").r.transform("median")).groupby(h.station).median())(d[d.model=="v0.5.3-B"])); print("\nP and S corrections from the earthquakes (McBrearty), against the shots"); print(q.round(2).to_string(index=False)); print("rank corr of the two P delays",round(q.P.corr(q["shots_minus_v0.5.2"],method="spearman"),2))
g["v"]=g.dist/g.tt; print("\nshot picks at the seafloor stations: distance, apparent speed from the catalog origin time"); x=g[g.station.isin(sea)]; print(x.groupby("station").agg(n=("dist","size"),dist=("dist","median"),sd_e=("e","std"),prob=("pick_prob","median")).round(2).to_string())
for a in sea:
    h=g[(g.station==a)]; b=d[(d.model=="v0.5.3-B")&(d.station==a)]; 
    if len(h)>5: print(a,"residual vs distance slope (s per 10 km) v0.5.2 %.2f"%(10*np.polyfit(h.dist,h.e,1)[0]),"distance range %.0f-%.0f km"%(h.dist.min(),h.dist.max()))
