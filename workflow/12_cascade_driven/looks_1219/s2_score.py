import numpy as np, pandas as pd
O="/wd1/mdenolle_data/paper_plan/moho_class_1219/"; d=pd.read_parquet(O+"shots/residuals.parquet"); rng=np.random.default_rng(2); pd.set_option("display.width",230)
def dem(g):                                                        # shot time out: median over stations, repeated with the station means
    e=g.r-g.groupby("event_ID").r.transform("median"); return e
d["e"]=d.groupby("model",group_keys=False).apply(dem,include_groups=False); w=d.pivot_table(index=["event_ID","station"],columns="model",values="e"); bad=(w.abs().min(axis=1)>1.5); print("picks",len(w),"left out, >1.5 s in every model:",int(bad.sum()))
keep=w[~bad].index; d=d.set_index(["event_ID","station"]).loc[keep].reset_index(); n=d[d.model=="v0.5.2"].groupby("event_ID").size(); d=d[d.event_ID.isin(n[n>=4].index)]; d["e"]=d.groupby("model",group_keys=False).apply(dem,include_groups=False)
M=["start (D-B005)","v0.3.1","v0.4.1","v0.4.2","v0.5.2","v0.5.3-A","v0.5.3-B","v0.5.3-fast"]; S=d.groupby("station").agg(n=("event_ID","nunique"),dist=("dist","median"),sea=("seafloor","first"),z=("sz","first"))
E=d.pivot_table(index="station",columns="model",values="e",aggfunc="median")[M]; print("\nmedian residual by station (s); + = wave later than the model"); print(S.join(E).sort_values("dist").round(2).to_string())
W=d.pivot_table(index=["event_ID","station"],columns="model",values="e")[M]; sta=W.index.get_level_values(1).values; u=np.unique(sta)
def sc(x,wt=None): return {m:np.sqrt(np.average(x[m]**2)) for m in M}
A=pd.DataFrame({"rms_s":sc(W),"mad_s":{m:1.4826*np.median(abs(W[m])) for m in M}}); bs=[]
for _ in range(1000):
    j=np.concatenate([np.where(sta==a)[0] for a in rng.choice(u,len(u))]); bs.append(np.sqrt((W.values[j]**2).mean(0)))
bs=np.array(bs); k=M.index("v0.5.2"); A["rms_lo"],A["rms_hi"]=np.percentile(bs,[2.5,97.5],axis=0); D=bs-bs[:,[k]]; A["vs_v0.5.2"]=A.rms_s-A.rms_s["v0.5.2"]; A["d_lo"],A["d_hi"]=np.percentile(D,[2.5,97.5],axis=0)
off=d[d.seafloor.astype(str)=="True"].groupby("model").e.median(); lan=d[d.seafloor.astype(str)!="True"].groupby("model").e.median(); A["seafloor"],A["land"]=off,lan
def sl(g): g=g[g.n_>=3]; return np.polyfit(g.dist,g.e,1)[0]*100
d["n_"]=d.groupby(["model","event_ID"]).station.transform("size"); A["s_per_100km"]=d.groupby("model").apply(sl,include_groups=False); print("\nshots",d.event_ID.nunique(),"stations",len(u),"picks",len(W)); print(A.round(3).to_string()); A.to_csv(O+"shots/score.csv")
