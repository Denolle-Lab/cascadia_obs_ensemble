import pandas as pd, numpy as np
R="/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/"; r=pd.read_csv(R+"fm/readings.csv"); k=pd.read_csv(R+"fm/KEY_do_not_open_before_reading.csv"); m=pd.read_parquet(R+"fm/traces_meta.parquet")
q=r.merge(k,on="panel"); q["pol"]=q.read*q.flip; g=q.groupby("row").pol.agg(list); a=g.map(lambda x:x[0]); b=g.map(lambda x:x[1])
both=(a!=0)&(b!=0); print("traces",len(g),"read twice",int(both.sum()),"agree",int((both&(a==b)).sum()),"disagree",int((both&(a!=b)).sum()),"read once",int(((a!=0)^(b!=0)).sum()),"never",int(((a==0)&(b==0)).sum()))
p=m.loc[g.index[both&(a==b)]].copy(); p["pol"]=a[p.index].values
# station sign from the airgun shots: stack of shot traces aligned on the pick after normalising
z=np.load(R+"fm/traces.npz")["bp"]; s=m[(m.zone=="shot")]; out=[]
from itertools import groupby
for st,x in s.groupby("station"):
    X=z[x.index]; X=X/X[:,150:380].std(axis=1,keepdims=True)
    # align by correlation to the running stack, +-0.15 s
    ref=X[np.argsort(-x.snr.values)[0]].copy(); 
    for it in range(3):
        sh=[max(range(-15,16),key=lambda l:np.dot(np.roll(v,l)[380:480],ref[380:480])) for v in X]; ref=np.mean([np.roll(v,l) for v,l in zip(X,sh)],0)
    n=ref[150:370].std(); w=ref[380:450]; i=np.flatnonzero(np.abs(w)>4*n); out.append(dict(station=st,n=len(x),snr=round(np.abs(ref[380:450]).max()/n,1),first=int(np.sign(w[i[0]])) if len(i) else 0)); np.save(R+f"fm/shotstack_{st}.npy",ref)
o=pd.DataFrame(out); print(o.sort_values("snr",ascending=False).to_string()); o.to_csv(R+"fm/station_sign_shots.csv",index=False)
sta=pd.read_csv(R+"data/stations.csv")[["station","lat","lon","elev_m","seafloor"]]; e=pd.read_parquet(R+"data/events.parquet")[["ID","t","M","lat","lon"]].rename(columns=dict(lat="elat",lon="elon"))
p=p.merge(sta,on="station").merge(e,on="ID"); dx=(p.lon-p.elon)*np.cos(np.radians(p.elat))*111.19; dy=(p.lat-p.elat)*111.19; p["dist"]=np.hypot(dx,dy); p["az"]=np.degrees(np.arctan2(dx,dy))%360
p.to_parquet(R+"fm/polarities.parquet"); print(p.groupby(["zone","ID"]).agg(M=("M","first"),n=("pol","size"),up=("pol",lambda x:int((x>0).sum())),obs=("seafloor","sum")).to_string())
