"""Free mechanism for each group with SKHASH (composites), OR3 and one variant, source depth 12 +- 5 km."""
import sys; sys.path.insert(0,"/home/mdenolle/cascadia_obs_ensemble_polarity/workflow/09_polarity")
import pandas as pd, db216_skhash as K
from pathlib import Path
R=Path("/wd1/mdenolle_data/paper_plan/alvin_canyon_1218"); p=pd.read_parquet(R/"fm/polarities.parquet"); p=p[~p.station.isin(["HBO.UW","RER.UW"])&(p.dist<=195)].copy(); p.loc[p.station.isin(["B024.PB","B031.PB","MPO.UW"]),"pol"]*=-1
def step(l): 
    o=[]
    for i,(z,v) in enumerate(l):
        if i: o.append((z-.05,l[i-1][1]))
        o.append((z,v))
    return o+[(80,l[-1][1])]
O=[(0,2.5),(2.25,4.25),(6.9,4.9),(10.68,5.8),(14.88,7.0),(19.88,8.0)]; K.VMODELS={"or3":step(O),"or3m30":step(O[:-1]+[(32.02,8.0)])}
s=pd.read_csv(R/"data/stations.csv"); s[["sta","net"]]=s.station.str.split(".",expand=True); ST=pd.DataFrame(dict(station=s.sta,network=s.net,latitude=s.lat,longitude=s.lon,elevation=0.0))
G={"S_all":p[p.zone=="S"],"S_2012":p[(p.zone=="S")&(p.t.dt.year==2012)],"S_2015":p[(p.zone=="S")&(p.t.dt.year>2012)],"T_2013":p[p.zone=="T"],"N_2012":p[p.zone=="N"],"E26708":p[p.ID==26708],"E47156":p[p.ID==47156]}; W=R/"fm/skhash"; W.mkdir(exist_ok=True); out=[]
for k,q in G.items():
    a=q.station.str.split(".",expand=True); d=pd.DataFrame(dict(event_id=k,station=a[0],network=a[1],p_polarity=q.pol.astype(float),origin_latitude=q.elat,origin_longitude=q.elon,origin_depth_km=12.0,horz_uncert_km=1.5,vert_uncert_km=5.0))
    o,ag,log=K.run(k,d,ST,W,["or3","or3m30"],allow_dup=True,extra=dict(max_agap=180,max_pgap=90,delmax=200))
    if o is None or not len(o): print(k,"no solution",log[-300:]); continue
    o.insert(0,"group",k); out.append(o)
r=pd.concat(out); r.to_csv(R/"fm/skhash_out.csv",index=False); print(r.to_string())
