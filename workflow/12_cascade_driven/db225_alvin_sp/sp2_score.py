"""Score S/P ratios and first motions together against the two hypotheses (RULES_SP.md). A: same station, fault end minus trace. B: station and path term from other earthquakes."""
import sys, numpy as np, pandas as pd; R="/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/"; src=open(R+"fm/code/f7_score.py").read(); ns={}
exec(src[:src.index('GR={"fault end, all"')].replace('p.to_parquet(R+"polarities_used.parquet",index=False)',""),ns); takeoff,MOD,ZS,n_,u_,THR,FLT,S,D,L,K=[ns[k] for k in ("takeoff","MOD","ZS","n_","u_","THR","FLT","S","D","L","K")]; pol=ns["p"]
from obspy.geodetics import gps2dist_azimuth as ga
e=pd.read_parquet(R+"data/events.parquet").set_index("ID"); st=pd.read_csv(R+"data/stations.csv").drop_duplicates("station").set_index("station"); d=pd.read_parquet(R+"sp/ratios.parquet"); d=d[d.ok&d.station.isin(st.index)].copy()
x=[ga(e.lat[a],e.lon[a],st.lat[b],st.lon[b]) for a,b in zip(d.ID,d.station)]; d["dist"]=[q[0]/1e3 for q in x]; d["az"]=[q[1] for q in x]; d=d[d.dist.between(20,250)]; VPVS3=1.75**3
def rad(dist,az,mod,zs):
    """log10 S/P radiation ratio for every grid mechanism (grid, obs); amplitudes floored at 10 % of the maximum."""
    i=np.radians(takeoff(MOD[mod],zs,dist)); a=np.radians(az); g=np.stack([np.sin(i)*np.cos(a),np.sin(i)*np.sin(a),np.cos(i)],0); gn,gu=n_@g,u_@g; fp=2*gn*gu; fs=np.sqrt(np.maximum((gn**2+gu**2)-4*gn**2*gu**2,0)); return np.log10(np.maximum(fs,.1)*VPVS3/np.maximum(np.abs(fp),.1))
G={"S":d[d.zone=="S"],"T":d[d.zone=="T"]}; m={z:q.groupby("station").agg(lr=("lr","median"),n=("lr","size"),sd=("lr","std"),dist=("dist","median"),az=("az","median")) for z,q in G.items()}; j=m["S"].join(m["T"],lsuffix="_S",rsuffix="_T",how="inner"); j["obs"]=j.lr_S-j.lr_T; print("ratios kept",len(d),"stations: end",len(m["S"]),"trace",len(m["T"]),"shared",len(j)); print(j.round(2).to_string()); print("scatter of log10 S/P between events at one station: end %.2f trace %.2f"%(m["S"].sd.median(),m["T"].sd.median()))
PS,PT=pol[pol.zone=="S"],pol[pol.zone=="T"]; rng=np.random.default_rng(1218)
def pm(q,mod,zs): i=np.radians(takeoff(MOD[mod],zs,q.dist.values)); a=np.radians(q.az.values); g=np.stack([np.sin(i)*np.cos(a),np.sin(i)*np.sin(a),np.cos(i)],0); return (np.sign((n_@g)*(u_@g))!=q.pol.values).astype("f4")
if __name__=="__main__":
    out=[]; sta=j.index.values; ns_=len(sta); nb=1000; W=rng.multinomial(ns_,np.ones(ns_)/ns_,nb).astype("f4"); ws=[rng.multinomial(PS.station.nunique(),np.ones(PS.station.nunique())/PS.station.nunique(),nb),rng.multinomial(PT.station.nunique(),np.ones(PT.station.nunique())/PT.station.nunique(),nb)]
    idx=[q.station.map({s:i for i,s in enumerate(q.station.unique())}).values for q in (PS,PT)]; best={f:np.full(nb,9e9) for f in ("thrust","fault")}; point={}
    for mod in MOD:
        for zs in ZS:
            rS,rT=rad(j.dist_S.values,j.az_S.values,mod,zs),rad(j.dist_T.values,j.az_T.values,mod,zs); mS,mT=pm(PS,mod,zs),pm(PT,mod,zs)
            for f,ix in (("thrust",THR),("fault",FLT)):
                # every pair of planes inside the family: polarity share of both groups + mean absolute log difference / 0.3
                a=(mS[ix].mean(1)[:,None]*len(PS)+mT[ix].mean(1)[None]*len(PT))/(len(PS)+len(PT)); dif=np.abs((rS[ix][:,None]-rT[ix][None])-j.obs.values).astype("f4"); sp_=dif.mean(2); c=a+sp_/.3; b=np.unravel_index(c.argmin(),c.shape); v=dict(fam=f,mod=mod,z=zs,score=c[b],pol=a[b],sp=sp_[b],end=f"{S[ix[b[0]]]}/{D[ix[b[0]]]}/{L[ix[b[0]]]}",trace=f"{S[ix[b[1]]]}/{D[ix[b[1]]]}/{L[ix[b[1]]]}",best_sp=sp_.min()); out.append(v)
                nS=np.stack([np.bincount(idx[0],mS[k],PS.station.nunique()) for k in ix]); nT=np.stack([np.bincount(idx[1],mT[k],PT.station.nunique()) for k in ix]); cS,cT=np.bincount(idx[0]),np.bincount(idx[1]); flat=dif.reshape(-1,ns_)
                for k0 in range(0,nb,100):
                    s_=slice(k0,k0+100); den=(ws[0][s_]@cS+ws[1][s_]@cT); A=((nS@ws[0][s_].T)[:,None]+(nT@ws[1][s_].T)[None])/den; tot=A.reshape(-1,100)+(flat@W[s_].T)/ns_/.3; best[f][s_]=np.minimum(best[f][s_],tot.min(0))
    o=pd.DataFrame(out); print(o.loc[o.groupby("fam").score.idxmin()].T.to_string()); print("S/P alone, best mean |difference|:",o.groupby("fam").best_sp.min().round(3).to_dict(),"; no mechanism difference at all:",round(j.obs.abs().mean(),3)); q=best["fault"]-best["thrust"]; print("fault minus thrust, score, 95 %%: [%.2f, %.2f]"%tuple(np.percentile(q,[2.5,97.5]))); o.to_csv(R+"sp/scores_A.csv",index=False); j.to_csv(R+"sp/shared_stations.csv")
