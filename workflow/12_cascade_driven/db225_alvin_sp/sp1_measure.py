"""S/P amplitude ratios (RULES_SP.md): three components read from the local archive, 2-8 Hz causal, vector peak of P and S. Keeps traces of the 12 events for the figure."""
import sys, os, warnings, pickle; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd; from scipy.signal import butter, sosfilt; from obspy import UTCDateTime as U
warnings.filterwarnings("ignore"); R=Path("/wd1/mdenolle_data/paper_plan/alvin_canyon_1218"); sys.path[:0]=[str(R/"code"),str(R/"code/vendor")]; import b5_cc_common as C
EV={26708:"S",26478:"S",26705:"S",28815:"S",105525:"S",152814:"S",152737:"S",47156:"T",47132:"T",47186:"T",47162:"T",27724:"N"}
def one(a):
    ID,sta,tp,ts,keep=a; S,N=sta.split(".")
    if N in C.NO_PNWSTORE or ts-tp<1.5: return None
    try:
        rows=C.index_rows(N,S,U(tp-20),U(ts+20)); ch=C.choose_band(rows,None) if len(rows) else None
        if ch is None or len(ch[2])<2: return None
        g=np.arange(-12,ts-tp+12,.01); V=[]
        for c in [ch[1]]+list(ch[2])[:2]:
            tr,_=C.read_channel(rows,c,tp,tp-16,ts+14)
            if tr is None: return None
            x=tr.data.astype(float); sr=tr.stats.sampling_rate; x-=np.median(x); y=sosfilt(butter(3,[2,min(8,.45*sr)],"bp",fs=sr,output="sos"),x); t=np.arange(len(y))/sr+tr.stats.starttime.timestamp-tp; V.append(np.interp(g,t,y,left=np.nan,right=np.nan))
        V=np.array(V); e=np.sqrt((V**2).sum(0)); sp=ts-tp; mx=lambda a,b: np.nanmax(e[(g>=a)&(g<=b)])
        r=dict(ID=ID,station=sta,band=ch[0],sp=sp,aP=mx(-.2,min(2,.8*sp)),nP=mx(-8,-.5),aS=mx(sp-.2,sp+3),nS=mx(sp-2.5,sp-.5) if sp>4 else mx(sp*.5,sp-.3))
        return r,(V.astype("f4") if keep else None)
    except Exception as ex: return dict(ID=ID,station=sta,err=f"{type(ex).__name__}:{str(ex)[:50]}"),None
def picks(ids,raw=True):
    p=pd.read_csv("/home/mdenolle/cascadia_obs_ensemble/data/catalog_v4B/Cascadia_picks_ver_2.csv",skipinitialspace=True,usecols=["event_ID","pick_datetime","station","phase","pick_prob"]); p.columns=[c.strip() for c in p.columns]; p=p[p.event_ID.isin(ids)]; p["t"]=pd.to_datetime(p.pick_datetime.str.strip(),utc=True).astype("int64")/1e9; w=p.sort_values("pick_prob").pivot_table(index=["event_ID","station"],columns="phase",values="t",aggfunc="last").dropna().reset_index(); return w
if __name__=="__main__":
    e=pd.read_parquet(R/"data/events.parquet").set_index("ID"); p=pd.read_parquet(R/"data/picks.parquet"); print(p.columns.tolist()); p=p[p.ID.isin(EV)]; w=p.pivot_table(index=["ID","station"],columns="phase",values="t_hdr",aggfunc="first").dropna().reset_index(); J=[(int(r.ID),r.station,r.P,r.S,True) for r in w.itertuples()]
    with ProcessPoolExecutor(16) as ex: o=[x for x in ex.map(one,J) if x]
    d=pd.DataFrame([x[0] for x in o]); print("pairs",len(J),"read",len(d),"errors",d.err.notna().sum() if "err" in d else 0); W=[x[1] for x in o if x[1] is not None]; d["i"]=-1; d.loc[[k for k,x in enumerate(o) if x[1] is not None],"i"]=range(len(W)); d["zone"]=d.ID.map(EV); d["ok"]=(d.aP>=3*d.nP)&(d.aS>=2*d.nS); d["okP"]=d.aP>=3*d.nP; d["okS"]=d.aS>=2*d.nS; d["lr"]=np.log10(d.aS/d.aP); d.to_parquet(R/"sp/ratios.parquet"); pickle.dump(W,open(R/"sp/traces.pkl","wb")); print(d.groupby(["zone","ID"])[["okP","okS","ok"]].sum().join(d.groupby(["zone","ID"]).size().rename("n")))
