"""Collect the cached vertical P snippets of the chosen events and of the airgun shots; causal filters; SNR (RULES_FM.md)."""
import sys, warnings; from pathlib import Path
import numpy as np, pandas as pd
from fractions import Fraction
from obspy import read
from scipy.signal import butter, sosfilt, decimate, resample_poly
warnings.filterwarnings("ignore")
R=Path("/wd1/mdenolle_data/paper_plan/alvin_canyon_1218"); sys.path.insert(0,str(R/"code")); import s1_snippets as S1
EV={26708:"S",26478:"S",26705:"S",28815:"S",105525:"S",152814:"S",152737:"S",47156:"T",47132:"T",47186:"T",47162:"T",27724:"N"}
sh=pd.read_csv("/wd1/mdenolle_data/paper_plan/airgun_1218/airgun_flags_v4B.csv"); SH={int(i):"shot" for i in sh.v61_ID.dropna()}
e=pd.read_parquet(R/"data/events.parquet"); p=pd.read_parquet(R/"data/picks.parquet"); p=p[p.phase=="P"].drop_duplicates(["ID","station"])
SR=100; PRE,POST=4,3; sos=butter(2,1,"hp",fs=SR,output="sos"); sosb=butter(2,[1,10],"bp",fs=SR,output="sos")
rows,W,B=[],[],[]
for ID,z in {**EV,**SH}.items():
    seen=set(); 
    for b in S1.bases(ID):
        f=b/f"{ID}.P.mseed"
        if not f.exists(): continue
        m=pd.read_csv(b/f"{ID}.meta.csv"); m=m[(m.phase=="P")&(m.status=="ok")]
        for tr in read(str(f)):
            k=f"{tr.stats.station}.{tr.stats.network}"; q=m[m.station==k]
            if k in seen or not tr.stats.channel.endswith("Z") or not len(q): continue
            t0=float(q.t_start.iloc[0]); tp=t0+8.0     # snippet = pick -8 s .. +8 s
            x=tr.data.astype(float); x=x-x[:max(int(4*tr.stats.sampling_rate),1)].mean(); sr=round(tr.stats.sampling_rate,3)
            if abs(sr/SR-round(sr/SR))<1e-3 and round(sr/SR)>=2: x=decimate(x,int(round(sr/SR)),ftype="fir",zero_phase=True)
            elif abs(sr-SR)>0.01: fr=Fraction(SR/sr).limit_denominator(100); x=resample_poly(x,fr.numerator,fr.denominator)
            i0=int(round((tp-tr.stats.starttime.timestamp)*SR)) if abs(tr.stats.starttime.timestamp-t0)<1 else 8*SR
            if i0-PRE*SR<0 or i0+POST*SR>len(x): continue
            xh,xb=sosfilt(sos,x),sosfilt(sosb,x); a,c=slice(i0-PRE*SR,i0+POST*SR),PRE*SR
            h,bb=xh[a],xb[a]; n=bb[c-250:c-20].std(); n=n if n>0 else np.nan
            seen.add(k); W.append(h); B.append(bb)
            rows.append(dict(ID=ID,zone=z,station=k,cha=tr.stats.channel,native=sr,snr=np.abs(bb[c-10:c+50]).max()/n,n_std=n))
d=pd.DataFrame(rows); d.to_parquet(R/"fm/traces_meta.parquet"); np.savez_compressed(R/"fm/traces.npz",hp=np.array(W,"f4"),bp=np.array(B,"f4"))
d["ok"]=d.snr>=5; print(d.groupby(["zone","ID"]).agg(n=("ok","size"),ok=("ok","sum")).query("zone!='shot'")); s=d[d.zone=="shot"]; print("shots",s.ID.nunique(),"traces",len(s),"snr>=5",int(s.ok.sum()),"stations",s.station.nunique()); print("kept traces",int((d.ok&(d.zone!='shot')).sum()),"native rates",d.native.value_counts().to_dict())
