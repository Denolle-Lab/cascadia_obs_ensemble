"""Second version of the station-sign test: the phase of the instrument response is taken out of the distant-earthquake traces first."""
import numpy as np, pandas as pd
from obspy import read_inventory, UTCDateTime
R="/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/fm/"; m=pd.read_csv(R+"tele_meta.csv"); Z=np.load(R+"tele.npy"); n=Z.shape[1]; t=np.arange(-55,35,.02)[:n]
inv=read_inventory("/home/mdenolle/cascadia_obs_ensemble/workflow/05_magnitude/station_inventory_v5_slim.xml"); f=np.fft.rfftfreq(2*n,.02); X=[];keep=[];no=[]
for i,r in m.iterrows():
    s,N=r.station.split(".")
    try:
        c=[ch for net in inv.select(network=N,station=s,channel=r.cha,time=UTCDateTime(r.ev)) for q in net for ch in q]; h=c[0].response.get_evalresp_response_for_frequencies(np.maximum(f,1e-3),output="VEL")
    except Exception as e: no.append((r.station,r.ev,type(e).__name__)); continue
    ph=np.exp(1j*np.angle(h)); X.append(np.fft.irfft(np.fft.rfft(Z[i]*np.hanning(n)**.1,2*n)/ph,2*n)[:n]); keep.append((r.ev,r.station,r.cha,c[0].dip,c[0].sensor.description[:40] if c[0].sensor and c[0].sensor.description else ""))
X=np.array(X); k=pd.DataFrame(keep,columns=["ev","station","cha","dip","sensor"]); c=(t>-6)&(t<14); w=(t>-3)&(t<8); L=range(-75,76); out=[]
print("no response",no)
for ev,q in k.groupby("ev"):
    Y=X[q.index]/np.abs(X[q.index][:,c]).max(1,keepdims=True); bb=np.flatnonzero(q.cha.str[0].isin(["B","H"])); ref=Y[bb[0]].copy()
    for it in range(4):
        B=[]
        for v in Y: cc=np.array([np.corrcoef(np.roll(v,-l)[w],ref[w])[0,1] for l in L]); B.append((cc.max(),L[int(cc.argmax())],cc.min(),L[int(cc.argmin())]))
        sg=np.array([1 if b[0]>=-b[2] else -1 for b in B]); sh=[b[1] if s>0 else b[3] for b,s in zip(B,sg)]; ref=np.mean([s*np.roll(v,-l) for v,l,s,b in zip(Y,sh,sg,B) if max(b[0],-b[2])>.6],0)
    if sg[bb].sum()<0: sg=-sg
    for r,s,b in zip(q.itertuples(),sg,B): out.append(dict(ev=ev,station=r.station,cha=r.cha,dip=r.dip,sensor=r.sensor,sign=s,cc=round(max(b[0],-b[2]),2),other=round(min(b[0],-b[2]),2)))
o=pd.DataFrame(out); o.to_csv(R+"station_sign_tele_resp.csv",index=False)
g=o[o.cc>=.6].groupby("station").agg(cha=("cha",lambda x:"/".join(sorted(set(x)))),dip=("dip","first"),n=("sign","size"),mean=("sign","mean"),cc=("cc","max"),other=("other","max")); print(g.to_string())
