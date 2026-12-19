import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R="/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/fm/"; m=pd.read_csv(R+"tele_meta.csv"); Z=np.load(R+"tele.npy"); t=np.arange(-55,35,.02)[:Z.shape[1]]
n=Z[:,(t>-40)&(t<-8)].std(1); c=(t>-6)&(t<14); m["snr"]=np.abs(Z[:,c]).max(1)/n
out=[]; fig,ax=plt.subplots(1,3,figsize=(22,22))
for a,ev in zip(ax,m.ev.unique()):
    q=m[(m.ev==ev)&(m.snr>6)].copy(); X=Z[q.index]/np.abs(Z[q.index][:,c]).max(1,keepdims=True); bb=q.cha.str[0].isin(list("BH")).values
    def best(v,ref):
        w=(t>-3)&(t<8); L=range(-100,101); cc=np.array([np.corrcoef(np.roll(v,-l)[w],ref[w])[0,1] for l in L]); return cc.max(),L[int(cc.argmax())],cc.min(),L[int(cc.argmin())]
    ref=X[np.flatnonzero(bb)[np.argmax(q.snr.values[bb])]].copy()
    for it in range(4):
        B=[best(v,ref) for v in X]; sg=np.array([1 if abs(b[0])>=abs(b[2]) else -1 for b in B]); sh=np.array([b[1] if s>0 else b[3] for b,s in zip(B,sg)]); ok=np.array([max(b[0],-b[2]) for b in B])>.6
        ref=np.mean([s*np.roll(v,-l) for v,l,s,o in zip(X,sh,sg,ok) if o],0)
    if sg.sum()<0: sg=-sg; ref=-ref
    o=np.argsort(q.station.values)
    for y,i in enumerate(o):
        v=np.roll(X[i],-sh[i]); a.plot(t,v*.8+y,color="k" if sg[i]>0 else "r",lw=1.2); a.text(-5.9,y+.15,f"{q.station.values[i]} {q.cha.values[i]} {B[i][0]:.2f} {B[i][2]:.2f}",fontsize=12)
        out.append(dict(ev=ev,station=q.station.values[i],cha=q.cha.values[i],snr=round(q.snr.values[i],1),cc_pos=round(B[i][0],2),cc_neg=round(B[i][2],2),lag=sh[i]/50,sign=sg[i]))
    a.plot(t,ref*.8-1.5,"b",lw=2); a.set(xlim=(-6,10),title=f"{ev}: {len(q)} stations"); a.set_yticks([])
fig.tight_layout(); fig.savefig(R+"tele_check.png",dpi=60)
o=pd.DataFrame(out); o.to_csv(R+"station_sign_tele.csv",index=False); w=o.assign(v=o.sign*np.maximum(o.cc_pos,-o.cc_neg)).pivot_table(index="station",columns="ev",values="v"); print(w.round(2).fillna("").to_string())
