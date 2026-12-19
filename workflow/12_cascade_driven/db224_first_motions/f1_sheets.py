"""Blind reading sheets: each kept trace twice, random order, random flip. Station, event and flip go to a key file only."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=Path("/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/fm"); d=pd.read_parquet(R/"traces_meta.parquet"); z=np.load(R/"traces.npz"); H,B=z["hp"],z["bp"]
k=np.flatnonzero((d.snr>=5)&(d.zone!="shot")); g=np.random.default_rng(); q=np.r_[g.permutation(k),g.permutation(k)]; f=g.choice([-1,1],len(q))
pd.DataFrame(dict(panel=range(len(q)),row=q,flip=f,ID=d.ID.values[q],station=d.station.values[q])).to_csv(R/"KEY_do_not_open_before_reading.csv",index=False)
t=(np.arange(H.shape[1])-400)/100; n=48
for s in range(0,len(q),n):
    fig,ax=plt.subplots(8,6,figsize=(20,24)); ax=ax.ravel()
    for a in ax: a.axis("off")
    for a,i in zip(ax,range(s,min(s+n,len(q)))):
        x,y=H[q[i]]*f[i],B[q[i]]*f[i]; w=(t>=-.6)&(t<=.5); c=(t>=-.1)&(t<=.35)
        for v,col,lw in ((y,"#d95f02",1.1),(x,"k",1.6)):
            m=np.abs(v[c]).max(); a.plot(t[w],np.clip(v[w]/m*1.6,-1.15,1.15),color=col,lw=lw)
        a.axhline(0,color=".6",lw=.6); a.axvline(0,color="#1f78b4",lw=.8,ls=":"); a.set(xlim=(-.6,.5),ylim=(-1.2,1.2)); a.set_title(f"{i}",fontsize=17,pad=1,loc="left")
    fig.subplots_adjust(.01,.01,.99,.98,wspace=.04,hspace=.14); fig.savefig(R/f"sheets/sheet_{s//n:02d}.png",dpi=72); plt.close(fig)
print(len(k),"traces",len(q),"panels",-(-len(q)//n),"sheets")
