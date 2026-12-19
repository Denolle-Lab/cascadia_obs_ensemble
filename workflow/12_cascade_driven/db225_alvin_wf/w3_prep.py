"""Long-period displacement traces: response removed, rotated to up/radial/transverse, same Gaussian pulse as the synthetics, signal-to-noise by band."""
import pickle, warnings, sys; from pathlib import Path; import numpy as np, pandas as pd
from obspy import UTCDateTime as U; from obspy.geodetics import gps2dist_azimuth as ga; from scipy.signal import butter, sosfiltfilt
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore"); R=Path("/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/wf"); src=open(R/"code/w0_download.py").read(); ns={}; exec(src[src.index("EV="):src.index("def one")],ns); EV=ns["EV"]
DT,NT,SG,T0=.5,1024,2.5,20.; BANDS={"12-20 s":(1/20,1/12),"15-40 s":(1/40,1/15),"20-50 s":(1/50,1/20)}
def bp(x,b): return sosfiltfilt(butter(3,BANDS[b],"bp",fs=1/DT,output="sos"),x,axis=-1)
def one(k):
    t,la,lo=EV[k]; t=U(t); rows,W=[],[]
    for dc in ("IRIS","NCEDC"):
        f=R/f"data/{k}_{dc}.pkl"
        if not f.exists(): continue
        st,inv=pickle.load(open(f,"rb"))
        for key in sorted({(x.stats.network,x.stats.station) for x in st}):
            s=st.select(network=key[0],station=key[1]).copy(); s.merge(1,fill_value="interpolate")
            try:
                s.trim(t-350,t+390); s.detrend("linear"); s.taper(.05); s.remove_response(inv,output="DISP",pre_filt=(.008,.015,.4,.8),water_level=None)
                co=inv.get_coordinates(s[0].id,t); d,az,baz=ga(la,lo,co["latitude"],co["longitude"])
                if len(s)>=3:
                    try: s.rotate("->ZNE",inventory=inv)
                    except Exception: pass
                z=s.select(component="Z"); n=s.select(component="N"); e=s.select(component="E")
                if not len(z): continue
                g=lambda x: np.interp(np.arange(-300-T0,NT*DT-T0,DT),x[0].times(reftime=t),x[0].data,left=0,right=0)
                z=g(z); h=len(n)>0 and len(e)>0
                if h: n,e=g(n),g(e); b=np.radians(baz); r=-n*np.cos(b)-e*np.sin(b); tt=n*np.sin(b)-e*np.cos(b)
                else: r=tt=np.full(len(z),np.nan)
                X=np.array([z,r,tt]); F=np.fft.rfftfreq(X.shape[1],DT); X=np.fft.irfft(np.fft.rfft(np.nan_to_num(X))*np.exp(-.5*(2*np.pi*F*SG)**2),X.shape[1])
            except Exception as ex: rows.append(dict(ev=k,sta=".".join(key),err=type(ex).__name__)); continue
            n0=int(300/DT); ro=dict(ev=k,sta=".".join(key),cha=s[0].stats.channel[:2],dist=d/1e3,az=az,elev=co["elevation"],hor=h); pre=T0+d/1e3/8.2
            for b in BANDS:
                x=bp(X,b); sig=x[:,n0+int((T0+d/1e3/8.)/DT):n0+int((T0+d/1e3/2.6+30)/DT)]; noi=x[:,int(40/DT):n0-int(10/DT)]
                for c,q in enumerate("URT"): ro[f"snr_{b[:5]}_{q}"]=np.abs(sig[c]).max()/(np.abs(noi[c]).std()*0+noi[c].std()*3+1e-30) if (c==0 or h) else np.nan
            rows.append(ro); W.append(X[:,n0:n0+NT].astype("f4")); ro["i"]=len(W)-1
    return k,rows,np.array(W)
if __name__=="__main__":
    allr=[]
    with ProcessPoolExecutor(9) as ex:
        for k,rows,W in ex.map(one,EV): np.save(R/f"data/{k}.npy",W); allr+=rows
    d=pd.DataFrame(allr); d.to_csv(R/"data/traces.csv",index=False); d=d[d.i.notna()]; pd.set_option("display.width",220)
    for k in EV:
        q=d[d.ev==k]; print(k,"stations",len(q),"| SNR>=1 (peak over 3 sigma) any component:",{b:int((q[[f"snr_{b[:5]}_{c}" for c in "URT"]]>=1).any(axis=1).sum()) for b in BANDS},"| land within 250 km, 12-20 s:",int(((q[["snr_12-20_U","snr_12-20_R","snr_12-20_T"]]>=1).any(axis=1)&(q.dist<250)&(q.elev>0)).sum()))
