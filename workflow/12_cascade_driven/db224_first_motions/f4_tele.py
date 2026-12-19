"""Station signs from deep, distant earthquakes: the P wave has the same sign at every station here. pnwstore vertical traces."""
import sys, warnings; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd; warnings.filterwarnings("ignore")
R=Path("/wd1/mdenolle_data/paper_plan/alvin_canyon_1218"); sys.path[:0]=[str(R/"code"),str(R/"code/vendor")]
import b5_cc_common as C
from obspy import UTCDateTime; from obspy.taup import TauPyModel; from obspy.geodetics import locations2degrees; from scipy.signal import butter,sosfilt,resample_poly
TE={"2012-08-14":("2012-08-14T02:59:38.4",49.80,145.06,583),"2013-05-24":("2013-05-24T05:44:48.9",54.89,153.22,598),"2015-05-30":("2015-05-30T11:23:02.1",27.84,140.49,664)}
p=pd.read_parquet(R/"fm/polarities.parquet"); st=p.drop_duplicates("station")[["station","lat","lon"]]; M=TauPyModel("iasp91")
def one(a):
    ev,sta,la,lo=a; t0,ea,eo,z=TE[ev]; S,N=sta.split(".")
    if N in C.NO_PNWSTORE: return None
    try:
        tt=M.get_travel_times(z,locations2degrees(ea,eo,la,lo),["P"])[0].time; tp=UTCDateTime(t0).timestamp+tt
        rows=C.index_rows(N,S,UTCDateTime(tp-70),UTCDateTime(tp+50)); ch=C.choose_band(rows,None) if len(rows) else None
        if ch is None: return None
        tr,info=C.read_channel(rows,ch[1],tp,tp-60,tp+40)
        if tr is None: return None
        x=tr.data.astype(float); x-=x.mean(); sr=tr.stats.sampling_rate; t=np.arange(len(x))/sr+tr.stats.starttime.timestamp-tp
        g=np.arange(-55,35,.02); out=sosfilt(butter(2,[.3,2],"bp",fs=sr,output="sos"),x); return ev,sta,ch[1],np.interp(g,t,out)
    except Exception as e: return ev,sta,f"{type(e).__name__}:{e}",None
if __name__=="__main__":
    J=[(ev,r.station,r.lat,r.lon) for ev in TE for r in st.itertuples()]
    with ProcessPoolExecutor(8) as ex: o=[x for x in ex.map(one,J) if x]
    bad=[x[:3] for x in o if x[3] is None]; o=[x for x in o if x[3] is not None]; print("traces",len(o),"failed",len(bad),bad[:3])
    pd.DataFrame([x[:3] for x in o],columns=["ev","station","cha"]).to_csv(R/"fm/tele_meta.csv",index=False); np.save(R/"fm/tele.npy",np.array([x[3] for x in o],"f4"))
