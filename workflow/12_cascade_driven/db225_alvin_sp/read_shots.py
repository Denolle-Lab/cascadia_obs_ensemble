"""Records for the airgun figure: 14 minutes at three stations during the shots, and single shots next to an earthquake at the same station."""
import sys, pickle, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,"/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/sp/code"); from sp1_measure import *
m=pd.read_parquet(R/"fm/traces_meta.parquet"); g=pd.read_csv("/wd1/mdenolle_data/paper_plan/airgun_1218/airgun_flags_v4B.csv"); s=m[m.zone=="shot"]; print(s.groupby("station").snr.agg(["size","median","max"]).sort_values("size",ascending=False).head(14).round(1).T.to_string())
g["t"]=pd.to_datetime(g.time,utc=True).astype("int64")/1e9; g=g.sort_values("t"); t=g.t.values; best=max(range(len(t)),key=lambda i:((t>=t[i]-30)&(t<t[i]+810)).sum()); t0=t[best]-60; print("window",U(t0),"catalog shots in it",((t>=t0)&(t<t0+900)).sum(),np.round(np.diff(t[(t>=t0)&(t<t0+900)]),1))
def rd(sta,a,b,lo=2,hi=12):
    S,N=sta.split("."); rows=C.index_rows(N,S,U(a-20),U(b+20)); ch=C.choose_band(rows,None) if len(rows) else None
    if ch is None: return None
    out=[]
    for c in [ch[1]]+list(ch[2] or [])[:2]:
        tr,_=C.read_channel(rows,c,(a+b)/2,a-20,b+20)
        if tr is None: continue
        x=tr.data.astype(float); sr=tr.stats.sampling_rate; x-=np.median(x); y=sosfilt(butter(3,[lo,min(hi,.45*sr)],"bp",fs=sr,output="sos"),x); tt=np.arange(len(y))/sr+tr.stats.starttime.timestamp; out.append((c,tt,y))
    return out
D=dict(t0=t0,shots=g[["t","lat","lon","ship_lat","ship_lon","magnitude","event_id","v61_ID"]].reset_index(drop=True)); stas=["I02D.TA","BABR.UW","H04D.TA","B028.PB","JEDS.UW","M07A.7D","M08A.7D","J33A.7D","J25A.7D","I03D.TA"]
for x in stas:
    r=rd(x,t0,t0+900); D["long",x]=r; print(x,None if not r else [(c,len(y),round(float(np.abs(y).max()),1)) for c,_,y in r])
e=pd.read_parquet(R/"data/events.parquet").set_index("ID"); print(e.columns.tolist()); EQ=[i for i in (152737,26478,105525) ]
for i in EQ:
    ot=pd.Timestamp(e.loc[i,[c for c in e.columns if c in ("t","time","origin")][0]]); ot=ot.tz_localize("UTC") if ot.tz is None else ot
    for x in stas: D["eq",i,x]=(ot.timestamp(),rd(x,ot.timestamp()-10,ot.timestamp()+70))
for k in range(len(g)):
    if abs(g.t.iloc[k]-t0)<86400:
        for x in stas[:5]: D["shot",k,x]=(g.t.iloc[k],rd(x,g.t.iloc[k]-10,g.t.iloc[k]+70))
pickle.dump(D,open(R/"shots/records.pkl","wb"))
