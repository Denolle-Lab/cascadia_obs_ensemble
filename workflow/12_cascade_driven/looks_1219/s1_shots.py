"""Airgun shots as a depth-free score of the velocity models (look of 2026-12-19). Known: position and depth of the source (ship track, sea surface).
Unknown: shot time, one value per shot, taken out as the median over stations. P only. Times: NonLinLoc Grid2Time (Podvin-Lecomte, 1 km), from each station."""
import subprocess, os, shutil, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from pyproj import Proj
O="/wd1/mdenolle_data/paper_plan/moho_class_1219/"; TMP="/wd4/mdenolle_shots_1219/"; os.makedirs(TMP,exist_ok=True); G2T="/wd1/mdenolle_data/reloc_v5/src/NonLinLoc/src/bin/Grid2Time"
W="/wd1/mdenolle_data/"; T=W+"tomo_v1/models/cascadia_obs_tomo/"; R=W+"tomo_v1/rebuild_mins1/"; S3="/wd4/mdenolle_depthfix/W/model_v053_staging/"
F={"start (D-B005)":W+"reloc_v5/model_vpvs176/cascadia3d.P.mod.buf","v0.3.1":T+"v0.3.1_nll/model.P.mod.buf","v0.4.1":T+"v0.4.1_nll/model.P.mod.buf","v0.4.2":W+"reloc_v61/run/work_time_v6_v0.4.2/field_1.P.buf",
   "v0.5.2":R+"start_model_v0.5.2/models/cascadia_obs_tomo/v0.5.2_nll/model.P.mod.buf",**{f"v0.5.3-{k}":S3+f"0.5.3-{k}/models/cascadia_obs_tomo/v0.5.3-{k}_nll/model.P.mod.buf" for k in ("A","B","fast")}}
N=(971,1434,86); X0,Y0,Z0=-513.,-709.,-5.
s=pd.read_csv("/wd1/mdenolle_data/paper_plan/airgun_1218/airgun_flags_v4B.csv"); s=s[(s.shot=="airgun shot")&s.v61_ID.notna()].copy(); s["ID"]=s.v61_ID.astype(int)
p=pd.read_parquet(O+"picks_subset.parquet"); p=p[p.event_ID.isin(s.ID)&(p.phase=="P")]
st=pd.read_csv("/wd1/mdenolle_data/picks_share/stations/stations_ver5_v6.csv"); st["sta"]=st.station+"."+st.network; st=st[st.sta.isin(p.station)].drop_duplicates("sta").set_index("sta"); print("stations",len(st),"of",p.station.nunique())
pr=Proj(proj="lcc",lat_0=45.0,lon_0=-125.8,lat_1=41.0,lat_2=49.0,ellps="WGS84"); xy=lambda lo,la: np.array(pr(lo,la))/1e3
st["x"],st["y"]=xy(st.lon.values,st.lat.values); s["x"],s["y"]=xy(s.ship_lon.values,s.ship_lat.values); st["z"]=-st.elev_m/1000
import sys; sys.path[:0]=["/home/mdenolle/wt_v4b_ds/workflow/12_cascade_driven","/home/mdenolle/wt_v4b_ds/workflow/11_paper_plan"]; import db212_science_figs as G
lon,lat,z=G.gebco((-126,-123.5,43.5,45.2),1); s["water"]=[max(0.,-z[np.argmin(abs(lat-b)),np.argmin(abs(lon-a))]/1000) for a,b in zip(s.ship_lon,s.ship_lat)]; print("water depth at the shots (km)",s.water.describe().round(3).to_dict())
pad=45; i0=int(min(st.x.min(),s.x.min())-pad-X0); i1=int(max(st.x.max(),s.x.max())+pad-X0); j0=int(min(st.y.min(),s.y.min())-pad-Y0); j1=int(max(st.y.max(),s.y.max())+pad-Y0); K=61; n=(i1-i0,j1-j0,K); print("grid",n)
H="{} {} {}  {:.6f} {:.6f} {:.6f}  1.000000 1.000000 1.000000 SLOW_LEN FLOAT\nTRANSFORM  LAMBERT RefEllipsoid WGS-84  LatOrig 45.000000  LongOrig -125.800000  FirstStdParal 41.000000  SecondStdParal 49.000000  RotCW 0.000000\n".format(*n,X0+i0,Y0+j0,Z0)
for k,(m,f) in enumerate(F.items()):
    b=np.memmap(f,dtype="<f4",mode="r",shape=N)[i0:i1,j0:j1,:K]; np.ascontiguousarray(b).astype("<f4").tofile(TMP+f"m{k}.P.mod.buf"); open(TMP+f"m{k}.P.mod.hdr","w").write(H)
def run(a):
    k,sta=a; d=TMP+f"r_{k}_{sta}/"; os.makedirs(d,exist_ok=True); r=st.loc[sta]
    open(d+"g.in","w").write(f"CONTROL 0 54321\nTRANS LAMBERT WGS-84 45.0 -125.8 41.0 49.0 0.0\nGTFILES {TMP}m{k} {d}t P\nGTMODE GRID3D ANGLES_NO\nGTSRCE {sta} XYZ {r.x:.5f} {r.y:.5f} {r.z:.5f} 0.0\nGT_PLFD 1.0e-3 0\n")
    q=subprocess.run([G2T,d+"g.in"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env={k_:v for k_,v in os.environ.items() if k_!="LD_LIBRARY_PATH"}); f=d+f"t.P.{sta}.time.buf"
    if not os.path.exists(f): print(k,sta,q.stdout.decode()[-300:]); return k,sta,np.full(len(s),np.nan)
    t=np.fromfile(f,"<f4").reshape(n); u=np.c_[s.x-(X0+i0),s.y-(Y0+j0),s.water-Z0]; c=np.floor(u).astype(int); w=u-c; o=np.zeros(len(s))
    for dx in (0,1):
        for dy in (0,1):
            for dz in (0,1): o+=np.prod(np.where([dx,dy,dz],w,1-w),axis=1)*t[c[:,0]+dx,c[:,1]+dy,c[:,2]+dz]
    shutil.rmtree(d); return k,sta,o
with ThreadPoolExecutor(40) as ex: res=list(ex.map(run,[(k,a) for k in range(len(F)) for a in st.index]))
M=list(F); out=[]
for k,sta,o in res: out.append(pd.DataFrame(dict(model=M[k],station=sta,event_ID=s.ID.values,T=o)))
t=pd.concat(out); d=p[["event_ID","station","t","pick_prob"]].merge(s[["ID","x","y","water","time"]].rename(columns={"ID":"event_ID"}),on="event_ID").merge(st[["x","y","z","seafloor"]].rename(columns={"x":"sx","y":"sy","z":"sz"}),left_on="station",right_index=True)
d["dist"]=np.hypot(d.x-d.sx,d.y-d.sy); d["t0cat"]=pd.to_datetime(d.time,utc=True).astype("datetime64[ns, UTC]").astype("int64")/1e9; d=d.merge(t,on=["event_ID","station"]); d["tt"]=d.t-d.t0cat-d.water/1.5; d["r"]=d.tt-d["T"]
d.to_parquet(O+"shots/residuals.parquet",index=False); print(len(d)//len(F),"picks; missing",int(d["T"].isna().sum())); shutil.rmtree(TMP)
