"""Shared paths, regions and models for the v4B relocation test (2026-12-19)."""
import os, numpy as np, pandas as pd
from pyproj import Proj
O="/wd1/mdenolle_data/paper_plan/v4b_reloc_1219/"; BIG="/wd4/mdenolle_231/"; W="/wd1/mdenolle_data/"; BIN=W+"reloc_v5/src/NonLinLoc/src/bin/"
T=W+"tomo_v1/models/cascadia_obs_tomo/"; R=W+"tomo_v1/rebuild_mins1/"; S3="/wd4/mdenolle_depthfix/W/model_v053_staging/"; N="{}_nll/model.{{}}.mod.buf"
F={"start":W+"reloc_v5/model_vpvs176/cascadia3d.{}.mod.buf","v0.3.1":T+N.format("v0.3.1"),"v0.4.2":W+"reloc_v61/run/work_time_v6_v0.4.2/field_1.{}.buf","v0.5.0":W+"model_v050_staging/models/cascadia_obs_tomo/"+N.format("v0.5.0"),
   "v0.5.2":R+"start_model_v0.5.2/models/cascadia_obs_tomo/"+N.format("v0.5.2"),**{f"v0.5.3-{k}":S3+f"0.5.3-{k}/models/cascadia_obs_tomo/"+N.format(f"v0.5.3-{k}") for k in ("A","B","fast","central")}}
ONE_D={"BL":"CJ1","AX":"CJ1","NK":"CJ1","MG":"CO0","GO":"CMEN"}; F["network 1D"]="1D"   # location models of the land networks: PNSN Juan de Fuca, PNSN northern Oregon, NCSN Mendocino (fields of the test of 2026-12-05, 972 x 1436 x 128, same origin)
NXYZ=(971,1434,86); X0,Y0,Z0=-513.,-709.,-5.; RE=6371.
zf=lambda z: RE*np.log(RE/(RE-np.asarray(z,float))); zu=lambda z: RE*(1-np.exp(-np.asarray(z,float)/RE))
pr=Proj(proj="lcc",lat_0=45.0,lon_0=-125.8,lat_1=41.0,lat_2=49.0,ellps="WGS84"); xy=lambda lo,la: np.array(pr(np.asarray(lo),np.asarray(la)))/1e3
BOX={"BL":(-130.6,-126.4,42.8,44.7),"AX":(-130.3,-129.7,45.7,46.2),"NK":(-130.0,-126.2,48.4,50.2),"MG":(-126.3,-123.0,43.3,48.6),"GO":(-125.1,-123.3,39.9,41.0)}; PAD={"BL":70,"AX":60,"NK":60,"MG":50,"GO":90}; NAME={"BL":"Blanco","AX":"Axial","NK":"Nootka","MG":"Oregon-Washington margin","GO":"Mendocino","SH":"airgun shots"}
def cube(r):
    a,b,c,d=BOX[r]; g=np.array([xy(lo,la) for lo in np.linspace(a,b,9) for la in np.linspace(c,d,9)]); p=PAD[r]; i0=max(0,int(g[:,0].min()-p-X0)); i1=min(NXYZ[0],int(g[:,0].max()+p-X0)); j0=max(0,int(g[:,1].min()-p-Y0)); j1=min(NXYZ[1],int(g[:,1].max()+p-Y0)); return i0,i1,j0,j1
def stations():
    s=pd.read_csv(W+"picks_share/stations/stations_ver5_v6.csv"); s["sta"]=s.station+"."+s.network; s=s.drop_duplicates("sta").set_index("sta"); s["x"],s["y"]=xy(s.lon.values,s.lat.values); s["z"]=-s.elev_m/1000; s["zf"]=zf(s.z); s["sea"]=s.seafloor.astype(str)=="True"; s["cls"]=np.where(~s.sea,"land",np.where(s.z<2.0,"shelf/slope","deep sea")); s.loc[(s.sea)&s.lat.between(45.7,46.2)&s.lon.between(-130.4,-129.6),"cls"]="Axial"; return s
sec=lambda t: pd.to_datetime(t,utc=True,format="ISO8601").astype("datetime64[ns, UTC]").astype("int64").values/1e9
