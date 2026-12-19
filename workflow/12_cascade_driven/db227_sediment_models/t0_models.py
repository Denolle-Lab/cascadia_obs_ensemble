"""Vertical P and S times under every station in each velocity-model version (1 km locator fields, Earth-flattened)."""
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from pyproj import Proj
W="/wd1/mdenolle_data/"; O=W+"paper_plan/sediment_models_1219/"
T=W+"tomo_v1/models/cascadia_obs_tomo/"; R=W+"tomo_v1/rebuild_mins1/"; S3="/wd4/mdenolle_depthfix/W/model_v053_staging/"; N="{}_nll/model.{}.mod.buf"
F={"start (D-B005)":W+"reloc_v5/model_vpvs176/cascadia3d.{}.mod.buf","v0.1.0 (M0)":T+"v0.1.0_nll/model.{}.mod.buf","v0.3.1":T+"v0.3.1_nll/model.{}.mod.buf","v0.4.1":T+"v0.4.1_nll/model.{}.mod.buf",
   "v0.4.2":W+"reloc_v61/run/work_time_v6_v0.4.2/field_1.{}.buf","v0.5.0":W+"model_v050_staging/models/cascadia_obs_tomo/v0.5.0_nll/model.{}.mod.buf",
   "v0.5.1":R+"start_model_v0.5.1/models/cascadia_obs_tomo/v0.5.1_nll/model.{}.mod.buf","v0.5.2":R+"start_model_v0.5.2/models/cascadia_obs_tomo/v0.5.2_nll/model.{}.mod.buf",
   **{f"v0.5.3-{k}":S3+f"0.5.3-{k}/models/cascadia_obs_tomo/v0.5.3-{k}_nll/model.{{}}.mod.buf" for k in ("A","B","fast")}}
NX,NY,NZ,X0,Y0,Z0,RE=971,1434,86,-513.,-709.,-5.,6371.
zf=lambda z: RE*np.log(RE/(RE-z))
d=pd.read_csv(W+"paper_plan/station_corrections_1218/corrections_table.csv",index_col=0); d=d[d.lat.notna()&d.elev_km.notna()]
x,y=Proj(proj="lcc",lat_0=45.0,lon_0=-125.8,lat_1=41.0,lat_2=49.0,ellps="WGS84")(d.lon.values,d.lat.values); x,y=x/1e3,y/1e3
i,j=np.floor(x-X0).astype(int),np.floor(y-Y0).astype(int); ok=(i>=0)&(i<NX)&(j>=0)&(j<NY)
def one(a):
    name,ph=a; b=np.memmap(F[name].format(ph),dtype="<f4",mode="r",shape=(NX,NY,NZ)); r={}
    for h in (2,5,10):
        o=np.full(len(d),np.nan); fl=np.zeros(len(d),int)
        for n in np.where(ok)[0]:
            zs=-d.elev_km.values[n]; A,B=zf(zs),zf(zs+h); k0,k1=int(np.floor(A-Z0)),int(np.floor(B-Z0)); c=np.asarray(b[i[n],j[n],k0:k1+1],float); e=Z0+np.arange(k0,k1+2); ov=np.clip(np.minimum(e[1:],B)-np.maximum(e[:-1],A),0,None)
            if np.all(np.isfinite(c))&np.all(c>0): o[n]=np.sum(c*ov)
            fl[n]=sum(np.isclose(1/q,f,rtol=1e-3) for q,w in zip(c,ov) if w>0 and q>0 for f in ((1.5,.3) if ph=="P" else (.4,.3)))
        r[f"{name}|t{ph}{h}"]=o; r[f"{name}|fluid{ph}{h}"]=fl
    return r
with ThreadPoolExecutor(8) as ex: res={k:v for r in ex.map(one,[(n,p) for n in F for p in "PS"]) for k,v in r.items()}
q=pd.DataFrame(res,index=d.index)
for n in F:
    for h in (2,5,10): q[f"{n}|SP{h}"]=q[f"{n}|tS{h}"]-q[f"{n}|tP{h}"]
q.to_csv(O+"model_columns.csv"); o=d.obs.values
print("stations",len(d),"inside",int(ok.sum()),"obs",int(o.sum()))
print(pd.DataFrame({n:dict(SP5_obs=q.loc[o,f"{n}|SP5"].median(),SP5_p10=q.loc[o,f"{n}|SP5"].quantile(.1),SP5_p90=q.loc[o,f"{n}|SP5"].quantile(.9),SP2_obs=q.loc[o,f"{n}|SP2"].median(),SP5_land=q.loc[~o,f"{n}|SP5"].median(),fluid_obs=int((q.loc[o,f"{n}|fluidS5"]>0).sum())) for n in F}).T.round(2).to_string())
