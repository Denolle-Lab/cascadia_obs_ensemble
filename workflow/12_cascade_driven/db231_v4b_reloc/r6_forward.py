"""One forward check: 1 km grids against 0.5 km grids of the same field, at 8 seafloor stations, P and S, at the reference events within 70 km."""
import subprocess, shutil
from concurrent.futures import ThreadPoolExecutor
from r0_common import *
from r2_grids import H, TR, ENV
fx=pd.read_parquet(O+"fixed_times.parquet"); st=stations(); e=pd.read_parquet(O+"events.parquet"); e["x"],e["y"]=xy(e.rlon.values,e.rlat.values); e["rz"]=np.where(e.rdep2.notna(),(e.rdep+e.rdep2)/2,e.rdep); n=fx[(fx.model=="v0.5.2")&(fx.phase=="S")&(fx.dist<70)].groupby(["reg","station"]).size().reset_index(name="n"); n=n[n.station.map(st.sea)&(n.reg!="SH")].sort_values("n",ascending=False); K=pd.concat([g.head(2) for _,g in n[n.reg.isin(["BL","NK","MG","GO"])].groupby("reg")]); print(K.to_string(index=False))
def one(a):
    r,s,m,ph=a; i0,i1,j0,j1=cube(r); b=np.memmap(f'{BIG}mod/{r}/{m.replace(" ","_")}/m.{ph}.mod.buf',dtype="<f4",mode="r",shape=(i1-i0,j1-j0,86)); cx,cy=int(st.x[s]-X0-i0),int(st.y[s]-Y0-j0); u0,u1,v0,v1=max(0,cx-80),min(i1-i0,cx+80),max(0,cy-80),min(j1-j0,cy+80); q=np.ascontiguousarray(b[u0:u1,v0:v1,:60]); xo,yo=X0+i0+u0,Y0+j0+v0; d=f"{BIG}fwd/{r}_{s}_{m}_{ph}/"; os.makedirs(d,exist_ok=True); out={}
    for h,f in ((1,q),(2,q.repeat(2,0).repeat(2,1).repeat(2,2)/2)):
        f.astype("<f4").tofile(d+f"m{h}.{ph}.mod.buf"); open(d+f"m{h}.{ph}.mod.hdr","w").write(H.format(*f.shape,xo,yo,Z0,"SLOW_LEN").replace("1.000000 1.000000 1.000000",f"{1/h:.6f} {1/h:.6f} {1/h:.6f}")+TR)
        open(d+f"g{h}.in","w").write(f"CONTROL 0 54321\nTRANS LAMBERT WGS-84 45.0 -125.8 41.0 49.0 0.0\nGTFILES {d}m{h} {d}t{h} {ph}\nGTMODE GRID3D ANGLES_NO\nGTSRCE {s} XYZ {st.x[s]:.5f} {st.y[s]:.5f} {st.zf[s]:.5f} 0.0\nGT_PLFD 1.0e-3 0\n"); subprocess.run([BIN+"Grid2Time",d+f"g{h}.in"],stdout=subprocess.DEVNULL,env=ENV); t=np.fromfile(d+f"t{h}.{ph}.{s}.time.buf","<f4").reshape(f.shape); ev=e[(e.reg==r)&e.event_ID.isin(fx[(fx.reg==r)&(fx.station==s)&(fx.dist<70)].event_ID)]; w=np.c_[ev.x-xo,ev.y-yo,zf(ev.rz)-Z0]*h; c=np.floor(w).astype(int); ok=((c>=0)&(c<np.array(f.shape)-1)).all(1); w,c=w[ok],c[ok]; g=w-c; o=np.zeros(len(c))
        for k in np.ndindex(2,2,2): o+=np.prod(np.where(k,g,1-g),axis=1)*t[c[:,0]+k[0],c[:,1]+k[1],c[:,2]+k[2]]
        out[h]=o
    shutil.rmtree(d) if d.startswith(BIG+"fwd/") else None; z=out[1]-out[2]; return dict(reg=r,station=s,depth_km=round(st.z[s],2),model=m,phase=ph,n=len(z),median=np.median(z),p05=np.percentile(z,5),p95=np.percentile(z,95))
J=[(r,s,m,ph) for r,s in zip(K.reg,K.station) for m in ("v0.4.2","v0.5.2","v0.5.3-B") for ph in "PS"]
with ThreadPoolExecutor(24) as ex: T=pd.DataFrame(list(ex.map(one,J)))
T.to_csv(O+"forward_check.csv",index=False); print(T.round(3).to_string(index=False)); print(T.groupby(["model","phase"])["median"].agg(["median","min","max"]).round(3))
