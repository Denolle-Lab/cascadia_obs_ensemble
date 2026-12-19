"""Travel-time grids (NonLinLoc Grid2Time, Podvin-Lecomte, 1 km) for every model, region, phase and station used. Resumable: a finished grid is kept.
python r2_grids.py time | run [models...]"""
import sys, time, subprocess
from concurrent.futures import ThreadPoolExecutor
from r0_common import *
ENV={k:v for k,v in os.environ.items() if k!="LD_LIBRARY_PATH"}; REG=["AX","BL","NK","GO","MG"]
H="{} {} {}  {:.6f} {:.6f} {:.6f}  1.000000 1.000000 1.000000 {} FLOAT\n"; TR="TRANSFORM  LAMBERT RefEllipsoid WGS-84  LatOrig 45.000000  LongOrig -125.800000  FirstStdParal 41.000000  SecondStdParal 49.000000  RotCW 0.000000\n"
key=lambda m: m.replace(" ","_")
def field(m,r,ph):
    d=f"{BIG}mod/{r}/{key(m)}/"; os.makedirs(d,exist_ok=True); i0,i1,j0,j1=cube(r); f=d+f"m.{ph}.mod.buf"
    if not os.path.exists(d+f"m.{ph}.mod.hdr"): np.ascontiguousarray((np.memmap(F[m].format(ph),dtype="<f4",mode="r",shape=NXYZ) if m!="network 1D" else np.memmap(f"/wd4/mdenolle_v62/sens/grids/{ONE_D[r]}/wide_time_sens/work/mod_1.{ph}.mod.buf",dtype="<f4",mode="r",shape=(972,1436,128)))[i0:i1,j0:j1,:NXYZ[2]]).astype("<f4").tofile(f); open(d+f"m.{ph}.mod.hdr","w").write(H.format(i1-i0,j1-j0,NXYZ[2],X0+i0,Y0+j0,Z0,"SLOW_LEN")+TR)
def one(a):
    m,r,ph,s,x,y,z=a; d=f"{BIG}grids/{r}/{key(m)}/"; g=f"{d}cascadia3d.{ph}.{s}.time"
    if os.path.exists(g+".hdr") and os.path.exists(g+".ok"): return 0.
    c=f"{d}in/{ph}.{s}.in"; open(c,"w").write(f"CONTROL 0 54321\nTRANS LAMBERT WGS-84 45.0 -125.8 41.0 49.0 0.0\nGTFILES {BIG}mod/{r}/{key(m)}/m {d}cascadia3d {ph}\nGTMODE GRID3D ANGLES_NO\nGTSRCE {s} XYZ {x:.5f} {y:.5f} {z:.5f} 0.0\nGT_PLFD 1.0e-3 0\n"); t=time.time()
    q=subprocess.run([BIN+"Grid2Time",c],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=ENV,cwd=d)
    i0,i1,j0,j1=cube(r); ok=os.path.exists(g+".buf") and os.path.getsize(g+".buf")==(i1-i0)*(j1-j0)*NXYZ[2]*4
    if ok: open(g+".ok","w").write("")
    else: print("FAILED",a,q.stdout.decode()[-300:],flush=True)
    return time.time()-t if ok else -1.
def jobs(models):
    q=pd.read_parquet(O+"picks.parquet"); q["reg"]=q.reg.replace("SH","MG"); st=stations(); J=[]
    for m in models:
        for r in REG:
            os.makedirs(f"{BIG}grids/{r}/{key(m)}/in",exist_ok=True)
            for s in sorted(q[q.reg==r].station.unique()): J+=[(m,r,ph,s,st.x[s],st.y[s],float(st.zf[s])) for ph in "PS"]
    return J
if __name__=="__main__":
    if sys.argv[1]=="time":
        for r in ("MG","BL"): field("v0.5.2",r,"S"); j=[a for a in jobs(["v0.5.2"]) if a[1]==r and a[2]=="S"][0]; print(r,j[3],"one grid alone: %.1f s"%one(j))
    else:
        ms=sys.argv[2:] or list(F); NP=int(os.environ.get("NP","90")); t0=time.time()
        with ThreadPoolExecutor(12) as ex: list(ex.map(lambda a: field(*a),[(m,r,p) for m in ms for r in REG for p in "PS"]))
        J=jobs(ms); J.sort(key=lambda a: -["AX","NK","GO","BL","MG"].index(a[1])); print(len(J),"grids; fields ready %.0f s"%(time.time()-t0),flush=True)
        with ThreadPoolExecutor(NP) as ex: t=np.array(list(ex.map(one,J)))
        print("done",int((t>=0).sum()),"failed",int((t<0).sum()),"wall %.1f min, median %.1f s"%((time.time()-t0)/60,np.median(t[t>0]) if (t>0).any() else 0),flush=True); sys.exit(int((t<0).any()))
