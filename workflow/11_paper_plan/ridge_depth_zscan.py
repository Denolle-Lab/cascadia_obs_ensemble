"""Sandbox fixed-depth misfit scan on the v6.1 NonLinLoc travel-time grids (read only; no catalog edit).
For each event: for each fixed depth z' (km, NLL frame), grid-search x, y around the it0 epicentre, origin time solved
in closed form (weighted mean for L2), misfit = weighted RMS. Variants change the pick set or add delays."""
import sys, json, numpy as np, pandas as pd
from scipy.ndimage import map_coordinates
FINE='/wd1/mdenolle_data/reloc_v61/run/time_v6_v0.4.2/'; WIDE='/wd1/mdenolle_data/reloc_v61/run/wide_time_v6_v0.4.2/'
_cache={}
def hdr(path):
    a=open(path+'.hdr').read().split('\n')
    t=a[0].split(); nx,ny,nz=map(int,t[:3]); x0,y0,z0,dx,dy,dz=map(float,t[3:9])
    s=a[1].split(); return dict(nx=nx,ny=ny,nz=nz,x0=x0,y0=y0,z0=z0,dx=dx,dy=dy,dz=dz,sx=float(s[1]),sy=float(s[2]),sz=float(s[3]))
def grid(sta,pha,box):
    """sub-volume of the fine grid (or wide if the box is not inside the fine grid) as (array, header, origin index)"""
    key=(sta,pha)
    if key in _cache: return _cache[key]
    for root in (FINE,WIDE):
        p=f'{root}cascadia3d.{pha}.{sta}.time'
        try: h=hdr(p)
        except FileNotFoundError: continue
        xa,xb,ya,yb,za,zb=box
        ix0=int(np.floor((xa-h['x0'])/h['dx']))-1; ix1=int(np.ceil((xb-h['x0'])/h['dx']))+2
        iy0=int(np.floor((ya-h['y0'])/h['dy']))-1; iy1=int(np.ceil((yb-h['y0'])/h['dy']))+2
        iz0=max(0,int(np.floor((za-h['z0'])/h['dz']))-1); iz1=min(h['nz'],int(np.ceil((zb-h['z0'])/h['dz']))+2)
        if ix0<0 or iy0<0 or ix1>h['nx'] or iy1>h['ny']: continue
        m=np.memmap(p+'.buf',dtype='<f4',mode='r',shape=(h['nx'],h['ny'],h['nz']))
        sub=np.array(m[ix0:ix1,iy0:iy1,iz0:iz1])
        _cache[key]=(sub,h,(ix0,iy0,iz0),root)
        return _cache[key]
    _cache[key]=None; return None
def tt(g,x,y,z):
    sub,h,(ix0,iy0,iz0),_=g
    fi=(x-h['x0'])/h['dx']-ix0; fj=(y-h['y0'])/h['dy']-iy0; fk=(z-h['z0'])/h['dz']-iz0
    return map_coordinates(sub,[fi,fj,fk],order=1,mode='nearest')
def scan(ev, ph, box, zs, half=12.0, step=0.5, delays=None, robust=False):
    """ev: row with x_nll,y_nll; ph: phases (sta, pha, obs (s rel. NLL OT), err). Returns DataFrame over zs."""
    gs=[grid(s,p,box) for s,p in zip(ph.sta,ph.pha)]
    ok=np.array([g is not None for g in gs])
    ph=ph[ok]; gs=[g for g in gs if g is not None]
    obs=ph.obs.to_numpy().copy()
    if delays is not None: obs=obs-delays[ok]           # delay d: model time + d = obs  -> compare obs-d
    w=1.0/np.maximum(ph.err.to_numpy(),0.02)**2
    xs=ev.x_nll+np.arange(-half,half+1e-9,step); ys=ev.y_nll+np.arange(-half,half+1e-9,step)
    X,Y=np.meshgrid(xs,ys,indexing='ij'); X=X.ravel(); Y=Y.ravel()
    out=[]
    for z in zs:
        T=np.stack([tt(g,X,Y,np.full_like(X,z)) for g in gs])        # (nph, npts)
        R=obs[:,None]-T
        if robust:
            ot=np.median(R,axis=0); rr=R-ot; mis=np.sqrt(np.sum(w[:,None]*np.abs(rr)*0.1,axis=0)/w.sum())
        else:
            ot=(w[:,None]*R).sum(0)/w.sum(); rr=R-ot; mis=np.sqrt((w[:,None]*rr**2).sum(0)/w.sum())
        i=np.argmin(mis)
        # refine
        xs2=X[i]+np.arange(-0.5,0.51,0.1); ys2=Y[i]+np.arange(-0.5,0.51,0.1)
        X2,Y2=np.meshgrid(xs2,ys2,indexing='ij'); X2=X2.ravel(); Y2=Y2.ravel()
        T2=np.stack([tt(g,X2,Y2,np.full_like(X2,z)) for g in gs]); R2=obs[:,None]-T2
        ot2=(w[:,None]*R2).sum(0)/w.sum(); rr2=R2-ot2; mis2=np.sqrt((w[:,None]*rr2**2).sum(0)/w.sum())
        j=np.argmin(mis2)
        out.append(dict(z=z,mis=mis2[j],x=X2[j],y=Y2[j],ot=ot2[j],n=len(obs),edge=(abs(X2[j]-ev.x_nll)>half-1 or abs(Y2[j]-ev.y_nll)>half-1)))
    return pd.DataFrame(out)
