"""Checks of the solver: (1) uniform whole space against the exact solution (Aki and Richards 2002, eq. 4.29); (2) splitting a layer changes nothing; (3) Rayleigh-wave speed of a uniform half-space."""
import sys,time; sys.path.insert(0,"/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/wf/code"); import numpy as np, w1_green as g
from scipy.special import erf
dt,nt=.5,512; t=np.arange(nt)*dt; vp,vpvs=6.0,1.75; a,b=vp*1e3,vp*1e3/vpvs; rho=g.rho_birch(np.array(vp))*1e3; sg=2.5; t0=20.
conv=lambda x:x
Mt=lambda t:.5*(1+erf((t-t0)/sg/np.sqrt(2))); Md=lambda t:np.exp(-.5*((t-t0)/sg)**2)/sg/np.sqrt(2*np.pi)
def exact(M,x,y,z):
    r=np.sqrt(x*x+y*y+z*z); G=np.array([x,y,z])/r; D=np.eye(3); u=np.zeros((3,nt)); tau=np.linspace(r/a,r/b,400); I=np.trapezoid(tau[:,None]*Mt(t-tau[:,None]),tau,axis=0) if hasattr(np,"trapezoid") else np.trapz(tau[:,None]*Mt(t-tau[:,None]),tau,axis=0)
    for n in range(3):
        for p in range(3):
            for q in range(3):
                m=M[p,q]
                if m==0: continue
                ggg=G[n]*G[p]*G[q]; u[n]+=m/(4*np.pi*rho)*((15*ggg-3*G[n]*D[p,q]-3*G[p]*D[n,q]-3*G[q]*D[n,p])/r**4*I+(6*ggg-G[n]*D[p,q]-G[p]*D[n,q]-G[q]*D[n,p])/(a*a*r*r)*Mt(t-r/a)-(6*ggg-G[n]*D[p,q]-G[p]*D[n,q]-2*G[q]*D[n,p])/(b*b*r*r)*Mt(t-r/b)+ggg/(a**3*r)*Md(t-r/a)-(G[n]*G[p]-D[n,p])*G[q]/(b**3*r)*Md(t-r/b))
    return u
zs=15.; R=[60.,150.]; mod=[(0,vp),(7,vp),(30,vp)]; T0=time.time(); G=g.green(mod,zs,R,dt,nt,.25,vpvs,1e6,free=False); print("time %.1f s"%(time.time()-T0))
rng=np.random.default_rng(1)
for i,rk in enumerate(R):
    for az in (35.,200.):
        m=rng.normal(size=6)*1e15; M=np.array([[m[0],m[3],m[4]],[m[3],m[1],m[5]],[m[4],m[5],m[2]]]); c,s=np.cos(np.radians(az)),np.sin(np.radians(az)); e=exact(M,rk*1e3*c,rk*1e3*s,-zs*1e3); ex=np.stack([-e[2],e[0]*c+e[1]*s,-e[0]*s+e[1]*c]); sy=conv(g.combine(G[i],m,az)); w=t<110
        print(f"whole space r={rk:.0f} km az={az:.0f}: max difference / max amplitude, up radial transverse =",np.round(np.abs(sy-ex)[:,w].max(1)/np.abs(ex)[:,w].max(1),4))
OR3=[(0,2.5),(2.25,4.25),(6.9,4.9),(10.68,5.8),(14.88,7.0),(19.88,8.0)]; A=g.green(OR3,12.,[120.]); B=g.green(OR3[:3]+[(8.,4.9),(10.68,5.8),(13.5,5.8),(14.88,7.0),(19.88,8.0),(40.,8.0)],12.,[120.]); print("layer split: relative difference",np.abs(A-B).max()/np.abs(A).max())
H=g.green([(0,6.0),(50,6.0)],8.,[200.,350.],vpvs=np.sqrt(3),qs=1e6); from numpy.fft import rfft,irfft
ff=np.fft.rfftfreq(H.shape[-1],.5); bp=np.exp(-.5*((ff-.08)/.015)**2); x=irfft(rfft(np.diff(H[:,0],axis=-1,prepend=0))*bp,H.shape[-1]); cc=np.correlate(x[1],x[0],"full"); lag=(cc.argmax()-(H.shape[-1]-1))*.5; print("Rayleigh speed %.3f km/s, theory %.3f"%(150/lag,.9194*6/np.sqrt(3)))
m=g.sdr2m(*[np.array([x]) for x in (23.,27.,112.)]); print("trace",m[0,:3].sum().round(6))
