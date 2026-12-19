"""Moment-tensor seismograms at the surface of a flat layered medium, own implementation (numpy only).
For every frequency and wavenumber the P-SV (4 unknowns per layer) and SH (2) boundary conditions are solved as one linear system with
scaled exponentials (global matrix, stable at high wavenumber). The point moment tensor enters as a jump of the displacement-stress vector.
Axes: x north, y east, z down. Output: up, radial, transverse (clockwise seen from above), metres for a step of moment in N m."""
import numpy as np
from scipy.special import jv
KM=1e3
def build(model,zs,vpvs,rhof):
    z=[a for a,_ in model]; v=[b for _,b in model]
    if min(abs(zs-a) for a in z)>1e-6: k=int(np.searchsorted(z,zs)); z.insert(k,zs); v.insert(k,v[k-1])
    i=int(np.argmin([abs(a-zs) for a in z])); z=np.array(z)*KM; v=np.array(v)*KM; return np.diff(z),v,v/vpvs,rhof(v/KM)*1e3,i
def rho_birch(v): return np.clip(0.77+0.302*v,1.8,3.4)
def green(model,zs,r_km,dt=0.5,nt=1024,fmax=0.25,vpvs=1.77,qs=200.,free=True,rhof=rho_birch,Lfac=1.3,sg=2.5,t0=20.):
    """Moment rate = Gaussian of standard deviation sg centred at t0 (s); the data get the same Gaussian. Returns G (nr,10,nt) for unit moment: Z[Mzz,M0,Bc,Ac] R[Mzz,M0,Bc,Ac] T[Bs,As]."""
    h,a0,b0,rho,iS=build(model,zs,vpvs,rhof); n=len(a0); r=np.atleast_1d(np.asarray(r_km,float))*KM; T=nt*dt; wi=2*np.pi/T*0.75; nf=int(fmax*T)+1
    L=Lfac*(a0.max()*T+r.max()); dk=2*np.pi/L; spec=np.zeros((len(r),10,nt//2+1),complex); s0=zs*KM
    for jf in range(nf):
        w=2*np.pi*jf/T-1j*wi; lg=np.log(max(abs(w)/(2*np.pi),1e-3))/np.pi; a=a0*(1+lg/(2*qs)+.5j/(2*qs)); b=b0*(1+lg/qs+.5j/qs); mu=rho*b**2; lam=rho*a**2-2*mu
        kmax=min(1.3*abs(w)/b0.min()+10./s0,0.02); k=(np.arange(int(kmax/dk)+1)+.5)*dk; nk=len(k)
        ga=np.sqrt(k[:,None]**2-(w/a)**2); nu=np.sqrt(k[:,None]**2-(w/b)**2); ea=np.exp(-ga[:,:-1]*h); eb=np.exp(-nu[:,:-1]*h); K=k[:,None]
        # displacement-stress columns of down/up P and S in every layer, amplitude 1 at the layer top (down) or bottom (up); S potential scaled by 1/k
        def col(phi,dphi,psi,dpsi): return np.stack([dphi+K**2*psi,K*(phi+dpsi),((2*mu*K**2-rho*w**2)*phi+2*mu*K**2*dpsi),mu*K*(2*dphi+(2*K**2-(w/b)**2)*psi)],-1)   # nk,n,4
        one=np.ones((nk,n)); O=0*one; Pd=col(one,-ga,O,O); Pu=col(one,ga,O,O); Sd=col(O,O,one/K,-nu/K); Su=col(O,O,one/K,nu/K); sc=np.array([1,1,0,0])[None,None]+np.array([0,0,1,1])[None,None]/(rho.mean()*abs(w)*b0.mean()+mu.mean()*K[...,None]*0+abs(mu.mean())*K[...,None])
        rk=K[...,None]; un=1/rk                                        # rows scaled so that all entries are O(1)
        Pd,Pu,Sd,Su=[x*sc*un for x in (Pd,Pu,Sd,Su)]
        top=0 if free else 2; N=4*(n-1)+2+top; A=np.zeros((nk,N,N),complex); B=np.zeros((nk,N,3),complex); c0=top
        row=0
        def cols(j): return c0+4*j
        if free:
            for q,(x,e) in enumerate(((Pd,None),(Sd,None),(Pu,ea),(Su,eb))):
                if n==1 and q>1: break
                A[:,0:2,cols(0)+q]=x[:,0,2:]*(1 if e is None else e[:,0,None])
            row=2
        else:                                                          # whole space: an upgoing half-space above z = 0 with the properties of layer 0
            A[:,0:4,0]=-Pu[:,0]; A[:,0:4,1]=-Su[:,0]
            for q,(x,e) in enumerate(((Pd,None),(Sd,None),(Pu,ea),(Su,eb))): A[:,0:4,cols(0)+q]=x[:,0]*(1 if e is None else e[:,0,None])
            row=4
        lm=lam[iS]+2*mu[iS]; J=np.zeros((nk,4,3),complex); J[:,0,0]=1/lm; J[:,3,0]=-k*lam[iS]/lm; J[:,1,1]=-1/mu[iS]; J[:,3,2]=k; J=J*(sc*un)[:,0,:,None]
        for j in range(1,n):                                           # y(top of layer j) - y(bottom of layer j-1) = jump
            rr=slice(row,row+4); c=cols(j-1)
            A[:,rr,c]=-Pd[:,j-1]*ea[:,j-1,None]; A[:,rr,c+1]=-Sd[:,j-1]*eb[:,j-1,None]; A[:,rr,c+2]=-Pu[:,j-1]; A[:,rr,c+3]=-Su[:,j-1]; c=cols(j)
            A[:,rr,c]=Pd[:,j]; A[:,rr,c+1]=Sd[:,j]
            if j<n-1: A[:,rr,c+2]=Pu[:,j]*ea[:,j,None]; A[:,rr,c+3]=Su[:,j]*eb[:,j,None]
            if j==iS: B[:,rr]=J
            row+=4
        X=np.linalg.solve(A,B); c=cols(0); un0=1/un[:,0]
        y=sum(x[:,0,:2,None]*X[:,None,c+q]*(1 if e is None else e[:,0,None,None]) for q,(x,e) in enumerate(((Pd,None),(Sd,None),(Pu,ea),(Su,eb))))*un0[...,None]; U,V=y[:,0],y[:,1]      # nk,3
        # SH
        wd=np.stack([one,-mu*nu],-1); wu=np.stack([one,mu*nu],-1); s2=np.stack([np.ones((nk,1)),1/(abs(mu.mean())*K)],-1); wd,wu=wd*s2,wu*s2; t2=0 if free else 1; N=2*(n-1)+1+t2; A=np.zeros((nk,N,N),complex); B=np.zeros((nk,N,2),complex); row=0
        if free: A[:,0,0]=wd[:,0,1]; A[:,0,1]=wu[:,0,1]*eb[:,0]; row=1
        else: A[:,0:2,0]=-wu[:,0]; A[:,0:2,1]=wd[:,0]; A[:,0:2,2]=wu[:,0]*eb[:,0,None]; row=2
        J=np.zeros((nk,2,2),complex); J[:,0,0]=-1/mu[iS]; J[:,1,1]=k; J=J*s2[:,0,:,None]
        for j in range(1,n):
            rr=slice(row,row+2); c=t2+2*(j-1); A[:,rr,c]=-wd[:,j-1]*eb[:,j-1,None]; A[:,rr,c+1]=-wu[:,j-1]; A[:,rr,c+2]=wd[:,j]
            if j<n-1: A[:,rr,c+3]=wu[:,j]*eb[:,j,None]
            if j==iS: B[:,rr]=J
            row+=2
        X=np.linalg.solve(A,B); W=X[:,t2]+X[:,t2+1]*eb[:,0,None]
        x=r[:,None]*k; J0,J1=jv(0,x),jv(1,x); J2=2*J1/x-J0; J3=4*J2/x-J1; q=k*dk/(2*np.pi); I=lambda f,g:(f*(g*q)).sum(1); U1,U2,U3=U.T; V1,V2,V3=V.T; W1,W2=W.T
        S=np.stack([I(J0,U1),I(J0,U3),-I(J1,U2),-I(J2,U3), -I(J1,V1),-I(J1,V3),-.5*(I(J0-J2,V2)+I(J0+J2,W1)),-.5*(I(J1-J3,V3)+I(J1+J3,W2)), -.5*(I(J0+J2,V2)+I(J0-J2,W1)),-.5*(I(J1+J3,V3)+I(J1-J3,W2))],1)
        S[:,:4]*=-1; spec[:,:,jf]=S/(1j*w)*np.exp(-1j*w*t0-.5*(w*sg)**2)
    return np.fft.irfft(spec,nt,axis=-1)/dt*np.exp(wi*np.arange(nt)*dt)
def combine(G,M,az):
    """M: (...,6) as Mxx,Myy,Mzz,Mxy,Mxz,Myz (N m; x north, y east, z down); G (10,nt) at azimuth az (degrees from north). Returns (...,3,nt) up, radial, transverse."""
    c,s=np.cos(np.radians(az)),np.sin(np.radians(az)); c2,s2=np.cos(2*np.radians(az)),np.sin(2*np.radians(az)); X,Y,Z,XY,XZ,YZ=np.moveaxis(np.asarray(M,float),-1,0)
    M0=.5*(X+Y); Ac=.5*(X-Y)*c2+XY*s2; As=-.5*(X-Y)*s2+XY*c2; Bc=XZ*c+YZ*s; Bs=-XZ*s+YZ*c
    co=np.stack([np.stack([Z,M0,Bc,Ac],-1)@G[:4],np.stack([Z,M0,Bc,Ac],-1)@G[4:8],np.stack([Bs,As],-1)@G[8:]],-2); return co
def sdr2m(s,d,l):
    s,d,l=[np.radians(np.asarray(x,float)) for x in (s,d,l)]; S,C=np.sin,np.cos
    return np.stack([-(S(d)*C(l)*S(2*s)+S(2*d)*S(l)*S(s)**2),S(d)*C(l)*S(2*s)-S(2*d)*S(l)*C(s)**2,S(2*d)*S(l),S(d)*C(l)*C(2*s)+.5*S(2*d)*S(l)*S(2*s),-(C(d)*C(l)*C(s)+C(2*d)*S(l)*S(s)),-(C(d)*C(l)*S(s)-C(2*d)*S(l)*C(s))],-1)
