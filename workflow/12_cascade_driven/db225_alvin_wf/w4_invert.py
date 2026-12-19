"""Double-couple grid search on long-period waveforms (RULES_WF.md). Usage: w4_invert.py EVENT BAND [maxdist]"""
import sys, json; from pathlib import Path; import numpy as np, pandas as pd
R=Path("/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/wf"); sys.path.insert(0,str(R/"code")); import w1_green as g; from w3_prep import bp,DT,NT,T0,SG
OR3=[(0,2.5),(2.25,4.25),(6.9,4.9),(10.68,5.8),(14.88,7.0),(19.88,8.0)]
MOD={"OR3":OR3,"OR3, mantle at 30 km":OR3[:-1]+[(30,8.0)],"OR3, thick lower crust":[(0,2.5),(2.25,4.25),(6.9,5.6),(10.68,6.2),(20,6.8),(35,8.0)]}; ZS=list(range(4,45,4))
S,D,L=[a.ravel() for a in np.meshgrid(np.arange(0,360,5),np.arange(5,91,5),np.arange(-180,180,5),indexing="ij")]; M=g.sdr2m(S,D,L)
def frame(s,d,l):
    s,d,l=map(np.radians,(s,d,l)); n=np.stack([-np.sin(d)*np.sin(s),np.sin(d)*np.cos(s),-np.cos(d)],-1); u=np.stack([np.cos(l)*np.cos(s)+np.cos(d)*np.sin(l)*np.sin(s),np.cos(l)*np.sin(s)-np.cos(d)*np.sin(l)*np.cos(s),-np.sin(l)*np.sin(d)],-1); t=(n+u)/2**.5; q=(n-u)/2**.5; return np.stack([t,q,np.cross(t,q)],-1)
FR=frame(S,D,L)
def kagan(ref,X=None):
    F=frame(*[np.array(float(a)) for a in ref]); X=FR if X is None else X; m=np.full(len(X),999.)
    for sg in ([1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]): m=np.minimum(m,np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n",X,F*np.array(sg))-1)/2,-1,1))))
    return m
REF={"thrust 2004 July (23/27/112)":(23,27,112),"thrust 2004 August (7/29/119)":(7,29,119),"thrust 2017 and 2012 (5/45/90)":(5,45,90),"left-lateral on 112":(112,90,0),"right-lateral on 112":(112,90,180),"strike-slip 2004 July (81/87/-175)":(81,87,-175),"strike-slip 2004 August (159/87/8)":(159,87,8)}
KG={k:kagan(v) for k,v in REF.items()}; FAM={"thrust":np.flatnonzero(np.min([KG[k] for k in list(REF)[:3]],0)<=20),"fault":np.flatnonzero(np.min([KG[k] for k in ("left-lateral on 112","right-lateral on 112")],0)<=20)}
def load(ev,band,maxd):
    d=pd.read_csv(R/"data/traces.csv"); d=d[(d.ev==ev)&d.i.notna()&(d.dist<=maxd)&(d.elev>0)].copy(); W=np.load(R/f"data/{ev}.npy")[d.i.astype(int)]; X=bp(W.astype(float),band); t=np.arange(NT)*DT-T0; use=d[[f"snr_{band[:5]}_{c}" for c in "URT"]].values>=1
    r=d.dist.values; win=(t[None]>r[:,None]/8.2-8)&(t[None]<r[:,None]/2.3+35); pk=np.abs(np.where(use[:,:,None],X,0)*win[:,None]).max((1,2)); ok=use.any(1)&(pk>0)
    a=np.log10(pk[ok]*(r[ok]/100)**.8); med=np.median(a); ok[np.flatnonzero(ok)[np.abs(a-med)>np.log10(6)]]=False        # response or sensor problem: more than a factor of 6 off the event's own level
    return d[ok].reset_index(drop=True),X[ok],win[ok],use[ok]
def invert(ev,band,maxd,models=MOD,depths=ZS,nboot=500,seed=1,quiet=False,drop=(),tcs=(0,)):
    d,X,win,use=load(ev,band,maxd); k=~d.sta.isin(drop).values; d,X,win,use=d[k].reset_index(drop=True),X[k],win[k],use[k]; r=d.dist.values; ns=len(d); wt=(r/100)**1.0; T=win[:,None]*use[:,:,None]; dd=(X**2*T).sum((1,2))*wt; rng=np.random.default_rng(seed); Bw=rng.multinomial(ns,np.ones(ns)/ns,nboot).T.astype("f4")
    sh=np.arange(-16,17); out=[]; bt={f:np.full(nboot,-9.) for f in FAM}; bt["free"]=np.full(nboot,-9.); best=None
    for mn,mod in models.items():
        for z in depths:
            Gz=g.green(mod,z,r,DT,NT,sg=SG,t0=T0); E=np.stack([np.stack([g.combine(Gz[s],np.eye(6)[j]*1e15,d.az[s]) for j in range(6)]) for s in range(ns)]); E=bp(E,band)                                  # station, 6, comp, time
            H=np.einsum("sict,sjct,sct->sij",E,E,T,optimize=True)*wt[:,None,None]; C=np.stack([np.einsum("sict,sct->si",np.roll(E,q,-1),X*T,optimize=True) for q in sh],1)*wt[:,None,None]   # station, shift, 6
            MH=np.einsum("ni,sij,nj->sn",M,H,M,optimize=True).astype("f4"); P=np.einsum("ni,sqi->sqn",M,C,optimize=True).astype("f4"); bb=None
            for tc in tcs:                                                                   # tcs=(0,): the rule, at most 4 s per station; other values: tests only
                w=np.abs(sh-2*tc)<=8; Pb=P[:,w].max(1); num=np.maximum(Pb.sum(0),0); vr=num**2/(MH.sum(0)*dd.sum()); 
                if bb is None or vr.max()>bb[0]: bb=(vr.max(),tc,vr,Pb)
            _,tc,vr,Pb=bb; i=int(vr.argmax()); r_=dict(model=mn,z=z,vr=vr[i],sdr=(int(S[i]),int(D[i]),int(L[i])),tc=tc,m0=float(Pb[:,i].sum()/MH[:,i].sum()*1e15),i=i)
            for f,ix in FAM.items(): j=ix[vr[ix].argmax()]; r_[f"vr_{f}"]=vr[j]; r_[f"sdr_{f}"]=(int(S[j]),int(D[j]),int(L[j]))
            for f,ix in {**FAM,"free":np.argsort(-vr)[:4000]}.items():
                nb=np.maximum(Pb[:,ix].T@Bw,0)**2/((MH[:,ix].T@Bw)*(dd.astype("f4")@Bw)); bt[f]=np.maximum(bt[f],nb.max(0))
            out.append(r_)
            if best is None or r_["vr"]>best["vr"]: best=dict(r_,vrall=vr,Pb=Pb,MH=MH)
    o=pd.DataFrame(out); o["Mw"]=2/3*(np.log10(o.m0)-9.1); df=bt["thrust"]-bt["fault"]; b=best; i=b["i"]
    res=dict(ev=ev,band=band,stations=ns,traces=int(use.sum()),vr=b["vr"],model=b["model"],z=b["z"],sdr=b["sdr"],Mw=2/3*(np.log10(b["m0"])-9.1),tc=b["tc"],vr_thrust=o.vr_thrust.max(),sdr_thrust=o.loc[o.vr_thrust.idxmax(),"sdr_thrust"],z_thrust=int(o.loc[o.vr_thrust.idxmax(),"z"]),vr_fault=o.vr_fault.max(),sdr_fault=o.loc[o.vr_fault.idxmax(),"sdr_fault"],z_fault=int(o.loc[o.vr_fault.idxmax(),"z"]),thrust_minus_fault=[round(float(x),3) for x in np.percentile(df,[2.5,97.5])],kagan={k:int(v[i]) for k,v in KG.items()})
    return res,o,d,X,win,use,b
if __name__=="__main__":
    ev,band=sys.argv[1:3]; maxd=float(sys.argv[3]) if len(sys.argv)>3 else 250; res,o,d,*_=invert(ev,band,maxd); print(json.dumps(res,default=str)); pd.set_option("display.width",220); print(o.pivot_table(index="z",columns="model",values=["vr","vr_thrust","vr_fault"]).round(3).to_string()); q=o[o.model=="OR3"]; print(q[["z","vr","sdr","Mw","tc","sdr_thrust","sdr_fault"]].to_string())
    o.to_csv(R/f"inv_{ev}_{band[:5]}.csv",index=False); json.dump(res,open(R/f"inv_{ev}_{band[:5]}.json","w"),default=str)
