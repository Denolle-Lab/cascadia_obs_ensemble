"""Part B scores: relocated v4B events against the independent positions, next to v4B as delivered and v6.3 on the same events. Rules in RULES.md."""
import glob
from r0_common import *
pd.set_option("display.width",250,"display.max_columns",40,"display.max_rows",400); E=pd.read_parquet(O+"events.parquet"); E["grp"]=E.reg.replace("SH","MG"); E["day"]=(E.rt//86400).astype(int); E["rz"]=np.where(E.rdep2.notna(),(E.rdep+E.rdep2)/2,E.rdep)
D=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(O+"loc/*.parquet")) if "/arr_" not in f],ignore_index=True); D=D[D.status=="LOCATED"].rename(columns={"ID":"event_ID"}).drop_duplicates(["model","arm","grp","event_ID"])
km=lambda la,lo,a,b: np.hypot((la-a)*111.2,(lo-b)*111.2*np.cos(np.radians(a))); E["d_v"]=km(E.v_lat,E.v_lon,E.rlat,E.rlon); E["d_n"]=km(E.n_lat,E.n_lon,E.rlat,E.rlon); E["z_v"]=E.v_dep-E.rz; E["z_n"]=E.n_dep-E.rz
X=D[["model","arm","grp","event_ID","lat","lon","dep","rms","nphs","gap"]].merge(E,on=["grp","event_ID"],suffixes=("","_c")); X["d"]=km(X.lat,X.lon,X.rlat,X.rlon); X["dz"]=X.dep-X.rz; X.to_parquet(O+"partB_events.parquet"); os.chmod(O+"partB_events.parquet",0o600); rng=np.random.default_rng(9); S=[]
def boot(g,f,n=600):
    u,k=np.unique(g.day.values,return_inverse=True); ix=[np.flatnonzero(k==i) for i in range(len(u))]; return np.percentile([f(g.iloc[np.concatenate([ix[z] for z in rng.integers(0,len(u),len(u))])]) for _ in range(n)],[2.5,97.5],axis=0)
rho=lambda a,b: a.rank().corr(b.rank())
for (r,m,a),g in X.groupby(["reg","model","arm"]):
    if len(g)<15: continue
    f=lambda q: (q.d.median(),q.dz.median(),q.d.median()-q.d_v.median(),rho(q.dep,q.rz) if r!="SH" else 0.,(q.d-q.d_v).median(),abs(q.dz.median())-abs(q.z_v.median())); v=f(g); c=boot(g,f)
    S.append(dict(reg=r,model=m,arm=a,n=len(g),n_in=int((E.reg==r).sum()),d=v[0],d_lo=c[0][0],d_hi=c[1][0],d_v4B=g.d_v.median(),d_v63=g.d_n.median(),gain=v[2],gain_lo=c[0][2],gain_hi=c[1][2],dz=v[1],dz_lo=c[0][1],dz_hi=c[1][1],dz_v4B=g.z_v.median(),dz_v63=g.z_n.median(),spread=(g.dz.quantile(.75)-g.dz.quantile(.25)),spread_v4B=(g.z_v.quantile(.75)-g.z_v.quantile(.25)),rho=v[3],rho_lo=c[0][3],rho_hi=c[1][3],rho_v4B=rho(g.v_dep,g.rz) if r!="SH" else np.nan,rho_v63=rho(g.n_dep,g.rz) if r!="SH" else np.nan,absdz_change_lo=c[0][5],absdz_change_hi=c[1][5],rms=g.rms.median()))
S=pd.DataFrame(S); S["closer"]=S.gain_hi<0; S["farther"]=S.gain_lo>0; S["depth_not_worse"]=abs(S.dz)<=abs(S.dz_v4B); S["works"]=S.closer&S.depth_not_worse; S.to_csv(O+"partB_scores.csv",index=False)
for a in ("none","self","ref"): print("\n=== arm",a); print(S[S.arm==a][["reg","model","n","d","d_lo","d_hi","d_v4B","d_v63","gain","gain_lo","gain_hi","dz","dz_v4B","dz_v63","spread","spread_v4B","rho","rho_v4B","rho_v63","works"]].round(2).to_string(index=False))
print("\nregions where arm self works, of 5, and where it is farther:"); print(S[(S.arm=="self")&(S.reg!="SH")].groupby("model")[["works","farther"]].sum())
