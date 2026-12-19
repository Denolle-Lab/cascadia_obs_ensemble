"""Three classes for the Blanco earthquakes of the paper catalog: crust, mantle, unclassified. No new location; Moho fixed 6 km below the seafloor.
1 both published catalogs (Lange 2026 read below sea level; Niksejel & Zhang 2026) place the event on the same side: their class
2 they disagree: unclassified
3 other events: logistic rule learned on class-1 events (v6.3 and v4B depth below seafloor, S minus P and distance at the nearest station, v6.3 depth error), only if that station is < 15 km away, inside the months covered by the training events, east of 180 km along strike, and the probability is > 0.8.
  West of 180 km the held-out rule has no skill (no mantle call was right; crust calls only match the base rate), so it is not used there
4 all else: unclassified
Accuracy from 0.25 degree blocks along the transform that were held out."""
import numpy as np, pandas as pd, sys
O="/wd1/mdenolle_data/paper_plan/moho_class_1219/"; C="/wd1/mdenolle_data/paper_plan/catalog_compare_1214/data/"; k="v63_ID"; F=["z6","z4","sp","r","sigz"]; HI=.8; RM=15; rng=np.random.default_rng(11)
L=pd.read_parquet(C+"B/match_lange.parquet"); N=pd.read_parquet(C+"B/match_niksejel.parquet"); print("v4b_zA minus v4b_depth: max abs",(L.v4b_zA-L.v4b_depth).abs().max(),"| v63_z minus v63_depth",(L.v63_z-L.v63_depth).abs().max())
g=pd.read_parquet(O+"blanco_v4b.parquet"); g=g.rename(columns={"event_id":"v4b_ID"}); g["ID"]=g.v61_ID; a=pd.read_parquet(C+"cache_v4b.parquet").set_index("ID"); b=pd.read_parquet(C+"cache_v63.parquet"); b["ID"]=b.ID.astype(int); b=b.drop_duplicates("ID").set_index("ID")
g["z4"]=g.v4b_ID.map(a.depth)-g.v4b_ID.map(a.sf_bsl); g["z6"]=g.ID.map(b.depth)-g.ID.map(b.sf_bsl); g["sigz"]=g.ID.map(b.sig_z); g["la6"],g["lo6"]=g.ID.map(b.lat),g.ID.map(b.lon); print("depth scale check, medians km: v4B",round(g.z4.median(),1),"v6.3",round(g.z6.median(),1),"| match table",round((L.v4b_zA-L.v4b_sf_bsl).median(),1),round((L.v63_z-L.v63_sf_bsl).median(),1))
lz=L[L.depth_ok&L[k].notna()].drop_duplicates(k); nz=N[N.depth_ok&N[k].notna()].drop_duplicates(k); g["zL"]=g.ID.map(pd.Series((lz.dep-lz.sf_bsl).values,lz[k].astype(int))); g["zN"]=g.ID.map(pd.Series(nz.dep.values,nz[k].astype(int)))
p=pd.read_parquet(O+"picks_blanco.parquet"); st=pd.read_csv("/wd1/mdenolle_data/picks_share/stations/stations_ver5_v6.csv"); st["station"]=st.station+"."+st.network; st=st.drop_duplicates("station").set_index("station")
w=p.pivot_table(index=["event_ID","station"],columns="phase",values="t").reset_index().merge(st[["lat","lon"]],left_on="station",right_index=True).merge(g[["ID","la6","lo6"]],left_on="event_ID",right_on="ID"); w["r"]=np.hypot((w.lat-w.la6)*111.2,(w.lon-w.lo6)*111.2*np.cos(np.radians(w.la6))); w["sp"]=w.S-w.P
q=w[w.sp.between(.05,20)].sort_values("r").drop_duplicates("event_ID").set_index("event_ID"); g["r"],g["sp"]=g.ID.map(q.r),g.ID.map(q.sp); g["blk"]=np.floor(g.lon/.25).astype(int); g["when"]=pd.to_datetime(g.time,utc=True)
def fit(X,y,l=1.):
    b=np.zeros(X.shape[1])
    for _ in range(60):
        m=1/(1+np.exp(-X@b)); s=np.linalg.solve((X*(m*(1-m))[:,None]).T@X+l*np.eye(len(b)),X.T@(y-m)-l*np.r_[0,b[1:]]); b+=s
        if abs(s).max()<1e-6: break
    return b
def design(q,mu,sd): X=(q[F].values.astype(float)-mu)/sd; n=X.shape[1]; return np.hstack([np.ones((len(X),1)),X]+[X[:,[i]]*X[:,[j]] for i in range(n) for j in range(i,n)])
both=g.zL.notna()&g.zN.notna(); agree=both&((g.zL>6)==(g.zN>6)); ok=g[F].notna().all(axis=1)&(g.r<RM); tr=g[agree&ok].copy(); y=(tr.zL>6).values; mu,sd=tr[F].mean().values,tr[F].std(ddof=0).values; X=design(tr,mu,sd); pr=np.zeros(len(tr))
for z in tr.blk.unique(): te=(tr.blk==z).values; pr[te]=1/(1+np.exp(-X[te]@fit(X[~te],y[~te].astype(float))))
tr["pr"],tr["y"]=pr,y; t0,t1=tr.when.min(),tr.when.max(); print("training",len(tr),"mantle",int(y.sum()),"from",t0,"to",t1)
def acc(q,lab):
    m,c=q.pr>HI,q.pr<1-HI; d=q.when.dt.floor("D").values; u=np.unique(d); ix=[np.flatnonzero(d==j) for j in u]; B=[]
    for _ in range(500):
        i=np.concatenate([ix[j] for j in rng.integers(0,len(u),len(u))]); s=q.iloc[i]; B.append((100*s.y[s.pr>HI].mean(),100*(~s.y[s.pr<1-HI]).mean()))
    B=np.nanpercentile(B,[2.5,97.5],axis=0).round(); print(f"{lab}: n={len(q)} called mantle {m.sum()} right {100*q.y[m].mean():.0f} % [{B[0,0]:.0f}, {B[1,0]:.0f}] | crust {c.sum()} right {100*(~q.y[c]).mean():.0f} % [{B[0,1]:.0f}, {B[1,1]:.0f}] | not called {100*(1-(m|c).mean()):.0f} % | mantle events found {100*q.y[m].sum()/max(q.y.sum(),1):.0f} % | base mantle {100*q.y.mean():.0f} %")
tr["y"]=tr.y.astype(bool); acc(tr,"held out, all")
for s,(x0,x1) in dict(east=(-15,180),depression=(180,195),west=(195,370)).items(): z=tr[tr.x.between(x0,x1)]; (acc(z,"held out, "+s) if len(z)>30 else print(s,len(z)))
def auc(x,y): r=pd.Series(np.asarray(x)).rank().values; a_=y.sum(); b_=len(y)-a_; return (r[y].sum()-a_*(a_+1)/2)/(a_*b_) if min(a_,b_)>9 else np.nan
def boot(q,col):
    u,kk=np.unique(q.when.dt.floor("D").values,return_inverse=True); ix=[np.flatnonzero(kk==j) for j in range(len(u))]; B=[]
    for _ in range(400): i=np.concatenate([ix[j] for j in rng.integers(0,len(u),len(u))]); B.append(auc(q[col].values[i],q.lab.values[i]))
    return "%.2f [%.2f, %.2f]"%(auc(q[col].values,q.lab.values),*np.nanpercentile(B,[2.5,97.5]))
tr["lab"]=tr.y; ag=g[agree].copy(); ag["lab"]=ag.zL>6; print("skill inside each stretch, label = both catalogs agree")
for s,(x0,x1) in dict(all=(-15,370),east=(0,180),west=(195,352.2)).items(): z=tr[tr.x.between(x0,x1)]; zz=ag[ag.x.between(x0,x1)]; print(f"  {s}: near station n={len(z)} mantle {z.lab.sum()}: rule {boot(z,'pr')} v6.3 depth {boot(z,'z6')} v4B depth {boot(z,'z4')} | any distance n={len(zz)}: v6.3 {boot(zz[zz.z6.notna()],'z6')} v4B {boot(zz,'z4')}")
for s,(x0,x1) in dict(all=(-15,370),east=(0,180),depression=(180,195),west=(195,352.2)).items():
    z=g[both&g.x.between(x0,x1)]; A,B=z.zL>6,z.zN>6; po=(A==B).mean(); pe=A.mean()*B.mean()+(1-A.mean())*(1-B.mean()); print(f"  Lange and Niksejel, {s}: n={len(z)} same side {100*po:.0f} % kappa {(po-pe)/(1-pe):.2f} rank {z.zL.corr(z.zN,method='spearman'):.2f} mantle {100*A.mean():.0f} and {100*B.mean():.0f} %")
EAST=g.x<180
B_=fit(X,y.astype(float)); g["pr"]=np.nan; g.loc[ok,"pr"]=1/(1+np.exp(-design(g[ok],mu,sd)@B_)); inw=g.when.between(t0,t1)
g["why"]=np.select([agree,both,ok&inw&EAST&((g.pr>HI)|(g.pr<1-HI)),ok&inw&EAST,ok&inw,ok,g.r.ge(RM)],["both catalogs agree","both catalogs disagree","rule","rule unsure","west of 180 km, rule has no skill","outside the trained months","no station within 15 km"],"no S minus P")
g["cls"]=np.where((g.why=="both catalogs agree"),np.where(g.zL>6,"mantle","crust"),np.where(g.why=="rule",np.where(g.pr>.5,"mantle","crust"),"unclassified")); print(g.why.value_counts().to_string()); print(pd.crosstab(g.why,g.cls))
one=g[(g.why=="rule")&(g.zL.notna()^g.zN.notna())]; zz=np.where(one.zL.notna(),one.zL,one.zN)>6; print("rule against the single published catalog:",len(one),"same side %.0f %%"%(100*(zz==(one.cls=="mantle")).mean()),{c:(int((one.cls==c).sum()),round(100*(zz==(c=="mantle"))[(one.cls==c).values].mean())) for c in ("crust","mantle")})
day=g.when.dt.floor("D"); R=[]
for s,(x0,x1) in {"Blanco Ridge and Gorda Depression, 0-180 km":(0,180),"Cascadia Depression, 180-195 km":(180,195),"western strands, 195-352 km":(195,352.2),"all":(-15,370)}.items():
    z=g[g.x.between(x0,x1,inclusive="left")]; c=z[z.cls!="unclassified"]; d=day[c.index].values; u=np.unique(d); ix=[np.flatnonzero(d==j) for j in u]; M=(c.cls=="mantle").values; B=[100*M[np.concatenate([ix[j] for j in rng.integers(0,len(u),len(u))])].mean() for _ in range(1000)] if len(u)>3 else [np.nan]; A=z[z.why=="both catalogs agree"]
    R.append(dict(part=s,events=len(z),crust=int((z.cls=="crust").sum()),mantle=int((z.cls=="mantle").sum()),unclassified=int((z.cls=="unclassified").sum()),mantle_share_of_classified=round(100*M.mean()),lo=round(np.nanpercentile(B,2.5)),hi=round(np.nanpercentile(B,97.5)),n_agree=len(A),mantle_share_agree=round(100*(A.cls=="mantle").mean()) if len(A) else np.nan,lange_mantle=round(100*(z.zL.dropna()>6).mean()),niksejel_mantle=round(100*(z.zN.dropna()>6).mean())))
R=pd.DataFrame(R); print(R.to_string(index=False)); R.to_csv(O+"class_shares.csv",index=False); g[["v4b_ID","ID","when","lat","lon","x","cls","why","pr","r","zL","zN","z4","z6","magnitude"]].to_parquet(O+"blanco_classes.parquet")
