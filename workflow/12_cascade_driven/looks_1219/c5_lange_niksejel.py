"""Where and how Lange 2026 and Niksejel & Zhang 2026 disagree on crust or mantle, for the same Blanco earthquakes. No new location. Writes lange_niksejel.parquet (private) and lange_niksejel_table.csv."""
import numpy as np, pandas as pd
O="/wd1/mdenolle_data/paper_plan/moho_class_1219/"; D="/wd1/mdenolle_data/paper_plan/catalog_compare_1214/data/B/"; k="v63_ID"; rng=np.random.default_rng(5)
L=pd.read_parquet(D+"match_lange.parquet"); N=pd.read_parquet(D+"match_niksejel.parquet"); print("columns",list(L.columns)); print("n columns",[c for c in N.columns if c not in L.columns])
L=L[L[k].notna()&L.depth_ok].drop_duplicates(k); N=N[N[k].notna()&N.depth_ok].drop_duplicates(k)
m=L.merge(N[[k,"lat","lon","dep","t","mag"]].rename(columns=dict(lat="nlat",lon="nlon",dep="zN",t="tN",mag="mN")),on=k); m=m[m.sf_bsl>1.6].copy(); m["zL"]=m.dep-m.sf_bsl; m["zLsf"]=m.dep; m["zNsl"]=m.zN-m.sf_bsl
P=[np.array([-126.60,43.00]),np.array([-130.45,44.52])]; c=np.cos(np.radians(43.8)); u=np.array([(P[1]-P[0])[0]*c,(P[1]-P[0])[1]]); u=u/np.hypot(*u); m["x"]=((m.lon-P[0][0])*c*u[0]+(m.lat-P[0][1])*u[1])*111.2; m["dh"]=np.hypot((m.nlat-m.lat)*111.2,(m.nlon-m.lon)*111.2*c)
m["L_m"],m["N_m"]=m.zL>6,m.zN>6; m["cls"]=np.select([m.L_m&m.N_m,~m.L_m&~m.N_m,m.L_m&~m.N_m],["mantle in both","crust in both","mantle Lange only"],"mantle Niksejel only"); m.to_parquet(O+"lange_niksejel.parquet")
def row(lab,q):
    if len(q)<40: return None
    b=q.x.floordiv(10).values; ub=np.unique(b); ix={j:np.flatnonzero(b==j) for j in ub}; s=(q.L_m==q.N_m).values; B=[]
    for _ in range(400): i=np.concatenate([ix[j] for j in rng.choice(ub,len(ub))]); B.append(100*s[i].mean())
    return dict(group=lab,n=len(q),same_side=round(100*s.mean()),lo=round(np.percentile(B,2.5)),hi=round(np.percentile(B,97.5)),lange_mantle=round(100*q.L_m.mean()),niksejel_mantle=round(100*q.N_m.mean()),niks_only=round(100*(q.cls=="mantle Niksejel only").mean()),lange_only=round(100*(q.cls=="mantle Lange only").mean()),median_diff_km=round(float(np.median(q.zN-q.zL)),1),rank=round(q.zL.corr(q.zN,method="spearman"),2),epic_km=round(float(q.dh.median()),1))
R=[row("all",m)]+[row(f"seafloor station {a}-{b} km",m[m.d_obs.between(a,b,inclusive="left")]) for a,b in ((0,7.5),(7.5,15),(15,30),(30,60),(60,400))]
R+=[row(f"along strike {a}-{b} km",m[m.x.between(a,b,inclusive="left")]) for a,b in ((-30,50),(50,100),(100,150),(150,200),(200,250),(250,300),(300,400))]
R+=[row(f"Lange depth {a} to {b} km below seafloor",m[m.zL.between(a,b,inclusive="left")]) for a,b in ((-5,0),(0,2),(2,4),(4,6),(6,8),(8,10),(10,40))]
R+=[row(f"Niksejel depth {a} to {b} km below seafloor",m[m.zN.between(a,b,inclusive="left")]) for a,b in ((-5,0),(0,2),(2,4),(4,6),(6,8),(8,10),(10,40))]
R+=[row(f"M {a}-{b}",m[m.mag.between(a,b,inclusive="left")]) for a,b in ((-1,1.5),(1.5,2.5),(2.5,3.5),(3.5,7))]
R+=[row(str(y),m[pd.to_datetime(m.t).dt.year==y]) for y in (2012,2013)]
T=pd.DataFrame([r for r in R if r]); T.to_csv(O+"lange_niksejel_table.csv",index=False); print(T.to_string(index=False)); print(m.cls.value_counts(normalize=True).round(3).to_dict())
for nm in ("zL","zLsf","zN","zNsl"): print(nm,"percentiles 5 25 50 75 95:",np.percentile(m[nm],[5,25,50,75,95]).round(1),"above seafloor %",round(100*(m[nm]<0).mean(),1))
dz=m.zN-m.zL; print("diff Niksejel-Lange pct 5 25 50 75 95",np.percentile(dz,[5,25,50,75,95]).round(1),"| within 2 km",round(100*(dz.abs()<2).mean()),"% | shift by datum (seafloor depth median)",round(m.sf_bsl.median(),2))
