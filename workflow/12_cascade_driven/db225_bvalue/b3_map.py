"""b-positive map (RULES_B.md): nearest 300 earthquakes within 40 km, 0.2 degree nodes; both magnitudes. Mc by 0.5 degree cell and year."""
import sys; sys.path.insert(0,"/wd1/mdenolle_data/paper_plan/bvalue_1218/code"); from b1_segments import *; from scipy.spatial import cKDTree
e,_=load(); X=lambda la,lo:np.c_[np.radians(la)*6371,np.radians(lo)*6371*np.cos(np.radians(45))]
T=cKDTree(X(e.lat.values,e.lon.values)); la,lo=np.meshgrid(np.arange(39.8,50.3,.2),np.arange(-131.4,-121.3,.2*1.4),indexing="ij"); G=np.c_[la.ravel(),lo.ravel()]; rows=[]; tt=e.t.values.astype("datetime64[ns]").astype("int64"); M={"cat":e.magnitude.values.astype(float),"ours":e.v61_M.values.astype(float)}
for (a,o),x in zip(G,X(G[:,0],G[:,1])):
    r=dict(lat=a,lon=o)
    for k,m in M.items():
        d,i=T.query(x,k=1500,distance_upper_bound=40); i=i[np.isfinite(d)]; i=i[np.isfinite(m[i])][:300]
        if len(i)<200: continue
        i=i[np.argsort(tt[i])]; q=bpos(m[i]); b=bval(q); 
        if not np.isfinite(b): continue
        c=ci(bval,q,300); r.update({k+"_b":b,k+"_lo":c[0],k+"_hi":c[1],k+"_n":len(q),k+"_Mc":mc(m[i]),k+"_rad":float(np.sort(d[np.isfinite(d)])[min(299,np.isfinite(d).sum()-1)])})
    if len(r)>2: rows.append(r)
g=pd.DataFrame(rows); g.to_csv(O+"b_map.csv",index=False); ok=g[(g.cat_hi-g.cat_lo<.5)&(g.ours_hi-g.ours_lo<.5)]; print("nodes",len(g),"both narrow",len(ok),"cat narrow",(g.cat_hi-g.cat_lo<.5).sum(),"spearman between scales",ok[["cat_b","ours_b"]].corr("spearman").iloc[0,1].round(2)); print(g[["cat_b","ours_b","cat_rad"]].describe().round(2).to_string())
e["yr"]=e.t.dt.year; e["cy"]=np.floor(e.lat/.5)*.5; e["cx"]=np.floor(e.lon/.7)*.7; R_=[]
for (y,a,o),q in e.groupby(["yr","cy","cx"]):
    if len(q)>=50: R_.append(dict(year=y,lat=a,lon=o,n=len(q),Mc=mc(q.magnitude.values.astype(float)),Mc_ours=mc(q.v61_M.values.astype(float))))
R_=pd.DataFrame(R_); R_.to_csv(O+"mc_map_by_year.csv",index=False); print(R_.groupby("year").agg(cells=("n","size"),Mc=("Mc","median")).T.to_string()); print(e.groupby("yr").size().to_dict())
