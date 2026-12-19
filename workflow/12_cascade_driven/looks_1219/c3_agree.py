"""Do the published catalogs agree with each other on crust or mantle (Moho 6 km below the seafloor), for the same earthquakes?"""
import numpy as np, pandas as pd
D="/wd1/mdenolle_data/paper_plan/catalog_compare_1214/data/B/"; g=lambda r: pd.read_parquet(D+f"match_{r}.parquet")
def bsf(d,r): return d.dep-d.sf_bsl if r=="bsl" else d.dep
for a,ra,b,rb in (("lange","bsl","niksejel","bsf"),("lange","bsf","niksejel","bsf"),("lange","bsl","niksejel","bsl"),("lange","bsl","ren","bsf"),("lange","bsf","ren","bsf"),("niksejel","bsf","ren","bsf"),("gong","bsl","morton","bsl"),("hutchinson","bsl","niksejel","bsf")):
    x,y=g(a),g(b); x["zx"],y["zy"]=bsf(x,ra),bsf(y,rb); k="v63_ID"; m=x[x[k].notna()&x.depth_ok][[k,"zx","d_obs","sf_bsl"]].drop_duplicates(k).merge(y[y[k].notna()&(y.depth_ok|(b=="ren"))][[k,"zy"]].drop_duplicates(k),on=k); m=m[m.sf_bsl>1.6]
    for lab,q in (("all",m),("OBS <15 km",m[m.d_obs<15])):
        if len(q)<15: continue
        A,B=q.zx>6,q.zy>6; po=(A==B).mean(); pe=A.mean()*B.mean()+(1-A.mean())*(1-B.mean()); far=((q.zx-6).abs()>2)&((q.zy-6).abs()>2)
        print(f"{a}({ra}) vs {b}({rb}) {lab:11s} n={len(q):5d} mantle {100*A.mean():3.0f}% vs {100*B.mean():3.0f}% same side {100*po:3.0f}% kappa {(po-pe)/(1-pe) if pe<1 else np.nan:.2f} rank corr {q.zx.corr(q.zy,method='spearman'):.2f} median diff {np.median(q.zy-q.zx):+.1f} km; both >2 km from Moho n={far.sum()} same side {100*(A==B)[far].mean() if far.sum() else np.nan:3.0f}%")
