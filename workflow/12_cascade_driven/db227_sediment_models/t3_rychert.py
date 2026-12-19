"""Independent score: teleseismic Ps-P delays of Rychert et al. (2018) only, against each model; whole set, shelf and slope, deep water."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, theilslopes
O="/wd1/mdenolle_data/paper_plan/sediment_models_1219/"; d=pd.read_csv("/wd1/mdenolle_data/paper_plan/station_corrections_1218/corrections_table.csv",index_col=0).join(pd.read_csv(O+"model_columns.csv",index_col=0))
d=d[d.obs&d.lit_rychert_dT_s.notna()].copy(); d["dep"]=-d.elev_km; d["site"]=[k[:-4]+".7D" if k.endswith(".7D") else k for k in d.index]
num=[c for c in d.columns if pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c])]; g=d.groupby("site")[num].mean(); rng=np.random.default_rng(11); mad=lambda v:1.4826*np.median(abs(v-np.median(v)))
print("stations",len(d),"sites",len(g)); R=[]
for v in [c.split("|")[0] for c in g.columns if c.endswith("|SP5")]+["GlobSed"]:
    for k,m in (("all",g.dep>0),("water < 2 km",g.dep<2),("water >= 2 km",g.dep>=2)):
        q=g[m]; a=q.lit_rychert_dT_s.values; t=(q.globsed_m/1000 if v=="GlobSed" else q[f"{v}|SP5"]).values; ok=np.isfinite(a)&np.isfinite(t); a,t=a[ok],t[ok]; n=len(a)
        b=np.array([(spearmanr(a[i],t[i])[0],mad(a[i]-t[i])) for i in (rng.integers(0,n,n) for _ in range(2000))]); s=theilslopes(a,t); R.append(dict(model=v,set=k,n=n,rho=spearmanr(a,t)[0],lo=np.nanpercentile(b[:,0],2.5),hi=np.nanpercentile(b[:,0],97.5),slope=s[0],sl_lo=s[2],sl_hi=s[3],mad_data=mad(a),mad_after=mad(a-t)))
R=pd.DataFrame(R); R.to_csv(O+"scores_rychert.csv",index=False); g.to_csv(O+"sites_rychert.csv"); print(R.round(2).to_string(index=False))
