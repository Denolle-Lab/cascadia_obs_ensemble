"""S-P corrections and measured Ps-P delays at OBS against each velocity-model version."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, theilslopes
O="/wd1/mdenolle_data/paper_plan/sediment_models_1219/"; d=pd.read_csv("/wd1/mdenolle_data/paper_plan/station_corrections_1218/corrections_table.csv",index_col=0); m=pd.read_csv(O+"model_columns.csv",index_col=0)
d=d.join(m); d=d[d.obs].copy(); d["C"]=(d.S-d.P).where((d.nP>=50)&(d.nS>=50)); d["site"]=[k[:-4]+".7D" if k.endswith(".7D") and k[-4].isalpha() and k[-5].isdigit() else k for k in d.index]
V=[c.split("|")[0] for c in m.columns if c.endswith("|SP5")]
L="/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/P/sediment_delays.csv"; s=pd.read_csv(L); s.index=s.station+"."+s.network
d["ryc"]=s.lit_rychert_dT_s.reindex(d.index); d["zhu"]=s.lit_zhu_dT_s.reindex(d.index); d["psp"]=d.ryc.fillna(d.zhu)
print(d.groupby(["cls","setting"],dropna=False).size()); print("with C",d.C.notna().sum(),"ryc",d.ryc.notna().sum(),"zhu",d.zhu.notna().sum())
num=[c for c in d.columns if pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c])]
g=d[d.C.notna()].groupby("site")[num].mean(); g["setting"]=d.groupby("site").setting.first(); g["cls"]=d.groupby("site").cls.first(); g["plate"]=d.groupby("site").plate.first(); g.to_csv(O+"sites.csv")
h=d[d.psp.notna()].groupby("site")[num].mean(); print("sites with C",len(g),"with measured Ps-P",len(h))
rng=np.random.default_rng(19)
def score(a,t,nb=2000):
    ok=np.isfinite(a)&np.isfinite(t); a,t=a[ok],t[ok]; n=len(a)
    if n<12 or np.std(t)==0: return None
    mad=lambda v: 1.4826*np.median(abs(v-np.median(v))); B=[]
    for _ in range(nb):
        k=rng.integers(0,n,n); B.append((spearmanr(a[k],t[k])[0],mad(a[k]-t[k])-mad(a[k])))
    B=np.array(B); sl=theilslopes(a,t); q=np.nanpercentile(B,[2.5,97.5],axis=0)
    return dict(n=n,rho=spearmanr(a,t)[0],rho_lo=q[0,0],rho_hi=q[1,0],slope=sl[0],sl_lo=sl[2],sl_hi=sl[3],mad_data=mad(a),mad_after=mad(a-t),d_lo=q[0,1],d_hi=q[1,1])
R=[]
G={"all":np.ones(len(g),bool)}; G.update({k:(g.setting==k).values for k in g.setting.dropna().unique()}); G.update({"cls "+k:(g.cls==k).values for k in g.cls.dropna().unique()})
for w,x,y in (("C",g,"C"),("PsP",h,"psp")):
    for v in V:
        for z in (2,5):
            for k,mk in (G.items() if w=="C" else {"all":np.ones(len(h),bool)}.items()):
                r=score(x[y].values[mk],x[f"{v}|SP{z}"].values[mk])
                if r: R.append(dict(data=w,model=v,depth_km=z,group=k,**r))
for c in ("globsed_m",):
    for k,mk in G.items():
        r=score(g.C.values[mk],g[c].values[mk]/1000)
        if r: R.append(dict(data="C",model="GlobSed km",depth_km=0,group=k,**r))
    r=score(h.psp.values,h[c].values/1000); R.append(dict(data="PsP",model="GlobSed km",depth_km=0,group="all",**r))
R=pd.DataFrame(R); R.to_csv(O+"scores_models.csv",index=False); pd.set_option("display.width",230); pd.set_option("display.max_rows",400)
print(R[(R.depth_km!=2)].round(2).to_string(index=False))
