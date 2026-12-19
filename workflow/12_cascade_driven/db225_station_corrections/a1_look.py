import numpy as np, pandas as pd; from scipy.stats import spearmanr, theilslopes
d=pd.read_csv("/wd1/mdenolle_data/paper_plan/station_corrections_1218/corrections_table.csv",index_col=0); pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
d=d[(d.nP>=20)&(d.nS>=20)]; d["SP"]=d.S-d.P
print("n",len(d)); print(d.groupby("obs")[["P","S","SP","elev_km"]].describe().T.to_string())
for o in (True,False):
    q=d[d.obs==o]
    for x,y in (("P","own_P"),("S","own_S"),("P","v63_P"),("S","v63_S"),("S","near_S"),("SP","near_S"),("S","globsed_m"),("P","globsed_m"),("SP","globsed_m"),("S","psp_tS_s"),("SP","psp_tS_s"),("S","lit_rychert_tS_s"),("SP","lit_rychert_tS_s"),("P","elev_km"),("S","elev_km"),("SP","elev_km")):
        r=q[[x,y]].dropna()
        if len(r)>8: s=theilslopes(r[x],r[y]); print("OBS " if o else "land",f"{x:3s} vs {y:18s} n={len(r):3d} rho={spearmanr(r[x],r[y])[0]:+.2f} slope={s[0]:+.4f} [{s[2]:+.4f},{s[3]:+.4f}] intercept {s[1]:+.2f}")
q=d[d.obs].copy(); q["set"]=np.where(q.lon>-125.4,"shelf/slope","deep"); q["w"]=pd.cut(-q.elev_km,[0,.2,.5,1,2,2.5,3,5]); print(q.groupby("w",observed=True)[["P","S","SP","globsed_m","lat"]].agg(["median","size"]).to_string())
print(q.sort_values("SP")[["P","S","SP","lat","lon","elev_km","globsed_m","nS"]].iloc[np.r_[0:8,-25:0]].to_string())
q=d[~d.obs]; print(q.sort_values("SP")[["P","S","SP","lat","lon","elev_km","nS"]].iloc[np.r_[0:15,-30:0]].to_string())
