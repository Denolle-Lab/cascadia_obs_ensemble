import numpy as np, pandas as pd
B="/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/"; O="/wd1/mdenolle_data/paper_plan/bvalue_1218/"; LE=np.log10(np.e); rng=np.random.default_rng(1218)
def load():
    e=pd.read_parquet(B+"ingest/v4B_events.parquet",columns=["event_id","time","lat","lon","spatial_sigma_km","magnitude","v61_M","seg","is_earthquake_v4b","n_P","n_S"]); e=e[e.is_earthquake_v4b.astype(bool)]; a=pd.read_csv("/wd1/mdenolle_data/paper_plan/airgun_1218/airgun_flags_v4B.csv").event_id; e=e[~e.event_id.isin(a)].copy(); e["t"]=pd.to_datetime(e.time,utc=True,format="ISO8601"); l=pd.read_parquet(B+"minimal/FINAL_DB223/v4B_v4BM/events_labels.parquet"); return e.sort_values("t").reset_index(drop=True),l
def mc(m,corr=.2,n=50):
    m=m[np.isfinite(m)]; 
    if len(m)<n: return np.nan
    k=np.floor(m*10+1e-6).astype(int); k0=k.min(); return (np.bincount(k-k0).argmax()+k0)/10+.05+corr
def aki(m,c): m=m[m>=c-1e-9]; return (LE/(m.mean()-c),len(m)) if len(m)>=50 else (np.nan,len(m))
def bpos(m,dm=.2): d=np.diff(m); d=d[d>=dm-1e-9]; return d
def bval(d,dm=.2): return LE/(d.mean()-dm) if len(d)>=50 else np.nan
def ci(f,x,n=1000): 
    b=np.array([f(x[rng.integers(0,len(x),len(x))]) for _ in range(n)]); return np.nanpercentile(b,[2.5,97.5])
if __name__=="__main__":
    e,l=load(); print(l.columns.tolist()); rows=[]
    # segments corrected by D-B223 (events moved from Mendocino to the Gorda Ridge)
    mv=pd.read_csv(B+"minimal/FINAL_DB223/moved_events.csv"); print(mv.head(3).to_string()); 
    for s,q in e.groupby("seg"):
        r=dict(seg=s,n=len(q))
        for c,nm in (("magnitude","cat"),("v61_M","ours")):
            m=q[c].dropna().values.astype(float); d=bpos(m); r[f"{nm}_n"]=len(m); r[f"{nm}_npos"]=len(d)
            if len(d)>=50: r[f"{nm}_bpos"]=bval(d); r[f"{nm}_lo"],r[f"{nm}_hi"]=ci(bval,d)
            c_=mc(m); r[f"{nm}_Mc"]=c_
            if np.isfinite(c_):
                r[f"{nm}_aki"],r[f"{nm}_nMc"]=aki(m,c_)
                if np.isfinite(r[f"{nm}_aki"]): r[f"{nm}_alo"],r[f"{nm}_ahi"]=ci(lambda x:aki(x,mc(x))[0],m,300)
        rows.append(r)
    o=pd.DataFrame(rows); o.to_csv(O+"b_by_segment.csv",index=False); pd.set_option("display.width",260); pd.set_option("display.max_columns",60); print(o.round(2).to_string())
