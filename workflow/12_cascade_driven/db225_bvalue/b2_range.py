"""b-positive in a common magnitude range, swarms against sequences, magnitude scale slopes."""
import sys; sys.path.insert(0,"/wd1/mdenolle_data/paper_plan/bvalue_1218/code"); from b1_segments import *
e,l=load(); print("span",e.t.min(),e.t.max(),"events",len(e)); print(l.ID.head(2).tolist(),e.event_id.head(2).tolist()); print(l.groupby(["seg","set"]).size().unstack().fillna(0).astype(int).to_string())
def bp(m,lo=None):
    m=m[np.isfinite(m)]; m=m[m>=lo-1e-9] if lo is not None else m; d=bpos(m); return (np.nan,np.nan,np.nan,len(d)) if len(d)<50 else (bval(d),*ci(bval,d,500),len(d))
NM={"GR":"Gorda Ridge","BL":"Blanco","JR":"Juan de Fuca Ridge","AX":"Axial","EXR":"Explorer Ridge","SOV":"Sovanco","EXP":"Explorer plate","GP":"Gorda plate","JP":"Juan de Fuca plate","MFZ":"Mendocino","MTJ":"triple junction","GS":"Gorda slab","SIF":"slab interface/forearc","IS":"IS","FA":"FA"}
rows=[]
for s,q in e.groupby("seg"):
    r=dict(seg=s)
    for c,nm,los in (("magnitude","cat",(None,1.5,2.5)),("v61_M","ours",(None,1.5,2.0))):
        for lo in los: b=bp(q[c].values.astype(float),lo); r[f"{nm}>{lo}"]="%.2f [%.2f,%.2f] %d"%b if np.isfinite(b[0]) else "-"
    rows.append(r)
pd.set_option("display.width",300); print(pd.DataFrame(rows).to_string())
x=l.merge(e[["event_id","v61_M","t"]],left_on="ID",right_on="event_id",how="inner") if set(l.ID.head(50))&set(e.event_id) else None
print("label merge",None if x is None else len(x),l.label.value_counts().to_dict(),l.cluster_type.value_counts().to_dict())
if x is not None:
    x=x.sort_values("t")
    for s,q in x.groupby("seg"): print(s,{k:"%.2f [%.2f,%.2f] %d"%bp(v.M.values.astype(float)) for k,v in q.groupby("label")})
import glob; m=pd.read_csv(B+"minimal/mag_check_v4BM/mag_vs_ref_by_segment.csv"); print(m.head(40).to_string())
