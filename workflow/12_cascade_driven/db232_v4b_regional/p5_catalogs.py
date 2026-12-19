"""Table S9: every relocated catalog with its velocity model, scored on the same pilot events (D-B231) against the same published epicentres. Epicentres only. Writes catalogs.csv."""
from p0 import *
E=pd.read_parquet(O+"events.parquet"); E=E[E.reg!="SH"]; E["id"]=E.v61_ID.map(lambda q: str(int(q)) if q==q else ""); RG=("BL","AX","NK","MG","GO")
L=[("NLL3D-i1","start"),("v5.1","v0.3.1"),("v6.1","v0.4.2")]; C={}
for v,m in L: d=pd.read_parquet(W+f"catalog_compare/{v}.parquet"); d["id"]=d.v4_id.astype(int).astype(str); C[v]=(m,int(d.located.sum()),d[d.located.astype(bool)].drop_duplicates("id").set_index("id"))
d=pd.read_parquet(W+"paper_plan/catalog_compare_1214/data/cache_v63.parquet"); d["id"]=d.ID.astype(int).astype(str); d=d[d.lat.notna()]; C["v6.3"]=("v0.5.2",len(d),d.drop_duplicates("id").set_index("id"))
pos={v:(E.id.map(q.lat),E.id.map(q.lon)) for v,(_,_,q) in C.items()}; ok=np.all([a.notna() for a,_ in pos.values()],axis=0); pos["v4B"]=(E.v_lat,E.v_lon); R=[]
for v,(la,lo) in pos.items():
    k=km(la,lo,E.rlat.values,E.rlon.values); R.append(dict(catalog=v,model=C[v][0] if v in C else "",events=C[v][1] if v in C else 171459,**{r:np.median(k[ok&(E.reg==r)]) for r in RG}))
R=pd.DataFrame(R); R.loc[len(R)]=dict(catalog="common events",model="",events=int(ok.sum()),**{r:int((ok&(E.reg==r)).sum()) for r in RG}); R.to_csv(D_:=PR+"catalogs.csv",index=False); print(R.round(2).to_string(index=False))
