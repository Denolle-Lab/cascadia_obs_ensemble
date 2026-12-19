"""Numbers quoted on the page: share held by magnitude, events with no partner in any list."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,"/wd1/mdenolle_data/paper_plan/nootka_1219/code"); import n1_match as n
K=n.load(); A=pd.read_parquet(n.B+"nootka_matches.parquet"); b=n.BOX; inb=lambda d,x="lon",y="lat": d[x].between(b[0],b[1])&d[y].between(b[2],b[3]); H=K["SeaJade II 2014"]; H=H[inb(H)]; key=lambda d:set(zip(d.tb.round(3),d.lab.round(5)))
print("2014 array in the box",len(H),"with magnitude",H.mag.notna().sum())
for k in ("this catalog","NonLinLoc","Merrill 2022","Littel 2023"):
    q=key(A[(A.a==k)&(A.b=="SeaJade II 2014")]); f=np.array([x in q for x in zip(H.t.round(3),H.lat.round(5))]); print(k,"all",f.sum(),round(100*f.mean(),1),{f"{u}-{v}":(int(f[m].sum()),int(m.sum()),round(100*f[m].mean())) for u,v in ((-9,2),(2,2.5),(2.5,3),(3,3.5),(3.5,9)) for m in [H.mag.between(u,v,inclusive="left").values]})
v=K["this catalog"]; v=v[inb(v)]; q=A[(A.a=="this catalog")]; have=set(zip(q.ta.round(3),q.la.round(5))); f=np.array([x in have for x in zip(v.t.round(3),v.lat.round(5))]); y=pd.to_datetime(v.t,unit="s").dt.year.values
print("ours in the box",len(v),"in at least one list",f.sum(),round(100*f.mean(),1),"| in 2014",int((y==2014).sum()),round(100*f[y==2014].mean(),1)); lit=key(A[(A.a=="Littel 2023")&(A.b=="SeaJade II 2014")])|key(A[(A.a=="Merrill 2022")&(A.b=="SeaJade II 2014")])|key(A[(A.a=="this catalog")&(A.b=="SeaJade II 2014")]); print("array events in none of the three:",len(H)-sum(x in lit for x in zip(H.t.round(3),H.lat.round(5))))
