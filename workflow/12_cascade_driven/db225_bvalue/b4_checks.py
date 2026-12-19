"""Checks: Hydrate Ridge cabled stations, Mendocino segment as redefined in D-B223, swarms against sequences, Blanco along strike."""
import sys; sys.path.insert(0,"/wd1/mdenolle_data/paper_plan/bvalue_1218/code"); from b1_segments import *
e,l=load(); f=lambda q,c="magnitude":(lambda d:"%.2f [%.2f, %.2f] n=%d"%(bval(d),*ci(bval,d,500),len(d)) if len(d)>=50 else f"too few ({len(d)})")(bpos(q[c].dropna().values.astype(float)))
hr=np.hypot((e.lat-44.57)*111.2,(e.lon+125.15)*79.2)<25; print("within 25 km of Hydrate Ridge",hr.sum(),e[hr].seg.value_counts().to_dict(),"years",e[hr].t.dt.year.value_counts().to_dict())
for s in ("SIF","IS","FA","JP"): q=e[e.seg==s]; print(s,"all",f(q),"| without Hydrate Ridge",f(q[~hr[q.index]]),"| ours, without",f(q[~hr[q.index]],"v61_M"))
print("Hydrate Ridge",f(e[hr]),"ours",f(e[hr],"v61_M"))
m=pd.read_csv("/wd1/mdenolle_data/paper_plan/plate_boundaries_v4B_1218/plate_boundaries_v4B_vertices.csv"); 
def dist(q,ids):
    b=np.full(len(q),1e9); x,y=q.lon.values*84.5,q.lat.values*111.2
    for i in ids:
        v=m[m.line_id==i]; p=np.c_[v.lon*84.5,v.lat*111.2]
        for a,c in zip(p[:-1],p[1:]): t=np.clip(((x-a[0])*(c[0]-a[0])+(y-a[1])*(c[1]-a[1]))/((c-a)@(c-a)),0,1); b=np.minimum(b,np.hypot(x-a[0]-t*(c[0]-a[0]),y-a[1]-t*(c[1]-a[1])))
    return b
q=e[e.seg=="MFZ"]; d=dist(q,["MFZ_1"]); print("MFZ all",f(q),"| within 15 km of the new line",f(q[d<=15]),"| ours",f(q[d<=15],"v61_M")); 
def loglik(d,b): B=b*np.log(10); return len(d)*np.log(B)-B*(d-.2).sum()
for c in ("magnitude","v61_M"):
    for lo in (2.0,2.5): a=e[(e.seg=="BL")&(e[c]>=lo-1e-9)]; b=e[(e.seg=="MFZ")&(e[c]>=lo-1e-9)]; print(c,"both above",lo,"Blanco",f(a,c),"Mendocino",f(b,c))
# Blanco along strike in four strands
b=e[e.seg=="BL"]; D=np.c_[[dist(b,[f"BL_{k}"]) for k in (1,2,3,4)]]; k=D.argmin(0)
for i,n in enumerate(["Gorda Depression strand (east)","Blanco Ridge strand","middle strand","western strand"]): w=b[(k==i)&(D.min(0)<15)]; print(n,f(w),"| ours",f(w,"v61_M"))
x=l.merge(e[["event_id","v61_M","t"]],left_on="ID",right_on="event_id").sort_values("t"); x=x[x.set=="L"]
for s in ("BL","AX","GR"):
    for t in ("swarm","mainshock-aftershock"): w=x[(x.seg==s)&(x.cluster_type==t)]; print(s,t,f(w,"M"),"| ours",f(w,"v61_M"))
