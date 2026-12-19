"""One check of the takeoff angles: first arrival by direct minimisation of travel time (Fermat), no ray formula."""
import numpy as np; from scipy.optimize import minimize
src=open("/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/fm/code/f7_score.py").read(); exec(src[:src.index("S,D,L=")])
def fermat(mod,zs,x):
    z=[a for a,_ in mod]+[1e3]; v=[b for _,b in mod]; s=np.searchsorted(z,zs,side="right")-1; best=None
    def run(th,vv,vk):   # th, vv: layers crossed in order from the source; vk: speed along the refractor or None
        th,vv=np.array(th),np.array(vv)
        def T(h): r=x-h.sum(); return np.sum(np.hypot(th,h)/vv)+(abs(r)/vk if vk else 1e3*abs(r))
        h0=np.full(len(th),min(x/len(th),5.)) if vk else np.full(len(th),x/len(th))
        if vk: o=minimize(T,h0,method="SLSQP",bounds=[(0,x)]*len(th),constraints=dict(type="ineq",fun=lambda h:x-h.sum()),options=dict(maxiter=500,ftol=1e-10))
        else: o=minimize(lambda h:np.sum(np.hypot(th,h)/vv),h0,method="SLSQP",bounds=[(0,x)]*len(th),constraints=dict(type="eq",fun=lambda h:x-h.sum()),options=dict(maxiter=500,ftol=1e-10))
        return o.fun,np.degrees(np.arctan2(o.x[0],th[0]))
    up=[(zs-z[s],v[s])]+[(z[j+1]-z[j],v[j]) for j in range(s-1,-1,-1)]; t,a=run([q[0] for q in up],[q[1] for q in up],None); best=(t,180-a)
    for k in range(s+1,len(v)):
        dn=[(z[s+1]-zs,v[s])]+[(z[j+1]-z[j],v[j]) for j in range(s+1,k)]; u=[(z[j+1]-z[j],v[j]) for j in range(k)]; t,a=run([q[0] for q in dn+u],[q[1] for q in dn+u],v[k])
        if t<best[0]: best=(t,a)
    return best[1]
worst=0
for m in MOD:
    for zs in (8,12,17):
        xs=[25,60,75,120,160]; a=takeoff(MOD[m],zs,np.array(xs,float)); b=[fermat(MOD[m],zs,float(x)) for x in xs]; worst=max(worst,np.abs(a-b).max()); print(m[:14],zs,np.round(a),np.round(b))
print("largest difference, degrees:",round(worst,1))
