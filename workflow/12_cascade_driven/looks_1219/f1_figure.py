"""Check figure: shots against the velocity models (a, b); crust or mantle at Blanco (c, d)."""
import sys, io, contextlib, numpy as np, pandas as pd
sys.argv=sys.argv[:1]; sys.path[:0]=["/home/mdenolle/wt_v4b_ds/workflow/12_cascade_driven","/home/mdenolle/wt_v4b_ds/workflow/11_paper_plan"]
import db223_paper_figs as F; from db223_paper_figs import plt, G, FS, BOX, BLUE, VERM, GREEN, degfmt, Line2D
O="/wd1/mdenolle_data/paper_plan/moho_class_1219/"
with contextlib.redirect_stdout(io.StringIO()) as buf: exec(open(O+"code/c4_picks.py").read())
fig,A=plt.subplots(2,2,figsize=(25,20),gridspec_kw=dict(hspace=.28,wspace=.62))
d=pd.read_parquet(O+"shots/residuals.parquet"); d["e"]=d.r-d.groupby(["model","event_ID"]).r.transform("median"); sg=pd.read_csv("/wd1/mdenolle_data/paper_plan/airgun_1218/airgun_flags_v4B.csv"); sg=sg[sg.shot=="airgun shot"]
s1=st.loc[d.station.unique()]; ax=A[0,0]; bb=(-126.0,-121.9,43.1,45.6); G.pale(ax,bb,1); sea=s1.seafloor.astype(str)=="True"
ax.scatter(sg.ship_lon,sg.ship_lat,s=30,c=VERM,lw=0,zorder=5); ax.scatter(s1.lon[~sea],s1.lat[~sea],marker="^",s=260,fc="w",ec="k",lw=2,zorder=6); ax.scatter(s1.lon[sea],s1.lat[sea],s=260,c=BLUE,ec="k",lw=2,zorder=6)
for a in s1.index[sea]: ax.text(s1.lon[a]-.06,s1.lat[a]+.07,a[:4],fontsize=FS,ha="right",weight="bold",bbox=BOX,zorder=7)
degfmt(ax); ax.set_xticks([-125,-124,-123,-122]); ax.set_title("a  Airgun shots and stations"); ax.legend(handles=[Line2D([],[],marker="o",lw=0,ms=9,color=VERM,label="shot, July 2012"),Line2D([],[],marker="o",lw=0,ms=15,mfc=BLUE,mec="k",label="seafloor station"),Line2D([],[],marker="^",lw=0,ms=15,mfc="w",mec="k",label="land station")],loc="lower left",framealpha=.95)
ax=A[0,1]; g=d[d.e.abs()<3].groupby(["station","model"]).agg(e=("e","median"),n=("e","size"),dist=("dist","median")).reset_index(); g=g[g.n>=5]
o=[a for a in g[g.model=="v0.5.2"].sort_values("e").station]; o=sorted(o,key=lambda a:(a in list(s1.index[sea]),g[(g.station==a)&(g.model=="v0.5.2")].e.iloc[0]))
for m,c,k,y0 in (("v0.5.2",VERM,"s",-.15),("v0.5.3-B",GREEN,"o",.15)): q=g[g.model==m].set_index("station").loc[o]; ax.scatter(q.e,np.arange(len(o))+y0,s=260,marker=k,c=c,ec="k",zorder=4,label={"v0.5.2":"v0.5.2, no shelf sediment","v0.5.3-B":"v0.5.3, with sediment"}[m])
n_=g[g.model=="v0.5.2"].set_index("station").n; ax.set_yticks(range(len(o))); ax.set_yticklabels([f"{a.split('.')[0]} ({n_[a]})" for a in o]); ax.axvline(0,color=".4",lw=2); ax.grid(axis="x",color=".92"); ax.set_xlabel("arrival later than the model (s)"); ax.set_title("b  Shot arrivals against two models"); ax.legend(loc="center right",fontsize=FS-1)
s=L[(L.r<15)&L.sp.notna()&L.z6.notna()&L.z4.notna()&L.zL.notna()&L.zN.notna()]; ax=A[1,0]; bn=np.arange(-2,20.1,.75); same=(s.zL>6)==(s.zN>6); t=s[same]; y=(t.zL>6).values
ax.hist(t.z6[~y],bn,density=True,color=BLUE,alpha=.6,label=f"crust in both catalogs ({(~y).sum()})"); ax.hist(t.z6[y],bn,density=True,color=VERM,alpha=.6,label=f"mantle in both ({y.sum()})"); ax.axvline(6,color="k",lw=2.5,ls="--"); ax.text(6.4,.3,"Moho",fontsize=FS); ax.set_ylim(0,.56); ax.set_xlabel("our depth below the seafloor (km), v6.3"); ax.set_ylabel("share of events per km"); ax.set_title("c  Blanco, seafloor station within 15 km"); ax.legend(loc="upper right",fontsize=FS-2); ax.set_xlim(-2,20)
print("both labels, <15 km: n",len(s),"same side",round(100*same.mean())); 
for lab,q,yy in (("labels agree",t,y),("Lange only",L[(L.r<15)&L.sp.notna()&L.z6.notna()&L.z4.notna()&L.zL.notna()],None)):
    yy=(q.zL>6).values if yy is None else yy; X=design(q,["z6","z4","sp","r","v63_sig_z"]); p_=np.zeros(len(q))
    for b in q.blk.unique(): te=(q.blk==b).values; p_[te]=1/(1+np.exp(-X[te]@fit(X[~te],yy[~te].astype(float))))
    for hi in (.5,.8): m,c=p_>hi,p_<1-hi; print(f"{lab}: n={len(q)} cut {hi}: called mantle {m.sum()} right {100*yy[m].mean():.0f}% | called crust {c.sum()} right {100*(~yy[c]).mean():.0f}% | not called {100*(1-(m|c).mean()):.0f}% | mantle events found {100*yy[m].sum()/yy.sum():.0f}% | base mantle {100*yy.mean():.0f}%")
ax=A[1,1]; k=pd.read_csv(O+"skill.csv"); R=[("lange","bsl","Blanco","OBS <15 km","Blanco, near station\n(Lange)"),("niksejel","bsf","Blanco","OBS <15 km","Blanco, near station\n(Niksejel)"),("lange","bsl","Blanco","all","Blanco, all (Lange)"),("morton","bsl","Mendocino","all","Mendocino (Morton)"),("morton","bsl","Gorda","all","Gorda plate (Morton)"),("gong","bsl","Gorda","all","Gorda plate (Gong)"),("hutchinson","bsl","Explorer","all","Explorer, Nootka\n(Hutchinson)")]
for i,(a,b,c,e,t_) in enumerate(R):
    for nm,col,mk,dy in (("v4B",BLUE,"s",-.13),("v6.3",GREEN,"o",.13)):
        q=k[(k["ref"]==a)&(k.datum==b)&(k.region==c)&(k.subset==e)&(k.ours==nm)&(k.zone!="all")].iloc[0]; ax.errorbar(q.AUC,i+dy,xerr=[[q.AUC-q.lo],[q.hi-q.AUC]],fmt=mk,ms=15,lw=4,color=col,label={"v4B":"catalog of the paper","v6.3":"NonLinLoc v6.3"}[nm] if i==0 else None)
ax.set_yticks(range(len(R))); ax.set_yticklabels([r[4] for r in R]); ax.set_ylim(len(R)+.75,-.6); ax.axvline(.5,color=".4",lw=2,ls="--"); ax.set_xlim(.2,1); ax.grid(axis="x",color=".92"); ax.set_xlabel("skill: 0.5 = none, 1 = perfect (95 %)"); ax.set_title("d  Crust or mantle: where it works"); ax.legend(loc="lower right",fontsize=FS-1)
fig.savefig(O+"figs/check_shots_and_moho.png",dpi=90,bbox_inches="tight")
