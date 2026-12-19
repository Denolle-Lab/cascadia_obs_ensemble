"""Figure S16 (maps: v4B, relocated, anchor catalog) and Figure S17 (distances before and after). Epicentres only."""
import sys, os
sys.path.insert(0,"/home/mdenolle/wt_v4b_ds/workflow/12_cascade_driven"); os.chdir("/home/mdenolle/wt_v4b_ds/workflow/12_cascade_driven"); ARG=sys.argv[1:]; sys.argv=sys.argv[:1]
import numpy as np, pandas as pd, matplotlib.patheffects as pe
from db223_paper_figs import plt, Line2D, G, FS, PBRED, AXC, degfmt, newlines
PR="/wd1/mdenolle_data/paper_plan/v4b_reloc_1219/production/"; C="/wd1/mdenolle_data/paper_plan/catalog_compare_1214/data/cache_ref_"
D=pd.read_parquet(PR+"relocated.parquet"); A=pd.read_parquet(PR+"anchors.parquet"); ST=pd.read_csv("/wd1/mdenolle_data/picks_share/stations/stations_ver5_v6.csv"); ST=ST[ST.seafloor.astype(str)=="True"]
REG=[("AX","Axial","mldd","cabled array, double difference",(-130.125,-129.895,45.865,46.025),5,.35,.05),("NK","Nootka","hutchinson","seafloor arrays 2010, 2014",(-129.9,-126.3,48.35,50.15),26,.75,1),("GO","Mendocino","gong","Gong & Lee 2025",(-125.1,-123.3,39.9,41.0),4,.45,.5)]
def halo(ax,x,y,t,**k): ax.text(x,y,t,**{**dict(fontsize=FS,ha="center",va="center",zorder=12,path_effects=[pe.withStroke(linewidth=6,foreground="white",alpha=.92)]),**k})
def maps():
    f,ax=plt.subplots(3,3,figsize=(24,23.2),gridspec_kw=dict(height_ratios=[1,.77,.81])); BLU="#1F6FEB"; OR="#E3440B"; GR="#3a3a3a"
    for i,(r,n,c,cn,bb,s,a,tick) in enumerate(REG):
        g=D[(D.reg==r)&D.in_reach]; o=D[(D.reg==r)&~D.in_reach]; ref=pd.read_parquet(C+c+".parquet"); ref=ref[ref.lon.between(*bb[:2])&ref.lat.between(*bb[2:])&ref.t.between(1262304000,1483228800)]
        for j,(x,y,col,t) in enumerate(((g.lon,g.lat,BLU,"this catalog"),(g.n_lon,g.n_lat,OR,"relocated"),(ref.lon,ref.lat,GR,cn))):
            b=ax[i,j]; pad=.02; G.pale(b,(bb[0]-pad,bb[1]+pad,bb[2]-pad,bb[3]+pad),1,.2); b.set_xlim(*bb[:2]); b.set_ylim(*bb[2:]); b.scatter(x,y,s=s,c=col,lw=0,alpha=a,rasterized=True,zorder=5); G.pb2002(b,bb,color=PBRED,lw=2.6,zorder=4)
            if r!="AX": newlines(b,4)
            if r=="GO": b.axvline(-124.6,color="k",lw=2.4,ls=(0,(4,3)),zorder=9)
            q=ST[ST.lon.between(*bb[:2])&ST.lat.between(*bb[2:])]; b.scatter(q.lon,q.lat,marker="^",s=170,fc="white",ec="k",lw=2,zorder=10); k=((x>bb[0])&(x<bb[1])&(y>bb[2])&(y<bb[3])).sum(); b.xaxis.set_major_locator(plt.MultipleLocator(1 if r=="NK" else .5 if r=="GO" else .1)); b.yaxis.set_major_locator(plt.MultipleLocator(.5 if r!="AX" else .05)); degfmt(b); b.set_title(f"{'abcdefghi'[3*i+j]}  {n}: {t}" if j<2 else f"{'abcdefghi'[3*i+j]}  {t}",fontsize=FS+3); halo(b,.03,.04,f"{k:,} events",ha="left",va="bottom",transform=b.transAxes); print(r,t,k,"in reach",len(g),"out",len(o))
    h=[Line2D([],[],marker="o",lw=0,ms=14,color=BLU,label="this catalog"),Line2D([],[],marker="o",lw=0,ms=14,color=OR,label="same events, relocated"),Line2D([],[],marker="o",lw=0,ms=14,color=GR,label="published catalog used for the station terms"),Line2D([],[],marker="^",lw=0,ms=14,mfc="w",mec="k",mew=2,label="seafloor station"),Line2D([],[],color=PBRED,lw=3,label="plate model PB2002"),Line2D([],[],color=AXC,lw=6,label="boundary from this catalog",path_effects=[pe.withStroke(linewidth=8.4,foreground="k")])]
    f.tight_layout(rect=(0,.06,1,1),h_pad=1.5,w_pad=1.5); f.legend(handles=h,loc="lower center",ncol=3,frameon=False,fontsize=FS+1); f.savefig(PR+"figs/S16_regional_relocation.png",dpi=90); print("S16")
def scores():
    s=pd.read_csv(PR+"compare.csv"); N={"AX":"Axial","NK":"Nootka","GO":"Mendocino"}; s["test"]=s.test.fillna(""); s["o"]=s.reg.map({"AX":0,"NK":1,"GO":2})*100+np.where(s.test.str.contains("coast"),50,0)+(~s.anchor)*1; s=s.sort_values("o",kind="stable").reset_index(drop=True); f,ax=plt.subplots(1,2,figsize=(25,17.5),sharey=True,gridspec_kw=dict(width_ratios=[1.2,1])); a,b=ax; L=[]; K=(("v4B","#1F6FEB","o",17),("new","#E3440B","D",15),("v63","#6b6b6b","s",14)); ANC={"AX":"cabled-array catalog","NK":"Hutchinson et al. 2023","GO":"Gong & Lee 2025"}; y=0; Y=[]; last=None
    for _,r in s.iterrows():
        grp=(r.reg,"coast" in r.test); y+=1.0 if last in (None,grp) else 1.5; last=grp; Y.append(y); part="" if r.reg!="GO" else (", coast and land" if "coast" in r.test else ", offshore"); L.append(f"{N[r.reg]}{part}\n"+(ANC[r.reg]+" *" if r.anchor else r.test.split(",")[0])+f" ({r.n:,.0f})")
        for k,(v,c,m,z) in enumerate(K): q=y+(k-1)*.25; a.plot([r[v+"_lo"],r[v+"_hi"]],[q,q],color=c,lw=5,alpha=.45,solid_capstyle="round"); a.plot(r[v],q,m,color=c,ms=z,mec="w",mew=1.4,zorder=5); b.plot(r["east_"+v],q,m,color=c,ms=z,mec="w",mew=1.4,zorder=5)
    a.set_yticks(Y,L); a.set_ylim(y+.7,.3); a.set_xlim(left=0); [z.grid(axis="x",color=".9") for z in ax]; b.axvline(0,color="#555",lw=1.5); a.set_xlabel("median distance (km), 95 % interval"); b.set_xlabel("median offset to the east (km)"); a.set_title("a  Distance to published epicentres"); b.set_title("b  East-west offset")
    f.legend(handles=[Line2D([],[],marker=m,lw=0,ms=16,color=c,label=l) for (_,c,m,_),l in zip(K,("this catalog","relocated here","comparison catalog (NonLinLoc)"))],ncol=3,loc="upper center",frameon=False,fontsize=FS+1); f.tight_layout(rect=(0,0,1,.96)); f.savefig(PR+"figs/S17_relocation_scores.png",dpi=90); print("S17")
for w in ARG or ["maps","scores"]: dict(maps=maps,scores=scores)[w]()
