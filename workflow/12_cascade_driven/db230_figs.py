#!/usr/bin/env python3
"""D-B230 figures of the paper draft: S12 airgun shots against the velocity models, S13 crust or mantle at Blanco, S14 two published Blanco catalogs against each other.
python db230_figs.py S12|S13|S14   Tables come from looks_1219 and from /wd1/mdenolle_data/paper_plan/moho_class_1219 (private)."""
import sys, numpy as np, pandas as pd
WHICH=sys.argv[1:]; sys.argv=sys.argv[:1]
import db223_paper_figs as F
from db223_paper_figs import plt, G, FS, BOX, BLUE, VERM, GREEN, GOLD, PURP, INK, PBRED, degfmt, save, Line2D, Patch
O="/wd1/mdenolle_data/paper_plan/moho_class_1219/"
ST=pd.read_csv("/wd1/mdenolle_data/picks_share/stations/stations_ver5_v6.csv"); ST["station"]=ST.station+"."+ST.network; ST=ST.drop_duplicates("station").set_index("station"); ST["sea"]=ST.seafloor.astype(str)=="True"


def s12():
    """Airgun shots of 3-6 July 2012 as a test of the velocity models that does not depend on earthquake depth."""
    d=pd.read_parquet(O+"shots/residuals.parquet"); d["e"]=d.r-d.groupby(["model","event_ID"]).r.transform("median")
    sg=pd.read_csv("/wd1/mdenolle_data/paper_plan/airgun_1218/airgun_flags_v4B.csv"); sg=sg[sg.shot=="airgun shot"]; s1=ST.loc[d.station.unique()]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(24,10.5),gridspec_kw=dict(wspace=.42,width_ratios=[1.15,1]))
    bb=(-126.0,-121.9,43.1,45.6); s1=s1[s1.lat<bb[3]-.05]; G.pale(ax,bb,1); ax.scatter(sg.ship_lon,sg.ship_lat,s=34,c=VERM,lw=0,zorder=5); ax.scatter(s1.lon[~s1.sea],s1.lat[~s1.sea],marker="^",s=280,fc="w",ec="k",lw=2,zorder=6); ax.scatter(s1.lon[s1.sea],s1.lat[s1.sea],s=280,c=BLUE,ec="k",lw=2,zorder=6)
    for a in s1.index[s1.sea]: ax.text(s1.lon[a]-.12,s1.lat[a]+(.06 if a[:4]=="J33A" else -.13),a[:4],fontsize=FS+1,ha="right",weight="bold",bbox=BOX,zorder=7)
    degfmt(ax); ax.set_xticks([-125,-124,-123,-122]); ax.set_title("a  Airgun shots and stations")
    ax.legend(handles=[Line2D([],[],marker="o",lw=0,ms=9,color=VERM,label="airgun shot, July 2012"),Line2D([],[],marker="o",lw=0,ms=15,mfc=BLUE,mec="k",label="seafloor station"),Line2D([],[],marker="^",lw=0,ms=15,mfc="w",mec="k",label="land station")],loc="upper center",bbox_to_anchor=(.5,-.09),ncol=3,frameon=False,handletextpad=.2,columnspacing=1.2)
    g=d[d.e.abs()<3].groupby(["station","model"]).agg(e=("e","median"),n=("e","size")).reset_index(); g=g[g.n>=5]; sea=list(s1.index[s1.sea])
    o=sorted(g[g.model=="v0.5.2"].station,key=lambda a:(a in sea,g[(g.station==a)&(g.model=="v0.5.2")].e.iloc[0])); n=g[g.model=="v0.5.2"].set_index("station").n
    for m,c,k,y0,l in (("v0.5.2",VERM,"s",-.17,"v0.5.2, without shelf sediment"),("v0.5.3-B",GREEN,"o",.17,"v0.5.3, with sediment")):
        q=g[g.model==m].set_index("station").loc[o]; bx.scatter(q.e,np.arange(len(o))+y0,s=280,marker=k,c=c,ec="k",lw=1.5,zorder=4,label=l)
    bx.set_yticks(range(len(o))); bx.set_yticklabels([f"{a.split('.')[0]} ({n[a]})" for a in o])
    for t,a in zip(bx.get_yticklabels(),o):
        if a in sea: t.set_color(BLUE); t.set_fontweight("bold")
    bx.axvline(0,color=".4",lw=2); bx.grid(axis="x",color=".92"); bx.set_xlabel("arrival later than the model (s), median of the station"); bx.set_title("b  P waves of the shots against two models"); bx.legend(loc="upper center",bbox_to_anchor=(.4,-.12),ncol=1,frameon=False); save(fig,"S12_shots_models")


P0,P1=np.array([-126.60,43.00]),np.array([-130.45,44.52]); CC=np.cos(np.radians(43.8)); U=np.array([(P1-P0)[0]*CC,(P1-P0)[1]]); U=U/np.hypot(*U)


def s13():
    """Map of crust, mantle and unclassified earthquakes, and the share of mantle events along strike in the two published catalogs."""
    g=pd.read_parquet(O+"blanco_classes.parquet"); fig,(ax,bx)=plt.subplots(2,1,figsize=(19,18),gridspec_kw=dict(height_ratios=[1.75,1],hspace=.27)); bb=(-130.95,-126.15,42.6,44.85); G.pale(ax,bb,1)
    u=g[g.cls=="unclassified"]; c=g[g.cls!="unclassified"].sample(frac=1,random_state=1); ax.scatter(u.lon,u.lat,s=5,c=".55",lw=0,zorder=4,rasterized=True); ax.scatter(c.lon,c.lat,s=20,c=c.cls.map(dict(crust=BLUE,mantle=VERM)),lw=0,zorder=6,rasterized=True)
    o=ST[ST.sea&ST.network.isin(["X9","7D","Z5"])&ST.lon.between(bb[0],bb[1])&ST.lat.between(bb[2],bb[3])&(ST.network=="X9")]; ax.scatter(o.lon,o.lat,marker="^",s=150,fc="w",ec="k",lw=1.8,zorder=7)
    for km in (0,100,180,195,300):
        q=P0+U*km/111.2/np.array([CC,1]); n=np.array([-U[1]/CC,U[0]]); n=n*np.sign(n[1]); w=34/111.2
        ax.plot([q[0]-n[0]*w,q[0]+n[0]*w],[q[1]-n[1]*w,q[1]+n[1]*w],color="k",lw=1.6,ls=":",zorder=5); ax.text(q[0]+n[0]*w*(1.22 if km!=195 else 1.22)+(.10 if km==180 else -.02 if km==195 else 0),q[1]+n[1]*w*1.2+(.17 if km==195 else 0),f"{km} km",fontsize=FS,ha="left" if km==180 else "right" if km==195 else "center",va="bottom",bbox=BOX,zorder=8)
    degfmt(ax); ax.set_title("a  Crust or mantle, where it can be said"); n=g.cls.value_counts()
    ax.legend(handles=[Line2D([],[],marker="o",lw=0,ms=13,color=BLUE,label=f"crust ({n['crust']:,})"),Line2D([],[],marker="o",lw=0,ms=13,color=VERM,label=f"mantle ({n['mantle']:,})"),Line2D([],[],marker="o",lw=0,ms=8,color=".55",label=f"unclassified ({n['unclassified']:,})"),Line2D([],[],marker="^",lw=0,ms=13,mfc="w",mec="k",label=f"seafloor station, 2012-2013 ({len(o)})")],loc="lower left",framealpha=.95,labelspacing=.35,handletextpad=.3)
    e=np.arange(0,361,20); m=(e[:-1]+e[1:])/2; rng=np.random.default_rng(2); day=pd.to_datetime(g.when,utc=True).dt.floor("D")
    for col,k,l,mk,dx in (("zL",PURP,"Lange et al. 2026","o",-2),("zN",GREEN,"Niksejel & Zhang 2026","s",2)):
        q=g[g[col].notna()]; X=[]
        for a,b in zip(e[:-1],e[1:]):
            z=q[q.x.between(a,b,inclusive="left")]
            if len(z)<30: X.append((np.nan,)*3); continue
            M=(z[col]>6).values; d=day[z.index].values; ud,kk=np.unique(d,return_inverse=True); ix=[np.flatnonzero(kk==j) for j in range(len(ud))]; B=[100*M[np.concatenate([ix[j] for j in rng.integers(0,len(ud),len(ud))])].mean() for _ in range(300)]; X.append((100*M.mean(),*np.percentile(B,[2.5,97.5])))
        X=np.array(X); bx.errorbar(m+dx,X[:,0],yerr=[X[:,0]-X[:,1],X[:,2]-X[:,0]],fmt=mk+"-",ms=13,lw=3,color=k,label=l)
    for km in (180,195): bx.axvline(km,color="k",lw=1.6,ls=":")
    bx.set_xlim(0,352); bx.invert_xaxis(); bx.set_ylim(0,100); bx.grid(axis="y",color=".92"); bx.set_xlabel("km along strike, from the east end (west to the left, as on the map)"); bx.set_ylabel("below the Moho\n(% of events)"); bx.set_title("b  Share of mantle earthquakes in the two published catalogs"); bx.legend(loc="upper left",framealpha=.95); save(fig,"S13_crust_mantle")


def s14():
    """Lange et al. 2026 against Niksejel & Zhang 2026, same earthquakes."""
    m=pd.read_parquet(O+"lange_niksejel.parquet"); t=pd.read_csv(O+"lange_niksejel_table.csv"); fig=plt.figure(figsize=(24,19)); gs=fig.add_gridspec(2,2,hspace=.28,wspace=.32,height_ratios=[1.35,1])
    ax=fig.add_subplot(gs[0,0]); ok=m.zL.between(-2,16)&m.zN.between(-2,16); h=ax.hexbin(m.zL[ok],m.zN[ok],gridsize=36,extent=(-2,16,-2,16),bins="log",cmap="Greys",mincnt=1,lw=0); ax.plot([-3,18],[-3,18],color=GOLD,lw=3); ax.axvline(6,color=BLUE,lw=3,ls="--"); ax.axhline(6,color=BLUE,lw=3,ls="--"); ax.set_aspect("equal"); ax.set_xlim(-3,18); ax.set_ylim(20,-5); ax.set_xticks(range(0,17,4)); ax.set_yticks(range(0,17,4))
    f=m.cls.value_counts(normalize=True)*100
    for x,y,c,l,ha,va in ((5.6,-4.7,"crust in both","crust in both","right","top"),(17.7,19.7,"mantle in both","mantle in both","right","bottom"),(17.7,-4.7,"mantle Lange only","mantle in Lange only","right","top"),(5.6,19.7,"mantle Niksejel only","mantle in\nNiksejel only","right","bottom")): ax.text(x,y,f"{l}\n{f[c]:.0f} %",fontsize=FS-1,ha=ha,va=va,weight="bold",bbox=BOX,linespacing=1.1)
    ax.set_xlabel("Lange et al.: km below the seafloor"); ax.set_ylabel("Niksejel & Zhang: km below the seafloor"); ax.set_title(f"a  Same {len(m):,} earthquakes"); cb=fig.colorbar(h,ax=ax,shrink=.8,pad=.03); cb.set_label("earthquakes")
    bx=fig.add_subplot(gs[0,1]); e=np.arange(0,361,20); c=(e[:-1]+e[1:])/2; d=m.zN-m.zL; Q=np.array([np.percentile(d[m.x.between(a,b,inclusive="left")],[25,50,75]) if m.x.between(a,b,inclusive="left").sum()>29 else [np.nan]*3 for a,b in zip(e[:-1],e[1:])])
    bx.axhline(0,color=".4",lw=2); bx.errorbar(c,Q[:,1],yerr=[Q[:,1]-Q[:,0],Q[:,2]-Q[:,1]],fmt="o",ms=14,lw=3.5,color=INK)
    for km in (180,195): bx.axvline(km,color="k",lw=1.6,ls=":")
    bx.set_xlim(0,360); bx.set_ylim(-4.6,6.6); bx.invert_xaxis(); bx.set_xlabel("km along strike, from the east end (west to the left)"); bx.set_ylabel("Niksejel & Zhang minus Lange et al. (km)"); bx.set_title("b  Depth difference along Blanco"); bx.text(.02,.96,"Niksejel & Zhang deeper",transform=bx.transAxes,va="top",fontsize=FS); bx.text(.98,.04,"Lange et al. deeper",transform=bx.transAxes,ha="right",fontsize=FS); bx.grid(axis="y",color=".92")
    cx=fig.add_subplot(gs[1,:]); G_=[("all","all"),("seafloor station 0-7.5 km","station within 7.5 km"),("seafloor station 7.5-15 km","station 7.5 to 15 km away"),("seafloor station 15-30 km","station 15 to 30 km away"),("seafloor station 30-60 km","station 30 to 60 km away"),("M 1.5-2.5","M 1.5 to 2.5"),("M 2.5-3.5","M 2.5 to 3.5"),("M 3.5-7","M 3.5 and above")]; t=t.set_index("group")
    q=t.loc[[a for a,_ in G_]]; y=np.arange(len(q)); cx.errorbar(q.same_side,y,xerr=[q.same_side-q.lo,q.hi-q.same_side],fmt="o",ms=16,lw=4,color=INK); cx.set_yticks(y); cx.set_yticklabels([f"{l} ({n:,})" for (_,l),n in zip(G_,q.n)]); cx.set_ylim(len(q)-.4,-.6); cx.set_xlim(0,100); cx.axvline(CHANCE(m),color=VERM,lw=3,ls="--"); cx.text(CHANCE(m)-1,len(q)-.6,"expected by chance, all events",color=INK,ha="right",fontsize=FS); cx.grid(axis="x",color=".92"); cx.set_xlabel("same side of the Moho in both catalogs (% of events, 95 % interval)"); cx.set_title("c  Agreement changes little with station distance or magnitude"); save(fig,"S14_lange_niksejel")


def CHANCE(m): a,b=m.L_m.mean(),m.N_m.mean(); return 100*(a*b+(1-a)*(1-b))


def s15():
    """Nootka and Explorer: epicentres against two seafloor arrays and two Canadian regional catalogs, which also used array stations."""
    B="/wd1/mdenolle_data/paper_plan/nootka_1219/"; sys.path.insert(0,B+"code"); import n1_match as n; K=n.load(); A=pd.read_parquet(B+"nootka_matches.parquet"); bx0=n.BOX; inb=lambda d,x="lon",y="lat": d[x].between(bx0[0],bx0[1])&d[y].between(bx0[2],bx0[3])
    fig=plt.figure(figsize=(24,21)); gs=fig.add_gridspec(2,2,hspace=.34,wspace=.42,height_ratios=[1.35,1]); bb=(-130.6,-126.0,47.9,50.4)
    for i,(t,L) in enumerate((("a  Seafloor arrays, 2010 and 2014",(("SeaJade II 2014",PURP,"January to November 2014"),("SeaJade I 2010",GREEN,"July to September 2010"))),("b  This catalog, 2010-2016",(("this catalog",INK,"all years"),)))):
        ax=fig.add_subplot(gs[0,i]); G.pale(ax,bb,1); G.pb2002(ax,bb,color=PBRED,lw=3)
        for k,c,l in L: d=K[k]; d=d[d.lon.between(bb[0],bb[1])&d.lat.between(bb[2],bb[3])]; ax.scatter(d.lon,d.lat,s=13,c=c,lw=0,alpha=.8,zorder=5,rasterized=True); ax.plot([],[],"o",ms=12,color=c,label=f"{l} ({len(d):,})")
        if i:
            o=ST[ST.lon.between(bb[0],bb[1])&ST.lat.between(bb[2],bb[3])]; ax.scatter(o.lon,o.lat,marker="^",s=170,fc="w",ec="k",lw=1.8,zorder=6); ax.plot([],[],"^",ms=13,mfc="w",mec="k",label=f"station used ({len(o)})")
        ax.set_xlim(bb[0],bb[1]); ax.set_ylim(bb[2],bb[3]); degfmt(ax); ax.set_title(t); ax.legend(loc="upper center",bbox_to_anchor=(.5,-.07),ncol=1 if i==0 else 2,frameon=False,handletextpad=.3)
        for tx,x,y in (("Nootka\nfault zone",-128.45,48.3),("Vancouver Island",-126.8,50.28),("Explorer\nplate",-129.6,49.55)): ax.text(x,y,tx,fontsize=FS,ha="center",weight="bold",bbox=BOX,zorder=8)
    H=K["SeaJade II 2014"]; H=H[inb(H)]; key=lambda d:set(zip(d.tb.round(3),d.lab.round(5))); e=np.array([.5,1,1.5,2,2.5,3,3.5,7]); ax=fig.add_subplot(gs[1,0]); m=np.arange(len(e)-1); N=[int(H.mag.between(a,b,inclusive="left").sum()) for a,b in zip(e[:-1],e[1:])]; T=[]
    for k,c,mk,l in (("this catalog",VERM,"o","this catalog"),("NonLinLoc",BLUE,"s","comparison catalog (NonLinLoc)"),("Merrill 2022",GOLD,"^","Merrill et al. 2022, regional"),("Littel 2023",INK,"D","Littel et al. 2023, regional")):
        q=key(A[(A.a==k)&(A.b=="SeaJade II 2014")]); f=np.array([x in q for x in zip(H.t.round(3),H.lat.round(5))]); y=[100*f[H.mag.between(a,b,inclusive="left").values].mean() for a,b in zip(e[:-1],e[1:])]; ax.plot(m,y,mk+"-",ms=20 if k=="NonLinLoc" else 12,lw=7 if k=="NonLinLoc" else 3,color=c,label=l,zorder=3 if k=="NonLinLoc" else 4); T.append((k,f.sum(),np.round(y).tolist()))
    ax.set_xticks(m); ax.set_xticklabels([f"{a:g}-{b:g}\n({n_})" if b<7 else f">{a:g}\n({n_})" for a,b,n_ in zip(e[:-1],e[1:],N)]); ax.set_ylim(0,100); ax.grid(axis="y",color=".92"); ax.set_xlabel("magnitude in the seafloor-array catalog (number of events)"); ax.set_ylabel("also in the other catalog (%)"); ax.set_title("c  2014 seafloor-array events found by others"); ax.legend(loc="upper center",bbox_to_anchor=(.45,-.2),ncol=2,frameon=False,columnspacing=1.2,handletextpad=.4); print(*T,sep="\n")
    ax=fig.add_subplot(gs[1,1]); nm=("this catalog","NonLinLoc","Merrill 2022","Littel 2023"); q=pd.concat({k:A[(A.a==k)&(A.b=="SeaJade II 2014")&inb(A,"lob","lab")].drop_duplicates(["tb","lab","lob"]).set_index(["tb","lab","lob"]).d for k in nm},axis=1,join="inner"); day=(q.index.get_level_values(0)//86400).values; u=np.unique(day); rng=np.random.default_rng(4); ix=[np.flatnonzero(day==x) for x in u]
    for i,(k,l,c) in enumerate(zip(nm,("this catalog","comparison catalog\n(NonLinLoc)","Merrill et al. 2022","Littel et al. 2023"),(VERM,BLUE,GOLD,INK))):
        v=q[k].values; w=np.percentile([np.median(v[np.concatenate([ix[z] for z in rng.integers(0,len(u),len(u))])]) for _ in range(1000)],[2.5,97.5]); ax.errorbar(np.median(v),i,xerr=[[np.median(v)-w[0]],[w[1]-np.median(v)]],fmt="o",ms=18,lw=4.5,color=c); print(k,round(np.median(v),1),w.round(1))
    ax.set_yticks(range(4)); ax.set_yticklabels(["this catalog","comparison catalog\n(NonLinLoc)","Merrill et al. 2022","Littel et al. 2023"]); ax.set_ylim(3.6,-.6); ax.set_xlim(0,12); ax.grid(axis="x",color=".92"); ax.set_xlabel("km from the seafloor-array epicentre (median, 95 %)"); ax.set_title(f"d  Same {len(q)} earthquakes of 2014 in all five"); save(fig,"S15_nootka")


if __name__=="__main__":
    for w in WHICH: globals()[w.lower()]()
