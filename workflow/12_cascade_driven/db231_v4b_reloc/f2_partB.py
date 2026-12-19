"""Figure, Part B: relocated v4B events against independent positions, by region, model and kind of station terms."""
from r0_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":20,"axes.titlesize":22,"axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False})
s=pd.read_csv(O+"partB_scores.csv"); C={"v0.4.2":"#257de0","v0.5.2":"#f47230","v0.5.3-B":"#008a17","network 1D":"#6a4ce2"}; K={"v0.4.2":"o","v0.5.2":"s","v0.5.3-B":"D","network 1D":"^"}
RG=[r for r in ("BL","AX","NK","MG","GO","SH") if (s.reg==r).any()]; SH={"BL":"Blanco","AX":"Axial","NK":"Nootka","MG":"Oregon, Wash.","GO":"Mendocino","SH":"Airgun shots"}
f,ax=plt.subplots(2,2,figsize=(20,18),sharey=True)
for i,(arm,t) in enumerate((("self","terms from the events themselves"),("ref","terms from reference events"))):
    for j,(v,lo,hi,base,xl) in enumerate((("d","d_lo","d_hi","d_v4B","median distance to reference epicentre (km)"),("dz","dz_lo","dz_hi","dz_v4B","median depth minus reference depth (km)"))):
        a=ax[i,j]
        for y0,r in enumerate(RG):
            q=s[(s.reg==r)&(s.arm==arm)]; b=s[(s.reg==r)&(s.arm=="self")].iloc[0]; a.plot([b[base]]*2,[y0-.42,y0+.42],color="#111",lw=4,label="v4B as delivered" if y0==0 else None,zorder=4); n="d_v63" if j==0 else "dz_v63"; a.plot([b[n]]*2,[y0-.42,y0+.42],color="#999",lw=4,ls=(0,(1.2,.8)),label="v6.3" if y0==0 else None,zorder=3)
            for k,m in enumerate(C):
                z=q[q.model==m]
                if len(z): z=z.iloc[0]; y=y0+(k-1.5)*.2; a.plot([z[lo],z[hi]],[y,y],color=C[m],lw=3.5,alpha=.5,solid_capstyle="round"); a.plot(z[v],y,K[m],color=C[m],ms=14,mec="white",mew=1.5,label=m if y0==0 else None,zorder=5)
            if y0: a.axhline(y0-.5,color="#e3e3e3",lw=1)
        a.set_yticks(range(len(RG)),[f"{SH[r]}\n({int(s[(s.reg==r)&(s.arm=='self')].n.max())})" for r in RG]); a.set_ylim(len(RG)-.5,-.5); a.grid(axis="x",color="#eee"); a.set_xlabel(xl); a.set_title(("Epicentre: " if j==0 else "Depth: ")+t,loc="left")
        if j==0: a.set_xlim(left=0)
        else: a.axvline(0,color="#555",lw=1.2)
h,l=ax[0,0].get_legend_handles_labels(); f.legend(h,l,ncol=6,loc="upper center",frameon=False,columnspacing=1.3,handletextpad=.4); f.tight_layout(rect=(0,0,1,.955),h_pad=2); f.savefig(O+"figs/fB_relocation.png",dpi=100); print("ok")
