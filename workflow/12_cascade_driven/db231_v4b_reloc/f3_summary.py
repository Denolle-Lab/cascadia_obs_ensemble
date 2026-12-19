"""Summary figure: would a relocation of v4B work? Distance and depth offset by region for the kinds of station terms, two models."""
from r0_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":21,"axes.titlesize":23,"axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False})
s=pd.read_csv(O+"partB_scores.csv"); RG=["BL","AX","NK","MG","GO"]; SH={"BL":"Blanco","AX":"Axial","NK":"Nootka","MG":"Oregon, Wash.","GO":"Mendocino"}
A={"self":("own terms","#f47230","s"),"ref":("anchored, other days","#257de0","o"),"space":("anchored, other half","#008a17","D")}
f,ax=plt.subplots(2,2,figsize=(20,16.5),sharey=True)
for i,m in enumerate(("v0.4.2","v0.5.2")):
    for j,(v,lo,hi,b4,b6,xl) in enumerate((("d","d_lo","d_hi","d_v4B","d_v63","median distance to reference epicentre (km)"),("dz","dz_lo","dz_hi","dz_v4B","dz_v63","median depth minus reference depth (km)"))):
        a=ax[i,j]
        for y0,r in enumerate(RG):
            q=s[(s.reg==r)&(s.model==m)].set_index("arm"); a.plot([q[b4]["self"]]*2,[y0-.4,y0+.4],color="#111",lw=5,label="v4B as delivered" if y0==0 else None,zorder=4); a.plot([q[b6]["self"]]*2,[y0-.4,y0+.4],color="#999",lw=4,ls=(0,(1.2,.8)),label="v6.3" if y0==0 else None,zorder=3)
            for k,(n,(l,c,mk)) in enumerate(A.items()):
                y=y0+(k-1)*.24; z=q.loc[n]; a.plot([z[lo],z[hi]],[y,y],color=c,lw=4,alpha=.5,solid_capstyle="round"); a.plot(z[v],y,mk,color=c,ms=16,mec="white",mew=1.5,label=l if y0==0 else None,zorder=5)
            if y0: a.axhline(y0-.5,color="#e3e3e3",lw=1)
        a.set_yticks(range(5),[f"{SH[r]}\n({int(s[(s.reg==r)&(s.arm=='self')].n.max())})" for r in RG]); a.set_ylim(4.5,-.5); a.grid(axis="x",color="#eee"); a.set_xlabel(xl); a.set_title(("Epicentre, " if j==0 else "Depth, ")+m,loc="left")
        if j==0: a.set_xlim(left=0)
        else: a.axvline(0,color="#555",lw=1.2)
h,l=ax[0,0].get_legend_handles_labels(); f.legend(h,l,ncol=5,loc="upper center",frameon=False,columnspacing=1.2,handletextpad=.4); f.tight_layout(rect=(0,0,1,.95),h_pad=2); f.savefig(O+"figs/fC_summary.png",dpi=100); print("ok")
