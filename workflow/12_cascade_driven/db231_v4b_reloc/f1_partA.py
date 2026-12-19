"""Figure, Part A: misfit of S minus P by region and model; v0.5.2 misfit against its own shallow delay."""
from r0_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":19,"axes.titlesize":21,"axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False,"font.family":"DejaVu Sans"})
s=pd.read_csv(O+"partA_scores.csv"); w=pd.read_csv(O+"partA_seafloor_with_delays.csv"); C={"v0.4.2":"#257de0","v0.5.2":"#f47230","v0.5.3-B":"#008a17","network 1D":"#6a4ce2"}; K={"v0.4.2":"o","v0.5.2":"s","v0.5.3-B":"D","network 1D":"^"}
G=[("Blanco: deep sea","Blanco\ndeep sea"),("Nootka: deep sea","Nootka\ndeep sea"),("Mendocino: deep sea","Mendocino\ndeep sea"),("Mendocino: shelf/slope","Mendocino\nshelf, slope"),("Oregon-Washington margin: shelf/slope","Oregon, Wash.\nshelf, slope"),("land","Land")]
f,(a,b)=plt.subplots(1,2,figsize=(20,9.5),gridspec_kw=dict(width_ratios=[1.35,1]))
for i,(g,l) in enumerate(G):
    for k,m in enumerate(C):
        r=s[(s.group==g)&(s.model==m)].iloc[0]; y=i+(k-1.5)*.19; a.plot([r.lo,r.hi],[y,y],color=C[m],lw=3.5,alpha=.55,solid_capstyle="round"); a.plot(r.rms,y,K[m],color=C[m],ms=13,mec="white",mew=1.5,label=m if i==0 else None)
    if i: a.axhline(i-.5,color="#e3e3e3",lw=1)
a.set_yticks(range(len(G)),[f"{l} ({int(s[s.group==g].stations.iloc[0])})" for g,l in G]); a.set_ylim(len(G)-.5,-.5); a.set_xlim(0,1.8); a.set_xlabel("misfit of S minus P time, rms of station medians (s)"); a.set_title("No model fits best everywhere",loc="left",pad=64); a.legend(ncol=4,loc="lower left",bbox_to_anchor=(-.02,1.0),frameon=False,columnspacing=1.0,handletextpad=.2)
d=w[w.cls=="deep sea"]; R={"BL":("Blanco","#257de0","o"),"NK":("Nootka","#f2a600","^"),"GO":("Mendocino","#008a17","D"),"MG":("Oregon","#6a4ce2","s")}
for r,(n,c,k) in R.items(): q=d[d.reg==r]; b.scatter(q["v0.5.2|SP2"],q["v0.5.2"],s=150,c=c,marker=k,ec="white",lw=1.2,label=f"{n} ({len(q)})",zorder=3)
b.axhline(0,color="#555",lw=1.5); b.set_xlabel("S minus P delay of the top 2 km in v0.5.2 (s)"); b.set_ylabel("measured minus model, S minus P (s)"); b.set_title("Deep sea: picks lack the v0.5.2 delay",loc="left",pad=20); b.legend(loc="upper right",frameon=False,handletextpad=.1,title="stations",alignment="left"); b.set_xlim(.4,2.0); b.text(1.98,.04,"picks late",ha="right",va="bottom",color="#555"); b.text(1.98,-.06,"picks early",ha="right",va="top",color="#555"); b.grid(color="#eee"); a.grid(axis="x",color="#eee")
f.tight_layout(w_pad=3); f.savefig(O+"figs/fA_delays_by_model.png",dpi=110); print("ok")
