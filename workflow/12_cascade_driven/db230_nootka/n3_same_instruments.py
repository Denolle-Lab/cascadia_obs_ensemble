"""Are J01-J35 of Littel et al. 2023 the SeaJade II stations SJ01-SJ35? Arrival times at JNN against SJNN and against the other stations, 2014."""
import pandas as pd, numpy as np
D="/wd1/mdenolle_data/paper_plan/nootka_1219/data/"; h=pd.read_csv(D+"hutchinson_2020_osf/Supplemental_Table_A1.txt"); h=h[h.ev_dt.str[:4]=="2014"]; h=h[h.sta.str.upper().str.startswith("SJ")]; h["t"]=pd.to_datetime(h.ar_dt.str[:26]).astype("datetime64[ns]").astype("int64")/1e9; R=[]; t0=None; nev=0; nj=0; hit=False
for l in open(D+"littel_2023/6795945_phase_REST_initial_all.dat"):
    p=l.split()
    if p[0]=="#":
        nj+=hit; hit=False; y=int(p[1]); t0=None
        if y==2014: nev+=1; t0=(pd.Timestamp(y,int(p[2]),int(p[3]))-pd.Timestamp(0)).total_seconds()+int(p[4])*3600+int(p[5])*60+float(p[6])
    elif t0 and p[0][0]=="J" and len(p[0])==3 and p[0][1:].isdigit(): hit=True; R.append((p[0],p[3],t0+float(p[1])))
nj+=hit; r=pd.DataFrame(R,columns=["sta","ph","t"]); print("Littel 2014 events:",nev,"with a pick at J01-J35:",nj,"| such picks:",len(r),"stations",r.sta.nunique()); T=[]
for k,g in r.groupby("sta"):
    f=lambda q,ph: np.sort(q[(q.phase.str.upper().str[0]==ph)].t.values); a=0; n=0; b=0
    for ph in ("P","S"):
        x=np.sort(g[g.ph==ph].t.values); y=f(h[h.sta.str.upper()=="SJ"+k[1:]],ph); o=np.random.default_rng(1).choice([c for c in h.sta.str.upper().unique() if c!="SJ"+k[1:]],5,replace=False)
        near=lambda x,y: 0 if len(x)<1 or len(y)<2 else int((np.minimum(abs(x[np.clip(np.searchsorted(x,y),1,len(x)-1)]-y),abs(x[np.clip(np.searchsorted(x,y),1,len(x)-1)-1]-y))<.2).sum())
        a+=near(x,y); n+=len(y); b+=np.mean([near(x,f(h[h.sta.str.upper()==c],ph))/max(1,len(f(h[h.sta.str.upper()==c],ph))) for c in o])/2
    T.append((k,n,round(100*a/max(n,1)),round(100*b)))
T=pd.DataFrame(T,columns=["littel","array picks","% within 0.2 s of a Littel pick, same number","% other numbers"]); print(T.to_string(index=False)); print(T.median(numeric_only=True))
