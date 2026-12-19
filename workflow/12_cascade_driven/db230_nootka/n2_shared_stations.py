"""Did Littel et al. 2023 use picks of the seafloor arrays? Station names of both pick files, by year, and how many Littel events have an array pick."""
import pandas as pd, collections
D="/wd1/mdenolle_data/paper_plan/nootka_1219/data/"; h=pd.read_csv(D+"hutchinson_2020_osf/Supplemental_Table_A1.txt"); h["y"]=h.ev_dt.str[:4].astype(int); h["sta"]=h.sta.str.upper().str.strip()
for y in (2010,2014): print("array pick table",y,"events",h[h.y==y].evid.nunique(),"stations",h[h.y==y].sta.nunique(),h[h.y==y].sta.value_counts().to_dict())
for f in ("6795945_phase_REST_initial_all.dat","5747807_phase_GSC_initial_all.dat","6795945_phase_matchGSC_initial.dat"):
    C=collections.defaultdict(collections.Counter); E=collections.defaultdict(list); y=None
    for l in open(D+"littel_2023/"+f,errors="replace"):
        p=l.split()
        if not p: continue
        if p[0]=="#": y=int(p[1]); E[y].append(set())
        elif y: C[y][p[0].upper()]+=1; E[y][-1].add(p[0].upper())
    for y in (2010,2014): H=set(h[h.y==y].sta); s={k:v for k,v in C[y].items() if k in H}; print(f,y,"events",len(E[y]),"picks",sum(C[y].values()),"| at array stations or land stations shared:",sorted(s.items(),key=lambda a:-a[1])[:60],"| all names:",sorted(C[y])[:140])
