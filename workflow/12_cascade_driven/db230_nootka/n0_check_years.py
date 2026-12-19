"""Which years are in the Hutchinson lists, and are the two lists of 2010 the same earthquakes? Counts only."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,"/wd1/mdenolle_data/paper_plan/nootka_1219/code"); from n1_match import hdd, D, C
y=lambda t: pd.to_datetime(t,unit="s").dt
h=pd.read_parquet(C+"cache_ref_hutchinson.parquet"); o=hdd(D+"hutchinson_2020_osf/Supplemental_Table_A2.txt"); a2=hdd(D+"hutchinson_2020_thesis/Appendix_Table_A2.txt"); a4=hdd(D+"hutchinson_2020_thesis/Appendix_Table_A4.txt")
for n,d in (("cache used for 'SeaJade II'",h),("OSF Table A2 (2023 paper)",o),("thesis A2",a2),("thesis A4",a4)):
    q=y(d.t); print(n,len(d),q.year.value_counts().sort_index().to_dict()); print("   ",{int(k):(str(g.min())[:16],str(g.max())[:16]) for k,g in pd.to_datetime(d.t,unit="s").groupby(q.year)})
s=np.sort(a2.t.values); x=h[y(h.t).year==2010]; j=np.clip(np.searchsorted(s,x.t.values),1,len(s)-1); print("2010 part of the 2023 list within 0.5 s of a thesis A2 event:",int((np.minimum(abs(s[j]-x.t.values),abs(s[j-1]-x.t.values))<.5).sum()),"of",len(x))
