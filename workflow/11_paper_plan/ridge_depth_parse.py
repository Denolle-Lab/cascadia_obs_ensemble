"""Parse NonLinLoc .hyp files (read only): hypocentre and phase lines of selected event IDs."""
import sys, re, pandas as pd, numpy as np
from pathlib import Path
def parse(files, ids):
    ev=[]; ph=[]
    for f in files:
        cur=None; inph=False
        for line in open(f):
            if line.startswith('NLLOC '):
                cur=None; inph=False; status=line.split('"')[3] if line.count('"')>=4 else ''
                m=re.search(r'_v4_(\d+)\.grid0',line)
                eid=int(m.group(1)) if m else -1
                if eid in ids: cur=dict(ID=eid,file=f,status=status)
            elif cur is None: continue
            elif line.startswith('GEOGRAPHIC'):
                t=line.split(); cur.update(lat=float(t[t.index('Lat')+1]),lon=float(t[t.index('Long')+1]),depth=float(t[t.index('Depth')+1]),ot_s=float(t[7]))
            elif line.startswith('QUALITY'):
                t=line.split(); cur.update(rms=float(t[t.index('RMS')+1]),nphs=int(t[t.index('Nphs')+1]),gap=float(t[t.index('Gap')+1]),dist=float(t[t.index('Dist')+1]))
            elif line.startswith('STATISTICS'):
                t=line.split(); cur.update(covzz=float(t[t.index('ZZ')+1]),len3=float(t[t.index('Len3')+1]))
            elif line.startswith('HYPOCENTER'):
                t=line.split(); cur.update(x_nll=float(t[t.index('x')+1]),y_nll=float(t[t.index('y')+1]),z_nll=float(t[t.index('z')+1]),ot_rel=float(t[t.index('OT')+1]))
            elif line.startswith('PHASE ID'): inph=True
            elif line.startswith('END_PHASE'): inph=False
            elif line.startswith('END_NLLOC'):
                ev.append(cur); cur=None
            elif inph:
                a,b=line.split('>')
                ta=a.split(); tb=b.split()
                ph.append(dict(ID=cur['ID'],file=f,sta=ta[0],pha=ta[4],sec=float(ta[8]),err=float(ta[10]),ttpred=float(tb[0]),res=float(tb[1]),w=float(tb[2]),sx=float(tb[3]),sy=float(tb[4]),sz=float(tb[5]),sdist=float(tb[6]),sazim=float(tb[7]),tcorr=float(tb[-2])))
    return pd.DataFrame(ev), pd.DataFrame(ph)
if __name__=='__main__':
    out=sys.argv[1]; idfile=sys.argv[2]; files=sys.argv[3:]
    ids=set(int(x) for x in open(idfile).read().split())
    e,p=parse(files,ids)
    e.to_parquet(out+'_ev.parquet'); p.to_parquet(out+'_ph.parquet')
    print(len(e),len(p))
