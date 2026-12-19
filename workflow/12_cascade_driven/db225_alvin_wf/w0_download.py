"""Long-period data for the largest Alvin Canyon earthquakes: open broadband stations from EarthScope and NCEDC, 3 components, with responses."""
import sys, pickle, warnings; from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from obspy import UTCDateTime as U, Stream
from obspy.clients.fdsn import Client
warnings.filterwarnings("ignore")
O=Path("/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/wf/data")
# origin times and epicentres: ComCat. Events of this work (unpublished catalog) are read from a file that is not in git: key,time,lat,lon
EV={"2004-07-12":("2004-07-12T16:45:00.78",44.3338,-124.4888),"2004-08-19":("2004-08-19T06:06:03.63",44.6645,-124.3003),"2017-04-15":("2017-04-15T14:48:35.22",44.4357,-124.6193),
"2023-11-10":("2023-11-10T20:33:49.53",44.3915,-124.5833),"2018-07-11":("2018-07-11T12:09:45.72",44.6130,-124.3475)}
EV.update({r[0]:(r[1],float(r[2]),float(r[3])) for r in (l.strip().split(",") for l in open(O.parent/"events_this_catalog.csv")) if r[0]!="key"})
def one(a):
    k,dc=a; t,la,lo=EV[k]; t=U(t); c=Client(dc,timeout=120); R=400 if k.startswith("2004") else 300
    try: inv=c.get_stations(latitude=la,longitude=lo,maxradius=R/111.19,channel="BH?,HH?",starttime=t-60,endtime=t+60,level="response")
    except Exception as e: return k,dc,"no inventory",type(e).__name__
    st=Stream(); bad=0; rows=[]
    for n in inv:
        for s in n:
            ch={x.code[:2] for x in s}; b="BH" if "BH" in ch else "HH"; locs=sorted({x.location_code for x in s if x.code[:2]==b}); rows.append((n.code,s.code,locs[0] or "--",b+"?",t-400,t+400))
    for i in range(0,len(rows),20):
        try: st+=c.get_waveforms_bulk(rows[i:i+20])
        except Exception:
            for r in rows[i:i+20]:
                try: st+=c.get_waveforms(*r)
                except Exception: bad+=1
    pickle.dump((st,inv),open(O/f"{k}_{dc}.pkl","wb")); return k,dc,len(rows),len(st),bad
with ThreadPoolExecutor(4) as ex:
    for r in ex.map(one,[(k,d) for k in EV for d in ("IRIS","NCEDC")]): print(*r,flush=True)
