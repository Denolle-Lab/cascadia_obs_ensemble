"""Which pull requests hold each cited commit, asked from GitHub; compared with the pr_or_issue column."""
import csv, re, json, subprocess
from concurrent.futures import ThreadPoolExecutor
T="/wd1/mdenolle_data/paper_plan/traceability_1219/"; R=list(csv.DictReader(open(T+"experiments.csv"))); G=lambda *a: subprocess.run(a,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
C=sorted({c for r in R for c in re.findall(r"\b[0-9a-f]{8}\b",r["git_commit"])})
def f(c):
    if not G("git","-C","/home/mdenolle/cascadia_obs_ensemble","branch","-r","--contains",c,"--list","origin/*").stdout.strip(): return c,None
    s=G("git","-C","/home/mdenolle/cascadia_obs_ensemble","rev-parse",c).stdout.decode().strip(); o=G("gh","api",f"repos/Denolle-Lab/cascadia_obs_ensemble/commits/{s}/pulls?per_page=100")
    if o.returncode: return c,"ERR "+o.stderr.decode()[:80]
    return c,[(p["number"],"merged" if p["merged_at"] else p["state"]) for p in json.loads(o.stdout.decode())]
with ThreadPoolExecutor(6) as x: P=dict(x.map(f,C))
json.dump(P,open(T+"commit_pulls.json","w"),indent=0); print("commits",len(C),"local only",sum(v is None for v in P.values()),"errors",[k for k,v in P.items() if isinstance(v,str)])
bad=0
for r in R:
    cs=re.findall(r"\b[0-9a-f]{8}\b",r["git_commit"]); gh={n for c in cs for n,_ in (P[c] if isinstance(P[c],list) else [])}
    q=[(int(m[0]),"related" in m[1]) for m in re.findall(r"PR #(\d+)((?: \([^)]*\))?)",r["pr_or_issue"])]; d={n for n,rel in q if not rel}
    if d-gh or (gh and not d&gh): bad+=1; print(r["id"],cs,"file:",r["pr_or_issue"],"| GitHub:",sorted(gh))
print("rows that differ",bad)
