"""HTML tables for the paper page and the technical report, from experiments.csv and packages.csv. Links are made only for commits that GitHub has."""
import pandas as pd, re, subprocess, functools, html
T="/wd1/mdenolle_data/paper_plan/traceability_1219/"; R="/home/mdenolle/cascadia_obs_ensemble"; GH="https://github.com/Denolle-Lab/cascadia_obs_ensemble/"; DEC=GH+"blob/tomo/tiles/workflow/10_tomography/DECISIONS.md"; REP="https://denolle-lab.github.io/cascadia_obs_ensemble/shared/v4b-downstream/conclusion-db215/#exp-"
E=pd.read_csv(T+"experiments.csv",dtype=str).fillna("").set_index("id")
run=functools.lru_cache(None)(lambda *a: subprocess.run(["git","-C",R,*a],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL).stdout.decode().strip())
slug=lambda t: re.sub(r"[^\w\- ]","",t.lower()).replace(" ","-")
ANCH={re.match(r"D-B\d{3}",l).group(0):slug(l) for l in (x[4:].strip() for x in open("/home/mdenolle/wt_tomo_res/workflow/10_tomography/DECISIONS.md") if x.startswith("### D-B"))}
on=lambda c: bool(run("branch","-r","--contains",c,"--list","origin/*"))
def commit(c):
    c=c[:8]; return f'<a href="{GH}commit/{c}"><code>{c}</code></a>' if on(c) else f'<code>{c}</code>*'
def dec(s,n=99):
    d=list(dict.fromkeys(re.findall(r"D-B\d{3}",s)))[:n]; return ", ".join(f'<a href="{DEC}#{ANCH[x]}">{x}</a>' if x in ANCH else x for x in d)
def pr(s):
    o=[]
    for m in re.finditer(r"(PR|issue) #(\d+)(?![^;]*related)",s):
        t=f'<a href="{GH}{"pull" if m[1]=="PR" else "issues"}/{m[2]}">{m[1]} #{m[2]}</a>'
        if t not in o: o.append(t)
    return ", ".join(o)
def code(ids,extra=()):
    c=[]
    for i in ids: c+=re.findall(r"\b[0-9a-f]{8}\b",E.loc[i].git_commit)
    c=list(dict.fromkeys(list(c)+list(extra))); nog=any("not in git" in E.loc[i].on_github for i in ids)
    return ", ".join([commit(x) for x in c]+(["scripts on our server&dagger;"] if nog else [])) or "no code"
def rep(ids): return ", ".join(f'<a href="{REP}{i}">{i}</a>' for i in ids)
def cells(ids,extra=()):
    p=pr(";".join(E.loc[i].pr_or_issue for i in ids)); d=dec(";".join(E.loc[i].decision for i in ids)); return code(ids,extra),p or "none",d,rep(ids)
