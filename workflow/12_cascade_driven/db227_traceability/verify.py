"""Independent check of experiments.csv: commits, GitHub reach, code paths at the commit, reports, decisions, ledger ids."""
import pandas as pd, subprocess, os, re, json, functools
T="/wd1/mdenolle_data/paper_plan/traceability_1219/"; R="/home/mdenolle/cascadia_obs_ensemble"; D="/wd1/mdenolle_data/paper_plan/distill/"
git=functools.lru_cache(None)(lambda *a: subprocess.run(["git","-C",R,*a],capture_output=True,text=True))
e=pd.read_csv(T+"experiments.csv",dtype=str).fillna(""); bad=[]
dec=set(re.findall(r"^#+ .*?(D-B\d{3})",open("/home/mdenolle/wt_tomo_res/workflow/10_tomography/DECISIONS.md").read(),re.M))
led=set(re.findall(r"\b(?:EL|EXP)-\d{3}\b",open(D+"consolidate/ledger.jsonl").read()+open(D+"runs/cascadia/experiment_ledger.jsonl").read())); n=dict(commit=0,code=0,report=0,dec=0,led=0)
sp=lambda s:[x.strip() for x in re.split(r"[;]",s) if x.strip()]
for r in e.itertuples():
    cs=re.findall(r"\b[0-9a-f]{8,40}\b",r.git_commit); on=[]
    for c in cs:
        n["commit"]+=1
        if git("cat-file","-e",c+"^{commit}").returncode: bad.append((r.id,"no commit",c)); continue
        on.append(bool(git("branch","-r","--contains",c,"--list","origin/*").stdout.strip()))
    if on and r.on_github in("yes","no") and (all(on) if r.on_github=="yes" else not any(on)) is False: bad.append((r.id,"on_github says "+r.on_github,list(zip(cs,on))))
    for p in sp(r.code_path):
        n["code"]+=1; q=p.split(" ")[0]
        ok=any(not git("cat-file","-e",f"{c}:{q.rstrip('/')}").returncode for c in cs) or os.path.exists(q) or os.path.exists("/wd1/mdenolle_data/"+q) or os.path.exists("/wd1/mdenolle_data/paper_plan/"+q)
        if not ok: bad.append((r.id,"code path",p))
    for p in sp(r.report_path):
        n["report"]+=1; q=p.split(" ")[0].split("#")[0]
        ok=os.path.exists(q) or os.path.exists("/wd1/mdenolle_data/"+q) or os.path.exists("/wd1/mdenolle_data/paper_plan/"+q) or any(not git("cat-file","-e",f"{c}:{q}").returncode for c in cs+["origin/main","origin/tomo/tiles"])
        if not ok: bad.append((r.id,"report",p))
    for d in re.findall(r"D-B\d{3}",r.decision):
        n["dec"]+=1
        if d not in dec: bad.append((r.id,"decision",d))
    for l in re.findall(r"\b(?:EL|EXP)-\d{3}\b",r.ledger_ids):
        n["led"]+=1
        if l not in led: bad.append((r.id,"ledger",l))
print(n,"problems",len(bad)); [print(b) for b in bad[:40]]
print(pd.crosstab(e.topic,e.verdict)); print(e.in_paper.str.split(" ").str[0].value_counts().to_dict())
print(e[e.verdict.isin(["failed","stopped"])][["id","topic","what_was_run","result_number"]].assign(what_was_run=lambda d:d.what_was_run.str[:95],result_number=lambda d:d.result_number.str[:110]).to_string())
