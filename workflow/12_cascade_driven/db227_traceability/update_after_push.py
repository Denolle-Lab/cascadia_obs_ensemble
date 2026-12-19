"""After the push of 2026-12-19: old commit ids of the rewritten branch become the new ones; on_github is asked from git, not typed. Run once (safe to repeat)."""
import pandas as pd, re, subprocess
T="/wd1/mdenolle_data/paper_plan/traceability_1219/"; R="/home/mdenolle/cascadia_obs_ensemble"; M=pd.read_csv(T+"commit_map_1219.csv",dtype=str).set_index("old").new.to_dict()
has=lambda c: bool(subprocess.run(["git","-C",R,"branch","-r","--contains",c,"--list","origin/*"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL).stdout.strip())
def sw(s):
    for o,n in M.items(): s=s.replace(o,n)
    return s
E=pd.read_csv(T+"experiments.csv",dtype=str,keep_default_na=False); P=pd.read_csv(T+"packages.csv",dtype=str,keep_default_na=False); ch=0
for D in (E,P):
    for c in D.columns:
        n=D[c].map(sw); ch+=int((n!=D[c]).sum()); D[c]=n
left=[]
for i,r in E.iterrows():
    h=re.findall(r"\b[0-9a-f]{8}\b",r.git_commit)
    if r.on_github.startswith(("no","partly")) and h and "not in git" not in r.on_github:
        ok=[has(x) for x in h]; E.at[i,"on_github"]="yes" if all(ok) else "no"
        if not all(ok): left.append((r.id,r.git_branch,[x for x,k in zip(h,ok) if not k]))
P=P.apply(lambda c:c.str.replace("(local only)","(on GitHub since 2026-12-19)",regex=False)); print("cells with a new id",ch); print(E.on_github.value_counts().to_dict()); print("still not on GitHub:",left); E.to_csv(T+"experiments.csv",index=False); P.to_csv(T+"packages.csv",index=False)
