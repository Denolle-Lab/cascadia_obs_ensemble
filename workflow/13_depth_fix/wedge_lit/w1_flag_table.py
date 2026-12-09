"""W1 revision (PRIVATE run folder). Adds the column `w1_use_flag` to W/wedge_literature.csv after w1_build_table.py and
w1_sdelay.py have run (order: w1_logstats, w1_build_table, w1_sdelay, w1_flag_table, w1_secondary, w1_priors).

- Stone 2018 zone models: how many margin stations W1 gave each zone, and how many of those lie where Stone left events
  out of verification and location (Nootka/Vancouver Island north of 48.5 N; Mendocino region south of 41 N; Stone et
  al. 2018, JGR 123, doi 10.1002/2017JB014966, pdf p. 3, printed p. 643, Sec. 2). Found by verifier B (W/verify_B).
- SeaJade start model rows: OSF C1/C2 tables are grid nodes, read linearly between nodes (verifier A, W/verify_A).
Idempotent: the column is rewritten each run."""
import pandas as pd

W = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/W"
L = pd.read_csv(f"{W}/wedge_literature.csv", dtype=str, keep_default_na=False)
O = pd.read_csv(f"{W}/s_delay_by_station.csv", keep_default_na=False)
M = O[O.setting.str.startswith("margin")]
flag = []
for k in L.paper_key:
    if k.startswith("stone2018_"):
        g = M[M.stone_zone == k]
        if len(g) == 0:
            flag.append("zone model not used by W1 at any margin station")
            continue
        n_n = int((g.stone_domain_flag.str.contains("north of 48.5")).sum())
        n_s = int((g.stone_domain_flag.str.contains("south of 41")).sum())
        txt = f"W1 used this zone at {len(g)} margin stations"
        if n_n + n_s:
            txt += (f"; {n_n + n_s} of them lie outside Stone's location domain ({n_n} north of 48.5 N, {n_s} south of 41 N;"
                    " Stone 2018 pdf p. 3, printed p. 643): BORROWED outside the area the model was applied to")
        flag.append(txt)
    elif k == "hutchinson2023_seajade_start":
        flag.append("grid node (OSF C1/C2): interpolate linearly between nodes, not as a step layer (W1 revision after verify_A)")
    else:
        flag.append("")
L["w1_use_flag"] = flag
L.to_csv(f"{W}/wedge_literature.csv", index=False)
print(L[L.w1_use_flag != ""].groupby("paper_key").w1_use_flag.first().to_string())
