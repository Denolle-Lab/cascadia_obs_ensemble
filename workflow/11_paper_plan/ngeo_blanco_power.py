#!/usr/bin/env python3
"""Blanco bends gate (D-B118): power of the primary test (RULES.md section 7). LABEL-FREE.

Reads family membership (event_id, family_id of events_zbz_v61.csv.gz; family_id, n of families_zbz_v61.csv), the
primary event set and its bins, s0 = BL pct_swarm of regions_zbz.csv, and the along-strike differences to Zhou et al.
(2024). It never reads cls, family_type or type. Simulated swarm labels: each swarm-capable family (n >= 5) is a swarm
with probability expit(logit(p_class) + b_bin), b = AR(1) along strike (15 km correlation length, SD sigma); event
positions jittered by the empirical s differences; Delta and its circular-shift p as in the primary test.
Writes data/paper_plan/ngeo_gates/blanco_bends/power.csv, power_info.json and (for the synthetic-label tests of the
analysis code) /wd1/.../blanco_bends/power/synthetic_labels.parquet.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ngeo_blanco_common as G  # noqa: E402

NDRAW = 1000
DELTAS = [0.0, 5.0, 10.0, 15.0, 20.0]
SIGMAS = [0.0, 0.5, 1.0]
RHO = float(np.exp(-5.0 / 15.0))
MIN_R, MIN_N = 7, 20


def membership():
    e = G.event_window("v61")                                   # labels=False: ID, in_analysis only
    z = pd.read_csv(G.CATS["v61"]["clu"] / "events_zbz_v61.csv.gz", usecols=["event_id", "family_id"])
    z = z.rename(columns={"event_id": "ID"})
    f = pd.read_csv(G.CATS["v61"]["clu"] / "families_zbz_v61.csv", usecols=["family_id", "n"])
    P = e[e.primary][["ID", "s", "bin"]].merge(z, on="ID", how="left")
    P["family_id"] = P.family_id.fillna(-1).astype(int)
    P = P.merge(f, on="family_id", how="left")
    P["capable"] = (P.family_id > 0) & (P.n >= 5)
    return P.reset_index(drop=True)


def majority_bin(P):
    g = P[P.family_id > 0].groupby(["family_id", "bin"]).size().reset_index(name="k")
    g = g.sort_values(["family_id", "k", "bin"], ascending=[True, False, True])
    return g.drop_duplicates("family_id").set_index("family_id").bin


def main():
    out = G.OUT
    big = G.BIG / "power"
    big.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(G.SEED)
    reg = pd.read_csv(G.CATS["v61"]["clu"] / "regions_zbz.csv").set_index("region")
    s0 = float(reg.loc["BL", "pct_swarm"])
    P = membership()
    lab = G.class_vector("primary")
    nb = len(lab)
    n_obs = np.bincount(P.bin.values, minlength=nb)
    elig = n_obs >= G.NMIN
    mb = majority_bin(P)
    fams = np.array(sorted(P.loc[P.capable, "family_id"].unique()))
    fam_bin = mb.reindex(fams).values.astype(int)
    fam_cls = lab[fam_bin]
    fam_isR = fam_cls == "R"
    fidx = pd.Series(np.arange(len(fams)), index=fams)
    ev_f = np.where(P.capable.values, fidx.reindex(P.family_id.values).fillna(-1).values, -1).astype(int)
    # linear system for (p_R, p_N) without random effects or jitter
    cap = ev_f >= 0
    evR = np.zeros(len(P), bool)
    evR[cap] = fam_isR[ev_f[cap]]
    A_R, A_N, Ntot = int((cap & evR).sum()), int((cap & ~evR).sum()), len(P)
    aR = np.bincount(P.bin.values, weights=(cap & evR).astype(float), minlength=nb) / np.maximum(n_obs, 1)
    aN = np.bincount(P.bin.values, weights=(cap & ~evR).astype(float), minlength=nb) / np.maximum(n_obs, 1)
    rE, nE = elig & (lab == "R"), elig & (lab == "N")
    M = np.array([[A_R / Ntot, A_N / Ntot],
                  [100 * (aR[rE].mean() - aR[nE].mean()), 100 * (aN[rE].mean() - aN[nE].mean())]])
    # circular-shift configurations (fixed eligibility)
    cfgs = G.configurations(lab)
    WR = np.array([(c == "R") & elig for c in cfgs], float)
    WN = np.array([(c == "N") & elig for c in cfgs], float)
    valid = (WR.sum(1) >= MIN_R) & (WN.sum(1) >= MIN_N)
    WR, WN = WR[valid], WN[valid]                                   # row 0 = observed (valid at commit)
    ds = pd.read_csv(G.BIG / "prereg" / "loccheck_zhou2024_pairs.csv").ds.values
    info = dict(s0_pct=s0, s0_source="regions_zbz.csv BL pct_swarm", n_primary=Ntot, n_capable_events=int(cap.sum()),
                n_capable_families=len(fams), A_R=A_R, A_N=A_N, n_valid_configs=int(valid.sum()),
                eligible_R=int(rE.sum()), eligible_N=int(nE.sum()), rho_adjacent=RHO, n_draws=NDRAW,
                jitter_n=len(ds), seed=G.SEED)
    rows = []
    synth = []
    for delta in DELTAS:
        pR, pN = np.linalg.solve(M, [s0 / 100.0, delta])
        clipped = not (0 <= pR <= 1 and 0 <= pN <= 1)
        if clipped:                       # RULES 7: largest attainable delta: p_R at its bound, p_N from s0
            pR = 1.0 if pR > 1 else 0.0
            pN = float(np.clip((s0 / 100.0 - A_R / Ntot * pR) / (A_N / Ntot), 0, 1))
        att = float(M[1] @ np.array([pR, pN]))
        info.setdefault("solution", {})[str(delta)] = dict(p_R=float(pR), p_N=float(pN), delta_attained=att,
                                                           clipped=bool(clipped))
        pR_, pN_ = float(np.clip(pR, 1e-6, 1 - 1e-6)), float(np.clip(pN, 1e-6, 1 - 1e-6))
        for sig in SIGMAS:
            D = np.empty(NDRAW)
            pv = np.empty(NDRAW)
            for k in range(NDRAW):
                b = np.empty(nb)
                b[0] = rng.normal(0, sig) if sig > 0 else 0.0
                for j in range(1, nb):
                    b[j] = RHO * b[j - 1] + (np.sqrt(1 - RHO ** 2) * rng.normal(0, sig) if sig > 0 else 0.0)
                lp = np.where(fam_isR, np.log(pR_ / (1 - pR_)), np.log(pN_ / (1 - pN_))) + b[fam_bin]
                sw_f = rng.random(len(fams)) < 1 / (1 + np.exp(-lp))
                ind = np.zeros(len(P))
                ind[cap] = sw_f[ev_f[cap]]
                sj = P.s.values + rng.choice(ds, len(P))
                bj = G.bin_of(np.clip(sj, 0, G.L))
                nn = np.bincount(bj, minlength=nb).astype(float)
                m1 = 100 * np.bincount(bj, weights=ind, minlength=nb) / np.where(nn > 0, nn, np.nan)
                ok = np.isfinite(m1)
                m1z = np.where(ok, m1, 0.0)
                wr, wn = WR * ok, WN * ok
                dk = (wr @ m1z) / wr.sum(1) - (wn @ m1z) / wn.sum(1)
                D[k] = dk[0]
                pv[k] = np.mean(dk >= dk[0] - 1e-12)
                if sig == 0.5 and k < 3:
                    synth.append(pd.DataFrame(dict(delta=delta, draw=k, ID=P.ID.values,
                                                   cls_synth=np.where(ind > 0, "swarm", "not_swarm"))))
            rows.append(dict(delta_pp=delta, delta_attained_pp=att, sigma=sig, p_R=pR, p_N=pN,
                             solution_clipped=clipped, n_draws=NDRAW,
                             mean_delta_sim=D.mean(), sd_delta_sim=D.std(), median_p=np.median(pv),
                             power=np.mean((pv <= 0.05) & (D > 0)), power_ge10=np.mean((pv <= 0.05) & (D >= 10)),
                             reject_rate=np.mean(pv <= 0.05)))
            print(rows[-1], flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(out / "power.csv", index=False, float_format="%.4f")
    POW = float(T[T.delta_pp == 10.0].power.min())
    att10 = info["solution"]["10.0"]["delta_attained"]
    info["POW_min_over_sigma_at_10pp"] = POW
    info["delta_star_attainable"] = bool(att10 >= 10.0 - 1e-9)
    info["FAIL_reachable"] = bool(POW >= 0.80 and info["delta_star_attainable"])
    # label-free diagnostics: share of primary events in swarm-capable families (n >= 5), mean over eligible bins
    cf = np.bincount(P.bin.values, weights=cap.astype(float), minlength=nb) / np.maximum(n_obs, 1)
    info["capable_frac_mean_eligible_R"] = float(cf[rE].mean())
    info["capable_frac_mean_eligible_N"] = float(cf[nE].mean())
    info["max_attainable_delta_pp"] = float(M[1] @ np.array([1.0, np.clip((s0 / 100.0 - A_R / Ntot) / (A_N / Ntot), 0, 1)]))
    json.dump(info, open(out / "power_info.json", "w"), indent=1)
    pd.concat(synth, ignore_index=True).to_parquet(big / "synthetic_labels.parquet", index=False)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
