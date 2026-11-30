#!/usr/bin/env python3
"""Blanco bends gate (D-B118): verification-stage analyses. POST-HOC (after the real results and the three adversarial
verification lenses; RULES section 17 item 8). Nothing here changes the registered verdict.

Part A recomputes, from the committed bin table and null table only, the bin-level checks the lenses raised:
  null spread, label-free PASS ceiling, zone-block bootstrap, zone-weighted Delta, empirical power on the real M1
  field, local contrasts against neighbouring N bins, Delta after a label-free running mean, east-west structure,
  E1 exact permutation p and its collinearity with position, and the offset of the pre-registered power model.
Part B copies event-level numbers from the lens outputs in /wd1/.../blanco_bends/verify_{data,stats,novelty}/
  (frame and edge jitter, bootstrap seeds, clustering decomposition, GD location quality, OBS windows, family-level
  swarm fractions, window and EBD slices), with the source path and md5 of each file.
Output: data/paper_plan/ngeo_gates/blanco_bends/verification.json and verification_power.csv.
"""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ngeo_blanco_common as G  # noqa: E402

MIN_R, MIN_N = 7, 20                     # validity of a configuration (RULES 6)
VD, VS, VN = (G.BIG / "verify_data", G.BIG / "verify_stats", G.BIG / "verify_novelty")


def cs_p(stat_fn, lab0):
    """Observed value and one-sided upper / lower p of stat_fn over the valid circular-shift configurations."""
    vals, valid = [], []
    for cfg in G.configurations(lab0):
        vals.append(stat_fn(cfg))
        valid.append(((ELIG & (cfg == "R")).sum() >= MIN_R) and ((ELIG & (cfg == "N")).sum() >= MIN_N))
    vals, valid = np.array(vals, float), np.array(valid)
    v = vals[valid & np.isfinite(vals)]
    o = vals[0]
    return dict(obs=float(o), p_upper=float((v >= o - 1e-12).mean()), p_lower=float((v <= o + 1e-12).mean()),
                n_valid=int(len(v)))


def runs(lab):
    out, i = [], 0
    while i < len(lab):
        if lab[i] == "R":
            j = i
            while j + 1 < len(lab) and lab[j + 1] == "R":
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def zone_weighted(lab):
    zs = [M1[i:j + 1][ELIG[i:j + 1]].mean() for i, j in runs(lab) if ELIG[i:j + 1].any()]
    nn = ELIG & (lab == "N")
    return np.mean(zs) - M1[nn].mean() if zs and nn.any() else np.nan


def local(lab, W, per_zone=False):
    vals = []
    for i, j in runs(lab):
        if not ELIG[i:j + 1].any():
            continue
        lo, hi = C[i] - 2.5, C[j] + 2.5
        nn = (lab == "N") & ELIG & (((C < lo) & (C >= lo - W)) | ((C > hi) & (C <= hi + W)))
        if nn.any():
            vals.append(M1[i:j + 1][ELIG[i:j + 1]].mean() - M1[nn].mean())
    if per_zone:
        return vals
    return np.mean(vals) if vals else np.nan


def running_resid(W):
    t = np.array([M1[ELIG & (np.abs(C - c) <= W / 2)].mean() for c in C])
    return M1 - t, t


def md5s(paths):
    return {str(p): G.md5(p) for p in paths}


def main():
    global M1, ELIG, C
    b = pd.read_csv(G.OUT / "bins_primary.csv")
    r = json.load(open(G.OUT / "result.json"))
    A = r["option_a"]
    pinfo = json.load(open(G.OUT / "power_info.json"))
    pw = pd.read_csv(G.OUT / "power.csv")
    nl = pd.read_csv(G.OUT / "shift_null_primary.csv")
    e1 = pd.read_csv(G.OUT / "E1_strands.csv")
    M1, ELIG, C = b.M1.values.astype(float), b.eligible.astype(bool).values, b.centre.values.astype(float)
    lab0 = b.cls.values.astype(object)
    zone = b.zone.fillna("").values.astype(object)
    rng = np.random.default_rng(G.SEED)
    V = {}

    # 1. null spread and the observed statistic
    v = nl[nl.valid & nl.delta.notna()].delta.values
    V["null"] = dict(n_valid=int(len(v)), sd=float(v.std(ddof=1)), p05=float(np.percentile(v, 5)),
                     p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)), max=float(v.max()),
                     min=float(v.min()))
    d0 = G.delta(M1, ELIG, lab0)
    assert abs(d0[0] - A["delta"]) < 1e-3, "bin table (M1 to 4 decimals) and result.json disagree"

    # 2. label-free PASS ceiling: every swarm event sits in a family with n >= 5, so M1 <= that share per bin
    capR, capN = 100 * pinfo["capable_frac_mean_eligible_R"], 100 * pinfo["capable_frac_mean_eligible_N"]
    V["pass_ceiling"] = dict(capable_share_R_mean=capR, capable_share_N_mean=capN, delta_star=10.0,
                             N_mean_needed_for_delta_star=capR - 10.0, s0_pct=pinfo["s0_pct"],
                             observed_N_mean=A["mean_M1_N"], observed_R_mean=A["mean_M1_R"],
                             power_model_attainable=pinfo["max_attainable_delta_pp"])

    # 3. pre-registered power model at the null and its spread, against the real null
    p0 = pw[pw.delta_pp == 0]
    V["power_model"] = dict(mean_delta_at_0=[float(x) for x in p0.mean_delta_sim], sigma=[float(x) for x in p0.sigma],
                            sd_delta_at_0=[float(x) for x in p0.sd_delta_sim],
                            power_max_any_row=float(pw.power.max()), reject_rate_max=float(pw.reject_rate.max()),
                            tshuf_mean=A["tshuf_mean"])

    # 4. zone-block bootstrap: 3 R zones and the contiguous runs of eligible N bins are the resampling units
    blocks, cur, key0 = [], [], None
    for i in range(len(b)):
        if not ELIG[i] or lab0[i] == "X":
            if cur:
                blocks.append((key0, cur))
            cur, key0 = [], None
            continue
        key = zone[i] if lab0[i] == "R" else "N"
        if key0 is not None and key != key0:
            blocks.append((key0, cur))
            cur = []
        cur.append(i)
        key0 = key
    if cur:
        blocks.append((key0, cur))
    Rb = [x for k, x in blocks if k != "N"]
    Nb = [x for k, x in blocks if k == "N"]
    bs = np.empty(5000)
    for t in range(len(bs)):
        rr = np.concatenate([Rb[j] for j in rng.integers(0, len(Rb), len(Rb))])
        nn = np.concatenate([Nb[j] for j in rng.integers(0, len(Nb), len(Nb))])
        bs[t] = M1[rr].mean() - M1[nn].mean()
    V["zone_block_bootstrap"] = dict(R_blocks=[zone[x[0]] for x in Rb], R_block_bins=[len(x) for x in Rb],
                                     N_blocks=len(Nb), N_block_bins=[len(x) for x in Nb], draws=len(bs),
                                     lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                                     median=float(np.median(bs)), frac_ge_10=float((bs >= 10).mean()))
    V["prereg_bootstrap"] = dict(lo=A["boot2_lo"], hi=A["boot2_hi"], rho_adjacent=pinfo["rho_adjacent"])

    # 5. zone-weighted Delta and per-zone means
    V["zone_weighted"] = cs_p(zone_weighted, lab0)
    V["zone_means"] = {k: A["per_zone"][k]["mean_M1"] for k in ("GD", "CAS", "SUR", "EBD")}
    V["N_mean"] = A["mean_M1_N"]

    # 6. empirical power on the real field: the R/N/X pattern at each valid placement, +x pp on its eligible R bins
    cfg = G.configurations(lab0)
    valid = np.array([((ELIG & (c == "R")).sum() >= MIN_R) and ((ELIG & (c == "N")).sum() >= MIN_N) for c in cfg])
    VR = np.array([ELIG & (c == "R") for c in cfg], float)[valid]
    VNm = np.array([ELIG & (c == "N") for c in cfg], float)[valid]
    idx = np.where(valid)[0]
    rows = []
    for x in (0, 5, 10, 15, 20, 25, 30):
        hit, hit10, dd = [], [], []
        for jj, j in enumerate(idx):
            mm = M1.copy()
            rj = ELIG & (cfg[j] == "R")
            mm[rj] = np.minimum(mm[rj] + x, 100.0)
            mz = np.where(ELIG, mm, 0.0)
            dk = (VR @ mz) / VR.sum(1) - (VNm @ mz) / VNm.sum(1)
            p = np.mean(dk >= dk[jj] - 1e-12)
            hit.append(p <= 0.05 and dk[jj] > 0)
            hit10.append(p <= 0.05 and dk[jj] >= 10)
            dd.append(dk[jj])
        rows.append(dict(added_pp=x, placements=len(idx), power_p05=float(np.mean(hit)),
                         power_p05_and_D_ge10=float(np.mean(hit10)), mean_delta=float(np.mean(dd))))
    EP = pd.DataFrame(rows)
    EP.to_csv(G.OUT / "verification_power.csv", index=False, float_format="%.4f")
    V["empirical_power"] = EP.to_dict("records")

    # 7. local contrasts and Delta after a label-free running mean (post-hoc)
    V["local"] = {f"W{W}": cs_p(lambda L, W=W: local(L, W), lab0) for W in (15, 20, 30)}
    V["local_per_zone_W20"] = dict(zip(["GD", "CAS", "SUR"], local(lab0, 20, per_zone=True)))
    det = {}
    for W in (30, 50, 80):
        res, _ = running_resid(W)
        det[f"W{W}"] = cs_p(lambda L, res=res: res[(L == "R") & ELIG].mean() - res[(L == "N") & ELIG].mean(), lab0)
    V["detrended"] = det
    _, tr50 = running_resid(50)
    pd.DataFrame(dict(centre=C, M1=M1, eligible=ELIG, cls=lab0, running_mean_50km=tr50)).to_csv(
        G.OUT / "verification_trend.csv", index=False, float_format="%.4f")

    # 8. east-west structure (s increases westward from the Gorda Ridge corner)
    ew = {}
    for lo, hi in ((0, 90), (90, 180), (180, 255), (255, 352)):
        m = ELIG & (C >= lo) & (C < hi)
        ew[f"{lo}-{hi}"] = dict(mean_M1=float(M1[m].mean()), bins=int(m.sum()), events=int(b.n[m].sum()),
                                swarm=int(b.n_swarm[m].sum()))
    m = ELIG & (lab0 != "X")
    rho, p_iid = spearmanr(C[m], M1[m])
    V["east_west"] = dict(ranges=ew, spearman_s_M1=float(rho), p_iid=float(p_iid), bins=int(m.sum()))

    # 9. E1: exact permutation p of Spearman rho(opening, M1) over the 5! orderings; collinearity with position
    e1 = e1.assign(s_mid=(e1.s_lo + e1.s_hi) / 2)
    r_obs = spearmanr(e1.opening, e1.M1)[0]
    perm = np.array([spearmanr(e1.opening.values, np.array(q))[0] for q in itertools.permutations(e1.M1.values)])
    V["E1"] = dict(rho=float(r_obs), p_one=float((perm >= r_obs - 1e-12).mean()),
                   p_two=float((np.abs(perm) >= abs(r_obs) - 1e-12).mean()), n_perm=int(len(perm)),
                   rho_opening_vs_s_westward=float(spearmanr(e1.opening, e1.s_mid)[0]),
                   rho_M1_vs_s_westward=float(spearmanr(e1.M1, e1.s_mid)[0]),
                   az_dev_min=float(e1.az_dev_deg.min()), az_dev_max=float(e1.az_dev_deg.max()),
                   strands_east_to_west={n_: float(m_) for n_, m_ in e1.sort_values("s_mid")[["Name", "M1"]].values})

    # Part B: lens outputs (event level), copied with source and md5
    s1 = json.load(open(VD / "verify_summary.json"))
    s2 = json.load(open(VD / "verify_summary2.json"))
    log5 = (VD / "verify_blanco5.log").read_text()
    seeds = [tuple(map(float, x)) for x in re.findall(r"two-level seed \S+ \[\s*(-?[\d.]+)\s+(-?[\d.]+)\]", log5)]
    V["frame_jitter"] = dict(great_circle=s1["shift_primary_greatcircle_s"],
                             events_changing_bin=s1.get("events_changing_bin_gc_vs_aeqd"),
                             gc_minus_aeqd_km=s1.get("s_gc_minus_s_aeqd_range_km"),
                             shifts={k: v_ for k, v_ in s2["frame_shift_sensitivity"].items()})
    V["boot2_seeds"] = dict(lo=[a for a, _ in seeds], hi=[h for _, h in seeds])
    dec = pd.read_csv(VS / "v2_summary.csv", index_col=0)["value"]
    V["decomposition"] = {k.split(".", 1)[1]: float(dec[k]) for k in dec.index if k.startswith("decomposition.")}
    V["zone_profile"] = pd.read_csv(VS / "v2_zone_profile.csv").to_dict("records")
    V["zone_window"] = pd.read_csv(VS / "v2_zone_window.csv").to_dict("records")
    V["gd_location_quality"] = pd.read_csv(VS / "v3_gd_location_quality.csv").to_dict("records")
    V["family_zone"] = pd.read_csv(VS / "v2_family_zone.csv").to_dict("records")
    V["window_slices"] = pd.read_csv(VS / "v3_window_shift.csv").to_dict("records")
    V["lens_empirical_power"] = pd.read_csv(VS / "v2_empirical_power.csv").to_dict("records")
    V["lens_local"] = json.load(open(VN / "vn_local_contrast.json"))
    V["sources"] = md5s([VD / "verify_summary.json", VD / "verify_summary2.json", VD / "verify_blanco5.log",
                         VS / "v2_summary.csv", VS / "v2_zone_profile.csv", VS / "v2_zone_window.csv",
                         VS / "v3_gd_location_quality.csv", VS / "v2_family_zone.csv", VS / "v3_window_shift.csv",
                         VS / "v2_empirical_power.csv", VN / "vn_local_contrast.json",
                         G.OUT / "bins_primary.csv", G.OUT / "shift_null_primary.csv", G.OUT / "result.json"])

    # cross-checks of this stage's own recomputation against the lens values (report states agreement)
    ln = V["lens_local"]
    V["agreement"] = dict(
        zone_weighted=abs(V["zone_weighted"]["obs"] - ln["zone_weighted"]["obs"]) < 1e-2,
        local_W20=abs(V["local"]["W20"]["obs"] - ln["local_W20"]["obs"]) < 1e-2,
        detrend_W50=abs(V["detrended"]["W50"]["obs"] - ln["detrend_W50"]["obs"]) < 1e-2,
        empirical_power_10=abs(EP.set_index("added_pp").loc[10, "power_p05"] -
                               pd.DataFrame(V["lens_empirical_power"]).set_index("added_pp").loc[10, "power"]) < 1e-3,
        zone_block_lo_hi_lens=[float(pd.read_csv(VS / "v2_summary.csv", index_col=0)["value"][k])
                               for k in ("zone_block_bootstrap.lo", "zone_block_bootstrap.hi")])
    json.dump(V, open(G.OUT / "verification.json", "w"), indent=1, default=float)
    print(json.dumps({k: V[k] for k in ("null", "pass_ceiling", "zone_block_bootstrap", "zone_weighted", "local",
                                        "detrended", "east_west", "E1", "agreement")}, indent=1, default=float))
    print(EP.to_string())


if __name__ == "__main__":
    main()
