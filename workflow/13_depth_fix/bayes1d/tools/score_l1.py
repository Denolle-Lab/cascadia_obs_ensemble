"""Stage L1 scorer: the paired truth-start against random-start rule of RULES_l1.md, the cost table, one figure.

  python tools/score_l1.py --chains <dir of <arm>_r<r>_run<a|b>/> --arms A0:3,C2:1 --out <results dir> \
      [--truth <truth.json>] [--rules <RULES_l1.md>] [--label L1] [--calibration]

Per arm (4 ladders: truth start runs a and b, random start runs a and b; T = 1 draws of the sampling phase):
  D  event depth: per event the median depth of each ladder; location error s_e = half the central 68 % range of the
     4 ladders pooled; L = median of s_e. Offset per event = (mean of the 2 random-start medians) - (mean of the 2
     truth-start medians); collective offset = median over events. Same-start scatter N = max(|median_e(Ta - Tb)|,
     |median_e(Ra - Rb)|) / sqrt(2). Events moved by more than their location error: n_far = #(|offset_e| > s_e).
  V  vertical S time 0-10 km below the station surface.
  CS, CP  vertical S and P times over 2-12 km below the station surface (the column at the event depths).
  F  fit: the median over the sampling phase of the mean log-likelihood of the coldest quarter of the levels.
For V, CS, CP, F the same quantities: offset (random minus truth, means of 2 ladders), half-width s (pooled 68 %),
same-start scatter N, and the 4 between-start pair offsets.
Reading per quantity (RULES_l1.md section 3): "same" if |offset| <= 0.5 s (D: and n_far <= 5); else "start memory" if
|offset| > N and the 4 between-start pair offsets share its sign; else "shared spread" (read as posterior width).
Arm verdict: "start memory stays" if any quantity reads "start memory" or any ladder is incomplete; else
"no start memory".
--calibration reads the B2a stage 1 chains (20-level ladders, the same folder layout) as the rule's positive (C2) and
negative (C1) controls and writes tables/calibration_stage1.csv; it writes no verdict for L1.
Private: synthetic on the geometry of an unpublished pick set; outputs stay in the private run folder.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
from analyze import vertical_time  # noqa: E402
from bayes1d.diagnostics import ess, rhat  # noqa: E402

TOL_FRAC = 0.5          # |offset| <= TOL_FRAC x posterior half-width (68 %): "same"
N_FAR_MAX = 5           # events whose offset exceeds their own location error
STARTS = ("truth", "random")
RUNS = ("a", "b")


def halfwidth(x, axis=None):
    p16, p84 = np.percentile(x, [16, 84], axis=axis)
    return 0.5 * (p84 - p16)


def vtime_between(prof, grid, z0, z1):
    m = (grid >= z0 - 1e-9) & (grid < z1 - 1e-9)
    dz = np.diff(grid)[0]
    return (dz / prof[..., m]).sum(-1)


def load_arm(chains, arm, r):
    """Returns {(start, run): dict} for the 4 ladders, or the list of missing ones."""
    out, missing = {}, []
    for run in RUNS:
        for ci, start in enumerate(STARTS):
            stem = Path(chains) / f"{arm}_r{r}_run{run}" / f"chain_{ci}"
            if not (Path(str(stem) + ".DONE").exists() and Path(str(stem) + ".npz").exists()):
                missing.append(f"{arm}_r{r}_run{run}/chain_{ci}")
                continue
            z = np.load(str(stem) + ".npz")
            man = json.loads(Path(str(stem) + ".manifest.json").read_text())
            grid = z["depth_grid"]
            sw = z["trace__sweep"]
            n_pre = int(man["warm"]) + int(man["burn"])
            llv = z["trace__ll_levels"][sw > n_pre]
            nt = llv.shape[1]
            nq = max(1, nt // 4)
            out[(start, run)] = dict(
                stem=str(stem), man=man, hz=z["hz"], ll=z["ll"],
                V=vertical_time(z["vs_prof"], grid),
                CS=vtime_between(z["vs_prof"], grid, 2.0, 12.0),
                CP=vtime_between(z["vp_prof"], grid, 2.0, 12.0),
                F=llv[:, :nq].mean(1), ll_levels=llv, n_temps=nt, n_cold=nq,
                swap=z["swap__accepted"] / np.maximum(z["swap__proposed"], 1),
                round_trips=int(z["round_trips__total"]) if "round_trips__total" in z.files else None)
    return out, missing


def scalar_stat(x, name):
    """x[(start, run)] = 1-d draws. Offset, half-width, same-start scatter, pair offsets, reading."""
    m = {k: float(np.median(v)) for k, v in x.items()}
    pooled = np.concatenate([x[k] for k in sorted(x)])
    s = float(np.median([halfwidth(v) for v in x.values()]))          # within-ladder width (median of the 4)
    s_pool = float(halfwidth(pooled))
    off = 0.5 * (m[("random", "a")] + m[("random", "b")]) - 0.5 * (m[("truth", "a")] + m[("truth", "b")])
    wt, wr = m[("truth", "a")] - m[("truth", "b")], m[("random", "a")] - m[("random", "b")]
    nsc = max(abs(wt), abs(wr)) / np.sqrt(2)
    pairs = [m[("random", ra)] - m[("truth", ta)] for ra in RUNS for ta in RUNS]
    return dict(quantity=name, offset=off, halfwidth=s, halfwidth_pooled=s_pool, ratio=abs(off) / s if s > 0 else np.inf,
                same_scatter=nsc,
                same_T=wt, same_R=wr, pair_offsets=" ".join(f"{p:+.4f}" for p in pairs),
                pairs_same_sign=bool(np.all(np.sign(pairs) == np.sign(off)) and off != 0),
                med_Ta=m[("truth", "a")], med_Tb=m[("truth", "b")], med_Ra=m[("random", "a")],
                med_Rb=m[("random", "b")], n_far=None, n_far_same=None)


def depth_stat(L4):
    hz = {k: v["hz"] for k, v in L4.items()}
    med = {k: np.median(v, 0) for k, v in hz.items()}                 # per event
    pooled = np.concatenate([hz[k] for k in sorted(hz)], 0)
    s_e = np.median(np.stack([halfwidth(v, 0) for v in hz.values()]), 0)     # within-ladder width per event
    s_pool_e = halfwidth(pooled, 0)
    off_e = 0.5 * (med[("random", "a")] + med[("random", "b")]) - 0.5 * (med[("truth", "a")] + med[("truth", "b")])
    wt_e, wr_e = med[("truth", "a")] - med[("truth", "b")], med[("random", "a")] - med[("random", "b")]
    off, wt, wr = float(np.median(off_e)), float(np.median(wt_e)), float(np.median(wr_e))
    nsc = max(abs(wt), abs(wr)) / np.sqrt(2)
    pairs = [float(np.median(med[("random", ra)] - med[("truth", ta)])) for ra in RUNS for ta in RUNS]
    L = float(np.median(s_e))
    n_far = int(np.sum(np.abs(off_e) > s_e))
    n_far_same = int(max(np.sum(np.abs(wt_e) / np.sqrt(2) > s_e), np.sum(np.abs(wr_e) / np.sqrt(2) > s_e)))
    st = dict(quantity="D", offset=off, halfwidth=L, halfwidth_pooled=float(np.median(s_pool_e)), ratio=abs(off) / L,
              same_scatter=nsc, same_T=wt, same_R=wr,
              pair_offsets=" ".join(f"{p:+.4f}" for p in pairs),
              pairs_same_sign=bool(np.all(np.sign(pairs) == np.sign(off)) and off != 0),
              med_Ta=float(np.median(med[("truth", "a")])), med_Tb=float(np.median(med[("truth", "b")])),
              med_Ra=float(np.median(med[("random", "a")])), med_Rb=float(np.median(med[("random", "b")])),
              n_far=n_far, n_far_same=n_far_same)
    ev = pd.DataFrame(dict(event=np.arange(off_e.size), offset_km=off_e, loc_err_km=s_e, loc_err_pooled_km=s_pool_e,
                           same_T_km=wt_e,
                           same_R_km=wr_e, far=np.abs(off_e) > s_e,
                           **{f"med_{k[0][0].upper()}{k[1]}_km": med[k] for k in sorted(med)}))
    return st, ev


def reading(st):
    """RULES_l1.md section 3."""
    big = st["ratio"] > TOL_FRAC
    far = st["n_far"] is not None and st["n_far"] > N_FAR_MAX
    if not big and not far:
        return "same"
    if big and st["pairs_same_sign"]:
        return "start memory"
    if far and st["n_far"] > st["n_far_same"]:
        return "start memory"
    return "shared spread"


def arm_stats(L4, held=()):
    rows = []
    st, ev = depth_stat(L4)
    rows.append(st)
    for q in ("V", "CS", "CP", "F"):
        if q in held:
            continue
        rows.append(scalar_stat({k: v[q] for k, v in L4.items()}, q))
    for r in rows:
        r["reading"] = reading(r)
    return rows, ev


def rhat_pairs(L4):
    """Depth R-hat > 1.10 counts on between-start and same-start chain pairs (VB2a-A N1b; reported, no verdict)."""
    out = {}
    pairs = {"between": [(("truth", ta), ("random", ra)) for ta in RUNS for ra in RUNS],
             "same": [(("truth", "a"), ("truth", "b")), (("random", "a"), ("random", "b"))]}
    for kind, pl in pairs.items():
        n_gt, n = 0, 0
        for p, q in pl:
            x, y = L4[p]["hz"], L4[q]["hz"]
            for e in range(x.shape[1]):
                n_gt += int(rhat(np.stack([x[:, e], y[:, e]])) > 1.10)
                n += 1
        out[kind] = (n_gt, n)
    return out


def ess_table(L4):
    rows = []
    for k, v in sorted(L4.items()):
        ed = np.array([ess(v["hz"][None, :, e]) for e in range(v["hz"].shape[1])])
        rows.append(dict(ladder=f"{k[0]}_{k[1]}", draws=v["hz"].shape[0], ess_depth_min=float(np.nanmin(ed)),
                         ess_depth_median=float(np.nanmedian(ed)), ess_V=ess(v["V"][None]), ess_CS=ess(v["CS"][None]),
                         ess_F=ess(v["F"][None]), ess_ll=ess(v["ll"][None])))
    return rows


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def figure(path, arms_L4, truth, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tz = np.array(truth["ev_z"], float) if truth else None
    fig, axes = plt.subplots(2, len(arms_L4), figsize=(5.2 * len(arms_L4), 7.0), squeeze=False)
    cols = {("truth", "a"): "#1f5fa8", ("truth", "b"): "#6fa8dc", ("random", "a"): "#c2571a", ("random", "b"): "#f0a35e"}
    for c, (name, L4) in enumerate(arms_L4.items()):
        ax = axes[0, c]
        for k in sorted(L4):
            hz = L4[k]["hz"]
            ref = tz if tz is not None else np.median(np.concatenate([L4[q]["hz"] for q in L4], 0), 0)
            coll = np.median(hz - ref[None, :], 1)
            ax.hist(coll, bins=40, histtype="step", lw=1.6, color=cols[k], density=True,
                    label=f"{k[0]} start, ladder {k[1]}")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("median over events of (depth draw - true depth), km" if tz is not None else
                      "median over events of (depth draw - pooled median), km")
        ax.set_ylabel("density (T = 1 draws)")
        ax.set_title(f"{name}: collective depth offset by start")
        ax.legend(fontsize=7, frameon=False)
        ax = axes[1, c]
        st, ev = depth_stat(L4)
        o = np.argsort(ev["med_Ta_km"].values)
        x = np.arange(o.size)
        ax.fill_between(x, -ev["loc_err_km"].values[o], ev["loc_err_km"].values[o], color="0.85",
                        label="location error s_e (median within-ladder 68 % half-width)")
        ax.plot(x, ev["offset_km"].values[o], "o", ms=3.5, color="#c2571a", label="random minus truth start")
        ax.plot(x, ev["same_T_km"].values[o] / np.sqrt(2), "_", ms=6, color="#1f5fa8",
                label="truth a minus truth b, / sqrt 2")
        ax.plot(x, ev["same_R_km"].values[o] / np.sqrt(2), "_", ms=6, color="#f0a35e",
                label="random a minus random b, / sqrt 2")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("event (sorted by truth-start median depth)")
        ax.set_ylabel("median depth offset (km)")
        ax.set_title(f"{name}: per-event offsets; n_far {st['n_far']} of {o.size}")
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle(f"{label}: depth posterior by start (DRAFT/TEST RUN, synthetic syn50; private geometry)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def cost_rows(L4, arm, r):
    rows = []
    for k, v in sorted(L4.items()):
        man = v["man"]
        tm = man["timing"]
        cpu = tm.get("cpu_s_process")
        nt, sweeps = int(tm["n_temps"]), int(tm["sweeps"])
        rows.append(dict(arm=arm, realisation=r, start=k[0], run=k[1], levels=nt, sweeps=sweeps, warm=man["warm"],
                         events=man.get("n_events"), picks=man.get("n_picks"), terms=man.get("n_terms"),
                         cpu_s=cpu, wall_s=tm.get("wall_s_process", tm.get("wall_s")),
                         core_h=cpu / 3600 if cpu else None,
                         cpu_ms_per_level_sweep=1e3 * cpu / (nt * sweeps) if cpu else None,
                         forward_share=tm["forward_s"] / cpu if cpu else None,
                         round_trips=v["round_trips"], swap_min=float(np.min(v["swap"])),
                         swap_median=float(np.median(v["swap"]))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", required=True)
    ap.add_argument("--arms", default="A0:3,C2:1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--truth", default=None)
    ap.add_argument("--rules", default=None)
    ap.add_argument("--label", default="L1")
    ap.add_argument("--calibration", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    truth = json.loads(Path(a.truth).read_text()) if a.truth else None
    arms = [(s.split(":")[0], int(s.split(":")[1])) for s in a.arms.split(",")]
    all_rows, verdicts, costs, esss, rh, arms_L4 = [], {}, [], [], [], {}
    for arm, r in arms:
        L4, missing = load_arm(a.chains, arm, r)
        name = f"{arm} r{r}"
        if missing:
            verdicts[name] = dict(verdict="start memory stays", reason=f"incomplete ladders: {missing}")
            continue
        held = ("V", "CS", "CP") if arm == "C1" else ()
        rows, ev = arm_stats(L4, held)
        for row in rows:
            row.update(arm=arm, realisation=r)
        all_rows += rows
        ev.insert(0, "arm", name)
        ev.to_csv(out / "tables" / f"{'calib_' if a.calibration else ''}events_{arm}_r{r}.csv", index=False)
        sm = [row["quantity"] for row in rows if row["reading"] == "start memory"]
        sp = [row["quantity"] for row in rows if row["reading"] == "shared spread"]
        verdicts[name] = dict(verdict="start memory stays" if sm else "no start memory", start_memory_in=sm,
                              shared_spread_in=sp)
        rp = rhat_pairs(L4)
        rh.append(dict(arm=arm, realisation=r, depth_rhat_gt_1p10_between=f"{rp['between'][0]} of {rp['between'][1]}",
                       depth_rhat_gt_1p10_same=f"{rp['same'][0]} of {rp['same'][1]}"))
        for e in ess_table(L4):
            e.update(arm=arm, realisation=r)
            esss.append(e)
        if not a.calibration:
            costs += cost_rows(L4, arm, r)
            # context only (synthetic truth; not part of the rule): collective drift against the truth per ladder
            if truth is not None:
                tz = np.array(truth["ev_z"], float)
                for k, v in sorted(L4.items()):
                    verdicts[name].setdefault("drift_vs_truth_km", {})[f"{k[0]}_{k[1]}"] = float(
                        np.median(np.median(v["hz"], 0) - tz))
        arms_L4[name] = L4
    tab = pd.DataFrame(all_rows)
    cols = ["arm", "realisation", "quantity", "reading", "offset", "halfwidth", "halfwidth_pooled", "ratio",
            "same_scatter",
            "pairs_same_sign", "pair_offsets", "n_far", "n_far_same", "same_T", "same_R", "med_Ta", "med_Tb",
            "med_Ra", "med_Rb"]
    tab = tab[cols]
    pre = "calibration_stage1" if a.calibration else "paired_rule"
    tab.to_csv(out / "tables" / f"{pre}.csv", index=False)
    pd.DataFrame(rh).to_csv(out / "tables" / f"{pre}_rhat_pairs.csv", index=False)
    pd.DataFrame(esss).to_csv(out / "tables" / f"{pre}_ess.csv", index=False)
    if costs:
        pd.DataFrame(costs).to_csv(out / "tables" / "cost_per_ladder.csv", index=False)
    res = dict(label=a.label, calibration=a.calibration, verdicts=verdicts,
               rule=dict(tol_frac=TOL_FRAC, n_far_max=N_FAR_MAX),
               rules_sha256=sha256(a.rules) if a.rules else None,
               draft_test_run="region config signed_off: null")
    (out / f"{pre}_scores.json").write_text(json.dumps(res, indent=1, default=float))
    if not a.calibration and arms_L4:
        figure(out / "figures" / "fig_depth_posterior_by_start.png", arms_L4, truth, a.label)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
