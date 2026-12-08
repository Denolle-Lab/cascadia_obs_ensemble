"""Interpretation stage (catalog-interpret E1, E3, E8, E9): assemble the deliverable tables from the computed tables.

Reads (nothing is recomputed from catalogs here):
  interpret/tables/lit_checks_values.csv, lit_checks_posthoc.csv, versions_*.csv, gs_depthfree_subset.csv
  characterize/compare/*.csv (EL-035) and literature/seismicity_checks.csv, seismicity_priors.csv (EL-019/EL-022)
Writes:
  interpret/literature_scores.csv       every number scored against a published check or prior, or marked
                                        "no published reference" / "not scored" / "error"
  interpret/version_table.csv           claim x catalog version (v4B with its controls, v6.1, v6.0, v5.1, v4)
  interpret/sensitivity/mag_scale_propagation.csv   E8: each b and swarm-share claim under four magnitude readings
  interpret/claims_register.csv         catalog-interpret register (claim x version), statements without numbers;
                                        the numbers sit in the value column, filled from the tables at run time

Study 20261207-v4b-downstream, plan EL-036; exploratory (v4B), not gated. PRIVATE outputs. Depth is not an input of
any claim (EL-001..EL-009). No v4B-derived number in this file: every number is read from a table at run time.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

STUDY = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream")
I = STUDY / "interpret"
T = I / "tables"
CMP = STUDY / "characterize/compare"
CHK = STUDY / "characterize/checks"
LIT = STUDY / "literature"
LABEL = "exploratory (v4B), not gated"
HOT = ["BL", "GR", "AX", "JR", "MSH"]
COLD = ["GP", "MFZ", "MTJ", "EXP"]            # GS enters through its depth-free subset (gs_depthfree_subset.csv)
SEGS = HOT + COLD + ["GS"]
# register version -> rows in the version tables (first = primary run of that version)
VMAP = {"v4B": ["v4B main", "v4B ctl_nonew", "v4B ctl_noimp"], "v6.1": ["v6.1"], "v6.0": ["v6.0"],
        "v5.1": ["v5.1"], "v4": ["v4 (v4.1 M)"]}
CHAR_RUN = {"v4B main": "main", "v4B ctl_nonew": "ctl_nonew", "v4B ctl_noimp": "ctl_noimp", "v6.1": "v61"}
GSF_RUN = {"v4B main": "main", "v4B ctl_nonew": "ctl_nonew", "v4B ctl_noimp": "ctl_noimp", "v6.1": "v61",
           "v6.0": "v6.0", "v5.1": "v5.1", "v4 (v4.1 M)": "v4 (v4.1 M)"}
EARLIER = ["v4 (v4.1 M)", "v5.1", "v6.0", "v6.1"]
STATUS_NOTE = ("status pending: draft run (region config not signed off); v5-v6.1 hypocentres carry the tomoDD "
               "mins = 10 km ray-tracer error; every claim is rerun on v6.3 when it passes G2 (EL-029)")


def rd(name, **kw):
    return pd.read_csv(name, low_memory=False, **kw)


def f(x, nd=1):
    return "nan" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


# ------------------------------------------------------------------------------------------- loads
VS = rd(T / "versions_segments.csv")
VB = rd(T / "versions_boxes.csv")
VR = rd(T / "versions_rank1.csv")
VN = rd(T / "versions_named_events.csv")
VM = rd(T / "versions_migrating_swarms.csv")
GSF = rd(T / "gs_depthfree_subset.csv")
LV = rd(T / "lit_checks_values.csv")
LP = rd(T / "lit_checks_posthoc.csv")
SW = rd(CMP / "seg_families_mc03_and_magnitude_swap_v4B_vs_v61.csv")
PS = rd(CMP / "swarm_share_paired_common_events_v4B_vs_v61.csv")
BP = rd(CMP / "b_paired_bootstrap_v4B_vs_v61.csv")
MM = rd(CMP / "largest_episode_mmax_check_v4B_vs_v61.csv")
SCV = rd(CMP / "shuffle_control_verdicts_v4B_vs_v61.csv")
NT = rd(CMP / "null_test_summary_v4B_vs_v61.csv")
QF = rd(CMP / "quarry_screen_families_v4B_vs_v61.csv")
GMM = rd(CHK / "gmm_convergence_main_sets.csv")
CK = rd(LIT / "seismicity_checks.csv").set_index("check_id")
PR = rd(LIT / "seismicity_priors.csv").set_index("prior_id")


def seg_val(ver, seg, col):
    x = VS[(VS.version == ver) & (VS.seg == seg)]
    return float(x[col].iloc[0]) if len(x) else np.nan


def gs_free(ver):
    x = GSF[GSF.run == GSF_RUN[ver]]
    return float(x.swarm_share_depth_free_GS.iloc[0]) if len(x) else np.nan


def sw_variant(run, variant, seg):
    x = SW[(SW.run == run) & (SW.variant == variant) & (SW.seg == seg)]
    return float(x.swarm_share_pct.iloc[0]) if len(x) else np.nan


# ------------------------------------------------------------------------------------------- E1 literature
def literature_scores():
    rows = []
    for _, r in LV.iterrows():
        ck = CK.loc[r.check_id]
        post = str(r.reading).startswith("post hoc")
        verdict = r.verdict
        if post and verdict not in ("below min_n",):
            verdict = f"post hoc ({verdict})" if verdict != "context" else "post hoc (context)"
        rows.append(dict(segment=ck.site, quantity=ck.metric if ck.metric != "manual" else r.check_id.split("-")[-1],
                         check_id=r.check_id, prior_id=r.prior_id, gate=ck.gate, run=r.run, reading=r.reading,
                         value=r.value, n=r.n, units=ck.units, published=PR.loc[r.prior_id].reference_value,
                         pass_window=f"{ck.pass_lo}-{ck.pass_hi}", hard_window=f"{ck.hard_lo}-{ck.hard_hi}",
                         min_n=ck.min_n, lit_verdict=verdict, post_hoc=post, detail=r.detail,
                         source_table="interpret/tables/lit_checks_values.csv"))
    for _, r in LP.iterrows():
        ck = CK.loc[r.check_id]
        rows.append(dict(segment=ck.site, quantity=r.check_id.split("-")[-1], check_id=r.check_id,
                         prior_id=ck.prior_id, gate=ck.gate, run=r.run, reading=r.reading, value=r.value, n=r.n,
                         units="magnitude units or count", published=PR.loc[ck.prior_id].reference_value,
                         lit_verdict="post hoc (no verdict)", post_hoc=True, detail=r.detail,
                         source_table="interpret/tables/lit_checks_posthoc.csv"))
    # named sequences on every version (qualitative rule: a mainshock-aftershock family that starts with the event)
    for _, r in VN.iterrows():
        ok = bool(r.found) and r.family_type == "mainshock-aftershock" and bool(r.separate_sequence)
        why = ("mainshock-aftershock family that starts with the named event" if ok else
               f"family type {r.family_type}; starts {r.family_start}, {f(r.days_from_family_start_to_event, 0)} days "
               f"before the named event ({int(r.family_n_all) if pd.notna(r.family_n_all) else 'nan'} members)")
        rows.append(dict(segment=r.seg, quantity="named sequence", check_id="", prior_id=r.prior_id, gate="context",
                         run=r.version, reading="family holding the named event", value=r.M, n=r.family_n_all,
                         units="M of the named event on the catalog scale", published=PR.loc[r.prior_id].reference_value,
                         lit_verdict="consistent" if ok else "inconsistent in form", post_hoc=False, detail=why,
                         source_table="interpret/tables/versions_named_events.csv"))
    # P-SEQ-68: the months-long Morton et al. (2023) swarm, post hoc (e1c_gs_longswarm.py)
    gm = rd(T / "gs_morton_swarm_families.csv")
    for _, r in gm.iterrows():
        rows.append(dict(segment="GS", quantity="swarm duration", prior_id="P-SEQ-68", gate="context", run=r.run,
                         reading="post hoc: events within 10 km of 40.60 N 124.05 W, 2014-07-11 to 2015-09-01",
                         value=r.longest_family_days, n=r.n_events, units="days (longest family)",
                         published=PR.loc["P-SEQ-68"].reference_value,
                         lit_verdict=("post hoc (inconsistent in form: no family longer than 90 days; "
                                      f"background share {r.share_background:.2f}; the clustering splits a long "
                                      "low-rate swarm into background and short families)")
                         if r.families_longer_than_90_days == 0 else "post hoc (consistent in form)",
                         post_hoc=True, detail=r.top3_families,
                         source_table="interpret/tables/gs_morton_swarm_families.csv"))
    # checks not computed
    for cid, why in [("CK-SEQ-MTFZ-bg", "not scored (depth: 3-D distance; depth not gated, EL-001..EL-009)"),
                     ("CK-SEQ-GS-bg", "not scored (depth: 3-D distance; depth not gated)"),
                     ("CK-SEQ-BR-dbz", "not scored (depth classes; depth not gated)"),
                     ("CK-SEQ-MTFZ-as", "not scored (depth: 3-D distance; depth not gated)"),
                     ("CK-SEQ-MTJ-rate", "error (the Chen & McGuire 2016 Fig. 1a area is not digitised)")]:
        ck = CK.loc[cid]
        rows.append(dict(segment=ck.site, quantity=cid.split("-")[-1], check_id=cid, prior_id=ck.prior_id,
                         gate=ck.gate, run="all", reading="", value=np.nan, n=np.nan, units=ck.units,
                         published=PR.loc[ck.prior_id].reference_value, pass_window=f"{ck.pass_lo}-{ck.pass_hi}",
                         hard_window=f"{ck.hard_lo}-{ck.hard_hi}", lit_verdict=why, post_hoc=False,
                         source_table="literature/seismicity_checks.csv"))
    for pid, why in [("P-SEQ-123", "not scored (largest-aftershock gap = S1 T4 statistic; not computed before Q3)"),
                     ("P-SEQ-127", "not scored (foreshock presence = S1 T2 statistic)"),
                     ("P-SEQ-151", "not scored (foreshock rate = S1 T2 statistic)"),
                     ("P-SEQ-26", "not scored (time of the largest event = S1 T4 statistic)")]:
        if pid in PR.index:
            rows.append(dict(segment=PR.loc[pid].segment, quantity=PR.loc[pid].quantity, prior_id=pid, gate="",
                             run="all", published=PR.loc[pid].reference_value, lit_verdict=why, post_hoc=False,
                             source_table="literature/seismicity_priors.csv"))
    # segment x quantity grid for the runs scored in E1 (v6.1, v4B main) with context priors or no reference
    ctx = {  # (segment, quantity): [(prior_id, kind)] ; kind: window = score with the prior's windows; else context
        ("BL", "Mc"): [("P-SEQ-03", "context"), ("P-SEQ-04", "context")],
        ("BL", "magnitude offset"): [("P-SEQ-06", "context"), ("P-SEQ-08", "context")],
        ("GR", "b"): [("P-SEQ-40", "none")], ("GR", "swarm share"): [("P-SEQ-40", "none")],
        ("GR", "migration"): [("P-SEQ-40", "none")], ("GR", "largest episode"): [("P-SEQ-40", "none")],
        ("GR", "Mc"): [("P-SEQ-40", "none")],
        ("GP", "b"): [("P-SEQ-46", "none")], ("GP", "swarm share"): [("P-SEQ-46", "none")],
        ("GP", "largest episode"): [("P-SEQ-45", "none")], ("GP", "Mc"): [("P-SEQ-46", "none")],
        ("MFZ", "Mc"): [("P-SEQ-59", "context (Liu, Liu & Tan 2027: not leaned on)")],
        ("MFZ", "b"): [("P-SEQ-62", "none")], ("MFZ", "swarm share"): [("P-SEQ-62", "none")],
        ("MFZ", "largest episode"): [("P-SEQ-62", "none")],
        ("MTJ", "Mc"): [("P-SEQ-64", "context")], ("MTJ", "b"): [("P-SEQ-62", "none")],
        ("MTJ", "swarm share"): [("P-SEQ-62", "none")], ("MTJ", "largest episode"): [("P-SEQ-62", "none")],
        ("GS", "Mc"): [("P-SEQ-69", "context")], ("GS", "swarm share"): [("P-SEQ-63", "none")],
        ("GS", "largest episode"): [("P-SEQ-68", "context")],
        ("AX", "swarm share"): [], ("AX", "largest episode"): [("P-SEQ-83", "context"), ("P-SEQ-86", "context")],
        ("AX", "b"): [], ("AX", "Mc"): [],
        ("JR", "swarm share"): [("P-SEQ-109", "none"), ("P-SEQ-105", "context (Endeavour 1995; EN is not JR)")],
        ("JR", "b"): [("P-SEQ-109", "none")], ("JR", "Mc"): [("P-SEQ-109", "none")],
        ("JR", "largest episode"): [("P-SEQ-109", "none"), ("P-SEQ-110", "context")],
        ("EXP", "b"): [("P-SEQ-120", "window")], ("EXP", "Mc"): [],
        ("EXP", "swarm share"): [], ("EXP", "magnitude offset"): [("P-SEQ-130", "context")],
        ("MSH", "b"): [("P-SEQ-143", "none")], ("MSH", "migration"): [("P-SEQ-142", "context")],
        ("MSH", "Mc"): [], ("BL", "swarm share"): [], ("all", "swarm share by setting"): [("P-SEQ-153", "context")],
    }
    colmap = {"Mc": "Mc_rule", "b": "b_at_Mc", "swarm share": "swarm_share_pct", "migration": "n_swarm_migrating"}
    for (seg, q), refs in ctx.items():
        for ver in ("v6.1", "v4B main"):
            if q in colmap and seg in SEGS:
                val, n = seg_val(ver, seg, colmap[q]), seg_val(ver, seg, "n_event_set" if q == "swarm share"
                                                               else "n_above_Mc")
                src = "interpret/tables/versions_segments.csv"
            elif q == "largest episode" and seg in SEGS:
                x = VR[(VR.version == ver) & (VR.seg == seg)]
                val, n = (float(x.duration90_days.iloc[0]), float(x.n_all.iloc[0])) if len(x) else (np.nan, np.nan)
                src = "interpret/tables/versions_rank1.csv (duration90_days)"
            elif q == "magnitude offset":
                x = BP[(BP.set == "main") & (BP.unit == "seg") & (BP.unit_id == seg)]
                val = float(x.median_dM.iloc[0]) if (len(x) and ver == "v4B main") else np.nan
                n, src = (float(x.n_common.iloc[0]) if len(x) else np.nan), \
                    "characterize/compare/b_paired_bootstrap_v4B_vs_v61.csv (median_dM, v4B minus v6.1)"
            else:
                val, n, src = np.nan, np.nan, ""
            if not refs:
                rows.append(dict(segment=seg, quantity=q, run=ver, value=val, n=n,
                                 lit_verdict="no published reference (no prior in seismicity_priors.csv)",
                                 source_table=src, post_hoc=False))
            for pid, kind in refs:
                p = PR.loc[pid]
                if kind == "none":
                    v = "no published reference"
                elif kind == "window":
                    lo, hi = [float(s) for s in str(p.pass_window).split("-")[:2]]
                    hlo, hhi = [float(s) for s in str(p.hard_window).split("-")[:2]]
                    v = ("pass" if lo <= val <= hi else "marginal" if hlo <= val <= hhi else "conflict") + \
                        " (prior outside the time window: 2010 SeaJade I; the plate b should hold)"
                else:
                    v = kind
                if (seg, q, pid) == ("AX", "largest episode", "P-SEQ-86"):
                    x = VR[(VR.version == ver) & (VR.seg == seg)]
                    span = float(x.duration_days.iloc[0]) if len(x) else np.nan
                    v = ("post hoc (consistent in form: the rank-1 AX family ends within a month, full span "
                         f"{span:.1f} d)" if span <= 31 else
                         f"post hoc (inconsistent in form: the rank-1 AX family spans {span:.0f} d; the published "
                         "rate fell to about 20/day within a month)")
                rows.append(dict(segment=seg, quantity=q, prior_id=pid, gate="context", run=ver, value=val, n=n,
                                 published=p.reference_value, pass_window=p.pass_window, hard_window=p.hard_window,
                                 lit_verdict=v, post_hoc=v.startswith("post hoc"), source_table=src))
    out = pd.DataFrame(rows)
    out.insert(0, "label", LABEL)
    out.to_csv(I / "literature_scores.csv", index=False)
    return out


# ------------------------------------------------------------------------------------------- E9 version table
def box_verdict(ver, box):
    """Rule-1 verdict, ignoring EM convergence, for a version-table row name."""
    if ver in CHAR_RUN:
        x = SCV[(SCV.run == CHAR_RUN[ver]) & (SCV.region == box)]
        v = x.verdict_ignoring_convergence.iloc[0] if len(x) else "not run"
        g = GMM[(GMM.run == CHAR_RUN[ver]) & (GMM.region == box)]
        if len(g) and not bool(g.converged.iloc[0]):
            v += " [EM unconverged at 500; see posthoc_verdict_converged_gmm]"
        return v
    x = VB[(VB.version == ver) & (VB.region == box)]
    return x.verdict_rule1_ignoring_convergence.iloc[0] if len(x) else "not run"


def short(v):
    return ("split counts" if v.startswith("split counts") else "not distinguishable" if v.startswith("split not")
            else "no split" if v.startswith("no split") else v)


def version_table():
    rows = []

    def add(cid, ver, value, holds, note=""):
        rows.append(dict(claim_id=cid, version_row=ver, value=value, holds=holds, note=note))

    allv = sum(VMAP.values(), [])
    for ver in allv:
        sh = {s: seg_val(ver, s, "swarm_share_pct") for s in HOT + COLD}
        sh["GS"] = gs_free(ver)
        hmin = min(HOT, key=lambda s: sh[s])
        cmax = max(COLD + ["GS"], key=lambda s: sh[s])
        add("C01", ver, f"hot min {f(sh[hmin])} % ({hmin}); cold max {f(sh[cmax])} % ({cmax}; GS depth-free subset)",
            "yes" if sh[hmin] > sh[cmax] else "no",
            f"GS with its depth-dependent part: {f(seg_val(ver, 'GS', 'swarm_share_pct'))} %")
        b = {s: seg_val(ver, s, "b_at_Mc") for s in HOT + COLD}
        hb, cb = [b[s] for s in HOT], [b[s] for s in COLD]
        ov = max(cb) >= min(hb) and max(hb) >= min(cb)
        add("C02", ver, f"hot b {f(min(hb), 2)}-{f(max(hb), 2)}; cold b {f(min(cb), 2)}-{f(max(cb), 2)} (GS left out)",
            "yes" if ov else "no")
        for cid, box in (("C03", "BL"), ("C04", "GO"), ("C05", "MT")):
            v = box_verdict(ver, box)
            add(cid, ver, v, "yes" if short(v) == "split counts" else "no")
        for cid, seg, d0, d1 in (("C06", "BL", "2015-06-26", "2015-06-30"), ("C07", "GR", "2013-05-19", "2013-05-22")):
            m = VM[(VM.version == ver) & (VM.seg == seg)]
            m = m[(m.start >= d0) & (m.start < d1)]
            add(cid, ver, (f"migrating swarm family starting {m.start.iloc[0]} ({int(m.n_all.iloc[0])} events, "
                           f"{f(m.speed_km_day.iloc[0], 2)} km/day)") if len(m) else "no migrating swarm family then",
                "yes" if len(m) else "no",
                "v4 code: migration test without permutation p" if ver.startswith("v4 ") else
                ("resolvability borrows v6.1 tier and h_max" if ver.startswith("v4B") else ""))
        for cid, pid in (("C08", "P-SEQ-23"), ("C09", "P-SEQ-66"), ("C10", "P-SEQ-126")):
            x = VN[(VN.version == ver) & (VN.prior_id == pid)]
            if not len(x):
                add(cid, ver, "not found", "no")
                continue
            x = x.iloc[0]
            ok = x.family_type == "mainshock-aftershock" and bool(x.separate_sequence)
            add(cid, ver, f"family {int(x.family_id)} {x.family_type}, starts {x.family_start}, "
                          f"{int(x.family_n_all)} members, {f(x.family_duration_days, 0)} d; named event M {f(x.M, 2)}",
                "yes" if ok else "no")
        for cid, seg in (("C11", "JR"), ("C12", "GR"), ("C13", "AX"), ("C14", "MSH")):
            e = [seg_val(v, seg, "swarm_share_pct") for v in EARLIER]
            val = seg_val(ver, seg, "swarm_share_pct")
            outside = not (min(e) <= val <= max(e))
            add(cid, ver, f"{f(val)} % (n {int(seg_val(ver, seg, 'n_event_set'))}); earlier versions "
                          f"{f(min(e))}-{f(max(e))} %", ("outside" if outside else "inside") + " the earlier range")
        for cid, seg in (("C15", "BL"), ("C16", "MTJ")):
            e = [seg_val(v, seg, "b_at_Mc") for v in EARLIER]
            val = seg_val(ver, seg, "b_at_Mc")
            add(cid, ver, f"b {f(val, 3)} at Mc {f(seg_val(ver, seg, 'Mc_rule'), 2)} (n {int(seg_val(ver, seg, 'n_above_Mc'))}); "
                          f"earlier versions {f(min(e), 3)}-{f(max(e), 3)}",
                ("outside" if not (min(e) <= val <= max(e)) else "inside") + " the earlier range")
        d = []
        for seg in ("AX", "BL", "MTJ"):
            x = VR[(VR.version == ver) & (VR.seg == seg)]
            d.append(f"{seg} {f(float(x.duration90_days.iloc[0]), 1)} d (start {x.start.iloc[0][:10]}, "
                     f"Mmax {f(float(x.Mmax.iloc[0]), 2)})" if len(x) else f"{seg} none")
        add("C17", ver, "rank-1 family duration90: " + "; ".join(d), "see claims_register")
        if ver in CHAR_RUN:
            x = NT[(NT.run == CHAR_RUN[ver]) & (NT.region == "ON") & (NT.null == "region_month")]
            add("C18", ver, (f"ON box swarm families real {int(x.real_n_swarm.iloc[0])} against month-shuffled mean "
                             f"{f(x.n_swarm_mean.iloc[0])} (max {int(x.n_swarm_max.iloc[0])})") if len(x) else "not run",
                f"null/real {x.n_swarm_mean.iloc[0] / x.real_n_swarm.iloc[0]:.2f}" if len(x) else "not run")
            q = QF[(QF.run == CHAR_RUN[ver])]
            fl = q[q.posthoc_excess_BH05_days.astype(str).str.lower().eq("true")]
            add("C19", ver, f"{len(fl)} of {len(q)} onshore families flagged by the day-level weekday-daytime test"
                            + (": " + ", ".join(f"{a} {int(b)}" for a, b in zip(fl.seg, fl.family_id)) if len(fl) else ""),
                "yes" if len(fl) else "no")
        else:
            add("C18", ver, "not run on this version (no month-shuffle null by box)", "not run")
            add("C19", ver, "not run on this version", "not run")
    vt = pd.DataFrame(rows)
    vt.insert(0, "label", LABEL)
    vt["register_version"] = vt.version_row.map({r: k for k, v in VMAP.items() for r in v})
    vt.to_csv(I / "version_table.csv", index=False)
    return vt


# ------------------------------------------------------------------------------------------- E8 scale propagation
def scale_propagation():
    rows = []
    for seg in SEGS:
        own61, own4b = seg_val("v6.1", seg, "swarm_share_pct"), seg_val("v4B main", seg, "swarm_share_pct")
        p = PS[(PS.pair == "main vs v61") & (PS.seg == seg)]
        rows.append(dict(quantity="swarm share (%)", seg=seg, v61_own=own61, v4B_own=own4b,
                         paired_diff_pp=float(p.d_swarm_share.iloc[0]) if len(p) else np.nan,
                         paired_lo=float(p.d_lo.iloc[0]) if len(p) else np.nan,
                         paired_hi=float(p.d_hi.iloc[0]) if len(p) else np.nan,
                         v4B_with_v61M=sw_variant("main", "v61M", seg),
                         v61_mc03=sw_variant("v61", "mc+0.3", seg), v4B_mc03=sw_variant("main", "mc+0.3", seg),
                         v61_storedM=sw_variant("v61", "storedM", seg)))
    sp = pd.DataFrame(rows)

    def verdict_sw(r):
        if not np.isfinite(r.paired_lo) or (r.paired_lo <= 0 <= r.paired_hi):
            return "no difference resolved (paired CI spans 0)"
        swap_gone = abs(r.v4B_with_v61M - r.v61_own) < abs(r.v4B_own - r.v61_own) / 2
        return ("difference goes away with v6.1 M: invalidated_by_input (magnitude)" if swap_gone else
                "difference survives the v6.1 M swap (partly)")
    sp["verdict"] = sp.apply(verdict_sw, axis=1)
    rows = []
    for _, x in BP[(BP.set == "main") & (BP.unit == "seg")].iterrows():
        ev_in = not (x.ratio_lo_ev > x.b_ratio_scale_hi or x.ratio_hi_ev < x.b_ratio_scale_lo)
        bl_in = not (x.ratio_lo_blk > x.b_ratio_scale_hi or x.ratio_hi_blk < x.b_ratio_scale_lo)
        if x.ratio_lo_ev <= 1 <= x.ratio_hi_ev:
            v = "no difference resolved"
        elif ev_in:
            v = "within the scale bracket: invalidated_by_input (magnitude)"
        elif bl_in:
            v = "event CI outside, month-block CI inside the bracket: marginal, invalidated_by_input (magnitude)"
        else:
            v = "outside the scale bracket in both CIs"
        e = [seg_val(vv, x.unit_id, "b_at_Mc") for vv in EARLIER]
        rows.append(dict(quantity="b ratio v4B / v6.1 (paired, common events)", seg=x.unit_id, ratio=x.ratio,
                         ratio_lo_ev=x.ratio_lo_ev, ratio_hi_ev=x.ratio_hi_ev, ratio_lo_blk=x.ratio_lo_blk,
                         ratio_hi_blk=x.ratio_hi_blk, scale_lo=x.b_ratio_scale_lo, scale_hi=x.b_ratio_scale_hi,
                         median_dM=x.median_dM, b_v4B=x.b_v4B, b_v61=x.b_v61,
                         b_v4B_seg=seg_val("v4B main", x.unit_id, "b_at_Mc"),
                         b_earlier_min=min(e), b_earlier_max=max(e), verdict=v,
                         v4B_seg_b_inside_earlier_versions=bool(min(e) <= seg_val("v4B main", x.unit_id, "b_at_Mc")
                                                                <= max(e))))
    bp = pd.DataFrame(rows)
    out = pd.concat([sp, bp], ignore_index=True)
    out.insert(0, "label", LABEL)
    out["sources"] = ("characterize/compare/swarm_share_paired_common_events_v4B_vs_v61.csv; "
                      "seg_families_mc03_and_magnitude_swap_v4B_vs_v61.csv; b_paired_bootstrap_v4B_vs_v61.csv; "
                      "interpret/tables/versions_segments.csv")
    (I / "sensitivity").mkdir(exist_ok=True)
    out.to_csv(I / "sensitivity/mag_scale_propagation.csv", index=False)
    return out


# ------------------------------------------------------------------------------------------- E3 register
CLAIMS = {
    "C01": ("Swarm share separates the hot segments (BL GR AX JR MSH) from the cold ones (GP MFZ MTJ GS EXP): the "
            "lowest hot share is above the highest cold share (GS on its depth-free subset)",
            "epicentre;time;magnitude", "descriptive (min hot > max cold)", "within"),
    "C02": ("b at Mc does not separate hot from cold segments: the two ranges overlap (GS left out: its membership "
            "uses depth)", "epicentre;time;magnitude", "descriptive (range overlap)", "across"),
    "C03": ("BL box: the nearest-neighbour distance is bimodal beyond time-shuffled catalogs (rule 1, EXP-147)",
            "epicentre;time;magnitude", "rule 1 (Ashman D >= 2, interior valley, shuffles fail)", "within"),
    "C04": ("GO box: bimodal beyond time-shuffled catalogs (rule 1)", "epicentre;time;magnitude", "rule 1", "within"),
    "C05": ("MT box: bimodal beyond time-shuffled catalogs (rule 1)", "epicentre;time;magnitude", "rule 1", "within"),
    "C06": ("The BL swarm of 2015-06-27 migrates (Spearman, speed, extent, permutation p)",
            "epicentre;time;magnitude", "migration test (EL-035 section 1.5)", "within"),
    "C07": ("The GR swarm of 2013-05-20 migrates", "epicentre;time;magnitude", "migration test", "within"),
    "C08": ("The BL 2013-01-30 ML 5.5 (Kuna et al. 2019) starts its own mainshock-aftershock family",
            "epicentre;time;magnitude;external", "descriptive (family that holds the named event)", "within"),
    "C09": ("The 2012-09-14 Mw 4.4 near the MTJ (Chen & McGuire 2016) starts its own mainshock-aftershock family",
            "epicentre;time;magnitude;external", "descriptive", "within"),
    "C10": ("The 2014-04-24 Mw 6.5 off Vancouver Island starts its own mainshock-aftershock family",
            "epicentre;time;magnitude;external", "descriptive", "within"),
    "C11": ("JR swarm share in v4B lies outside the range of the earlier versions (v4, v5.1, v6.0, v6.1)",
            "epicentre;time;magnitude", "paired bootstrap on common events + magnitude swap v61M", "within"),
    "C12": ("GR swarm share in v4B lies outside the range of the earlier versions", "epicentre;time;magnitude",
            "paired bootstrap + v61M", "within"),
    "C13": ("AX swarm share in v4B differs from the earlier versions", "epicentre;time;magnitude",
            "paired bootstrap + v61M", "within"),
    "C14": ("MSH swarm share in v4B lies above the range of the earlier versions", "epicentre;time;magnitude",
            "paired bootstrap + v61M + literature (Hirao et al. 2025 swarm windows)", "within"),
    "C15": ("BL b in v4B is higher than in the earlier versions", "epicentre;time;magnitude",
            "paired b bootstrap with the slope bracket; literature CK-SEQ-BL-b", "within"),
    "C16": ("MTJ b in v4B is lower than in v6.1", "epicentre;time;magnitude", "paired b bootstrap with the slope bracket",
            "within"),
    "C17": ("The rank-1 AX, BL and MTJ episodes of v4B last far longer than in the other versions",
            "epicentre;time;magnitude;external", "duration90 by version + Mmax check against v6.1 and ComCat",
            "within"),
    "C18": ("Most of the v4B swarm count in the onshore (ON) box is reproduced by month-shuffled catalogs",
            "epicentre;time;magnitude", "month-shuffle null (EL-035 section 1.4)", "within"),
    "C19": ("Onshore families with a weekday-daytime excess (quarry-like) remain in the catalog unflagged",
            "epicentre;time", "day-level binomial test, BH 0.05 (post hoc in EL-035)", "within"),
}


def register(vt, lit, sp):
    rows = []
    litcol = {
        "C01": "consistent with the Zaliapin & Ben-Zion 2016 framing (P-SEQ-153); circular: the groups were chosen "
               "with it (circularity.md)",
        "C02": "no published cross-segment reference; per segment see C15 and literature_scores.csv",
        "C03": "no published reference", "C04": "no published reference", "C05": "no published reference",
        "C06": "CK-SEQ-BL-migr below min_n (1 swarm; speed inside the hard window, below the pass window)",
        "C07": "no published reference (P-SEQ-40)",
        "C08": "P-SEQ-23 named sequence (see literature_scores.csv)",
        "C09": "P-SEQ-66 named sequence", "C10": "P-SEQ-126 / CK-SEQ-EXP-b, -n4, -p (see literature_scores.csv)",
        "C11": "no published reference (P-SEQ-109); P-SEQ-105 is Endeavour 1995 (context only)",
        "C12": "no published reference (P-SEQ-40)", "C13": "CK-SEQ-AX-n25 / -n2pre test the magnitude scale (E4)",
        "C14": "CK-SEQ-MSH-swarm (see literature_scores.csv)", "C15": "CK-SEQ-BL-b (see literature_scores.csv)",
        "C16": "no published reference (P-SEQ-62); Mc context P-SEQ-64",
        "C17": "CK-SEQ-BL-EBDdur conflict in every run scored; P-SEQ-83/86 (eruption sequence about a month)",
        "C18": "no published reference", "C19": "no published reference",
    }
    gates = {"v4B": ("pending", "failed"), "v6.1": ("failed", "pending"), "v6.0": ("failed", "pending"),
             "v5.1": ("failed", "pending"), "v4": ("failed", "pending")}
    for cid, (stmt, inputs, test, scope) in CLAIMS.items():
        for rv, vrows in VMAP.items():
            x = vt[(vt.claim_id == cid) & (vt.version_row.isin(vrows))]
            prim = x[x.version_row == vrows[0]].iloc[0]
            ctl = x[x.version_row != vrows[0]]
            dg, mg = gates[rv]
            if rv != "v4B" and scope == "within":
                mg = "not_needed"
            notes = []
            if mg == "not_needed":
                notes.append("within-segment or within-box magnitudes only; Mc per segment (MAXC + 0.2, largest "
                             "yearly value)")
            if rv == "v4B":
                notes.append("v4B magnitude gate failed: catalog-error ticket plausibility/"
                             "catalog_error_ticket_v4B_magnitudes.md")
            notes.append("depth is not an input (depth gate: v4B not run; v4 to v6.1 failed or withdrawn for "
                         "interpretation, EL-001..EL-009, D-B057)")
            if prim.note:
                notes.append(str(prim.note))
            notes.append(STATUS_NOTE)
            v, word = "descriptive", ""
            h = str(prim.holds)
            if cid in ("C01", "C02"):
                word = "holds" if h == "yes" else "does not hold"
            elif cid in ("C03", "C04", "C05"):
                hs = [str(z) for z in x.holds]
                word = ("holds" if all(z == "yes" for z in hs) else "does not hold" if all(z == "no" for z in hs)
                        else "fragile (runs disagree)")
                if cid == "C04" and rv == "v6.1":
                    word = "fragile (v61_shared: no split; EM unconverged at 500 iterations)"
                if word.startswith("fragile"):
                    v = "inconclusive"
            elif cid in ("C06", "C07"):
                word = "holds" if h == "yes" else "does not hold"
                if rv == "v4B":
                    v = "not_testable"
                    word += " (only with v6.1 tier and h_max; 0 resolvable with v4B's own fields)"
            elif cid in ("C08", "C09", "C10"):
                word = "holds" if h == "yes" else "does not hold (merged into an earlier family)"
            elif cid in ("C11", "C12", "C13", "C14"):
                seg = {"C11": "JR", "C12": "GR", "C13": "AX", "C14": "MSH"}[cid]
                s = sp[(sp.quantity == "swarm share (%)") & (sp.seg == seg)].iloc[0]
                if rv == "v4B":
                    if "invalidated" in s.verdict:
                        v, word = "invalidated_by_input", "magnitude artefact (goes away with v6.1 M)"
                    else:
                        v, word = "descriptive", "survives the v6.1 M swap in part; small n"
                        mq = T / "msh_share_without_quarry_candidates.csv"
                        if seg == "MSH" and mq.exists():
                            m = rd(mq).set_index("run")
                            e = [seg_val(vv, seg, "swarm_share_pct") for vv in EARLIER]
                            w = float(m.loc["main", "swarm_share_without_flagged_pct"])
                            if min(e) <= w <= max(e):
                                v = "inconclusive"
                                word = ("survives the v6.1 M swap, but rests on the quarry-candidate families: "
                                        f"{w:.1f} % without them, inside the earlier-version range (post hoc)")
                else:
                    word = "reference version: " + h
            elif cid in ("C15", "C16"):
                seg = {"C15": "BL", "C16": "MTJ"}[cid]
                s = sp[(sp.quantity.str.startswith("b ratio")) & (sp.seg == seg)].iloc[0]
                if rv == "v4B":
                    if "invalidated" in s.verdict:
                        v, word = "invalidated_by_input", "within reach of the magnitude-scale bracket (marginal)"
                    elif not s.v4B_seg_b_inside_earlier_versions:
                        v, word = "descriptive", "outside the scale bracket and the version spread"
                    else:
                        v, word = "inconclusive", ("outside the scale bracket by a small margin, but inside the "
                                                   "spread of the earlier versions")
                else:
                    word = "reference version: " + h
            elif cid == "C17":
                if rv == "v4B":
                    v, word = "invalidated_by_input", "magnitude artefact (v4B Mmax values fail the ComCat and v6.1 check)"
                else:
                    word = "reference version"
            elif cid == "C18":
                if rv == "v4B":
                    v, word = "descriptive", ("month shuffles reproduce most of the swarm count (null/real in the "
                                              "holds column): a catalog clustering property, not physics")
                elif rv == "v6.1":
                    word = "reference version"
                else:
                    v, word = "pending", "not run on this version"
            elif cid == "C19":
                if h == "not run":
                    v, word = "pending", "not run on this version"
                else:
                    word = "holds" if h == "yes" else "does not hold"
            ctl_txt = "; ".join(f"{r.version_row}: {r.value} [{r.holds}]" for _, r in ctl.iterrows())
            if rv == "v4B" and cid in ("C01", "C11", "C12", "C13", "C14"):
                seg = {"C11": "JR", "C12": "GR", "C13": "AX", "C14": "MSH"}.get(cid)
                if seg:
                    s = sp[(sp.quantity == "swarm share (%)") & (sp.seg == seg)].iloc[0]
                    scale = (f"paired v4B - v6.1 {f(s.paired_diff_pp)} pp [{f(s.paired_lo)}, {f(s.paired_hi)}]; "
                             f"v6.1 M on v4B (v61M) {f(s.v4B_with_v61M)} % against v6.1 {f(s.v61_own)} %; Mc + 0.3: "
                             f"v6.1 {f(s.v61_mc03)} %, v4B {f(s.v4B_mc03)} %")
                else:
                    hv = {sg: sw_variant("main", "v61M", sg) for sg in HOT + COLD + ["GS"]}
                    m3 = {sg: sw_variant("main", "mc+0.3", sg) for sg in HOT + COLD + ["GS"]}
                    m6 = {sg: sw_variant("v61", "mc+0.3", sg) for sg in HOT + COLD + ["GS"]}
                    scale = (f"v61M: hot min {f(min(hv[s] for s in HOT))}, cold max {f(max(hv[s] for s in COLD + ['GS']))}"
                             f" (GS with depth); Mc + 0.3: v4B hot min {f(min(m3[s] for s in HOT))}, cold max "
                             f"{f(max(m3[s] for s in COLD + ['GS']))}; v6.1 hot min {f(min(m6[s] for s in HOT))}, "
                             f"cold max {f(max(m6[s] for s in COLD + ['GS']))}")
            elif rv == "v4B" and cid in ("C15", "C16"):
                seg = {"C15": "BL", "C16": "MTJ"}[cid]
                s = sp[(sp.quantity.str.startswith("b ratio")) & (sp.seg == seg)].iloc[0]
                scale = (f"ratio {f(s.ratio, 3)} [event {f(s.ratio_lo_ev, 3)}, {f(s.ratio_hi_ev, 3)}; month block "
                         f"{f(s.ratio_lo_blk, 3)}, {f(s.ratio_hi_blk, 3)}] against slope bracket {f(s.scale_lo, 3)}-"
                         f"{f(s.scale_hi, 3)}; median dM {f(s.median_dM, 3)}")
            elif rv == "v4B" and cid == "C17":
                mm = MM[(MM.run == "main") & (MM.seg.isin(["AX", "BL", "MTJ"])) & (MM["rank"] == 1)]
                scale = "; ".join(f"{r.seg} Mmax v4B {f(r.M_v4B, 2)} / v6.1 {f(r.M_v61, 2)} / ComCat {r.comcat_mag} "
                                  f"({r.comcat_class})" for _, r in mm.iterrows())
            elif rv == "v4B":
                scale = "v4B magnitudes enter through Mc and the linking weight; no swap run for this claim"
            else:
                scale = "own scale"
            rows.append(dict(claim_id=cid, statement=stmt, inputs=inputs, catalog_version=rv,
                             subset=("characterization event set; controls ctl_nonew (shared events), ctl_noimp "
                                     "(impossible-depth events out)" if rv == "v4B" else
                                     "Q1 event set (earthquake, tier A-C, not P1, in analysis)" if rv != "v4" else
                                     "v4 event set (n_P + n_S >= 6; event_flag, P1, segment from v6.1 by raw_ID)"),
                             test=test, verdict=v, status="pending",
                             source="interpret/version_table.csv (claim_id, version_row)",
                             depth_gate=dg, magnitude_gate=mg, velocity_gate="not_needed", value=prim.value,
                             holds=prim.holds, controls=ctl_txt, scale_check=scale, literature_verdict=litcol[cid],
                             verdict_word=word, label=LABEL, notes=" | ".join(notes)))
    reg = pd.DataFrame(rows)
    e7 = T / "e7_s1_placeholder_rows.csv"      # E7: S1 testability as written in s1_v4b/scoping (not recomputed)
    if e7.exists():
        reg = pd.concat([reg, rd(e7)[reg.columns]], ignore_index=True)
    reg.to_csv(I / "claims_register.csv", index=False)
    return reg


def main():
    lit = literature_scores()
    vt = version_table()
    sp = scale_propagation()
    reg = register(vt, lit, sp)
    print("literature_scores", len(lit), "version_table", len(vt), "scale rows", len(sp), "register", len(reg))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 140)
    print(vt[["claim_id", "version_row", "holds", "value"]].to_string())
    print(reg[["claim_id", "catalog_version", "verdict", "verdict_word"]].to_string())
    print(sp.drop(columns=["label", "sources"]).round(3).to_string())


if __name__ == "__main__":
    main()
