#!/usr/bin/env python3
"""S1 (D-B123): short HTML summary of the registered catalog-test rules and the synthetic study, for the PI.

Reads the outputs of s1_power.py (in the synthetic study directory) and the planning table; writes one self-contained
page. Run: python s1_summary_html.py [--syn DIR] [--tables DIR] [--out FILE] [--commit SHA]
--tables: where the s1_power.py outputs are (default: the study directory; an interim directory while it runs).
"""
from __future__ import annotations

import argparse
import html
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import s1_common as C

SYN = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/s1/synthetic")
OUT = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/s1/rules_summary.html")
TOTAL = 8800
CSS = """body{font-family:system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:980px;margin:2em auto;
padding:0 1em;color:#1d1d1f;line-height:1.45}h1{font-size:1.5em}h2{font-size:1.15em;margin-top:1.8em;border-bottom:1px solid
#ddd;padding-bottom:.2em}table{border-collapse:collapse;margin:.6em 0;font-size:.88em}td,th{border:1px solid #ddd;
padding:.25em .55em;text-align:right}th{background:#f4f4f6}td.l,th.l{text-align:left}.muted{color:#666;font-size:.9em}
.bad{background:#fde2e1}.ok{background:#e3f4e1}.mid{background:#fff4d6}code{background:#f4f4f6;padding:0 .25em}
.box{border-left:4px solid #8a5cf6;background:#f7f4ff;padding:.6em 1em;margin:1em 0}"""


def table(df, fmt=None, cls=None, left=()):
    fmt = fmt or {}
    h = "<table><tr>" + "".join(f'<th class="{"l" if c in left else ""}">{html.escape(str(c))}</th>'
                                for c in df.columns) + "</tr>"
    for _, r in df.iterrows():
        h += "<tr>"
        for c in df.columns:
            v = r[c]
            s = "" if (isinstance(v, float) and not np.isfinite(v)) else (fmt[c](v) if c in fmt else str(v))
            k = cls(c, v) if cls else ""
            k = (k + (" l" if c in left else "")).strip()
            h += f'<td class="{k}">{html.escape(s)}</td>'
        h += "</tr>"
    return h + "</table>"


def fpr_cls(c, v):
    if not isinstance(v, float) or not np.isfinite(v) or c in ("scenario", "N", "variant"):
        return ""
    return "ok" if v <= 0.08 else ("mid" if v <= 0.12 else "bad")


def pow_cls(c, v):
    if not isinstance(v, float) or not np.isfinite(v) or c in ("f", "N", "test"):
        return ""
    return "ok" if v >= 0.8 else ("mid" if v >= 0.5 else "bad")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--syn", default=str(SYN))
    ap.add_argument("--tables", default="")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--commit", default="")
    a = ap.parse_args()
    syn = Path(a.syn)
    tab = Path(a.tables) if a.tables else syn
    stamp = time.strftime("%Y-%m-%d %H:%M %Z")
    n_done = 0
    f = syn / "replicates_partial.jsonl"
    if f.exists():
        n_done = sum(1 for x in f.read_text().splitlines() if x.strip())
    done = (syn / "run_meta.json").exists()
    n_tab = n_done
    ps = tab / "power_summary.md"
    if ps.exists() and "(" in ps.read_text().splitlines()[0]:
        n_tab = int(ps.read_text().splitlines()[0].split("(")[1].split()[0])
    parts = []
    parts.append(f"<h1>Catalog tests for &ldquo;cascades at cold boundaries, forcing at hot ones&rdquo;: "
                 f"registered rules (S1, D-B123)</h1>")
    parts.append(f'<p class="muted">Stream &ldquo;rules&rdquo; of D-B125. Page written {html.escape(stamp)} '
                 f'from <code>workflow/12_cascade_driven</code> on branch <code>science/cascade-driven</code>'
                 + (f" (commit {html.escape(a.commit)})" if a.commit else "") + ".</p>")
    parts.append('<div class="box"><b>Status.</b> The rules are written, reviewed by three fresh reviewers and '
                 'committed. No test statistic has been computed on real data. The runner is ready and was dry-run '
                 'on a fake catalog only. The real-data run waits for your approval of the proposed decisions '
                 'D-B140 to D-B149 and amendments A1-A2, and for catalog v6.2 to pass its G0 gate. You adopted D-B127 '
                 '(14:40): each control runs its own calibration check, about 20 h of computing. '
                 + (f"Synthetic study: done ({n_done:,} replicates); its outcomes are amendment A2 in the rules." if done else
                    f"Synthetic study: running, {n_done} of {TOTAL} replicates so far; the tables below are interim "
                    f"(from the first {n_tab:,}, a random subset) and will change.")
                 + "</div>")
    if done and (tab / "amendments.json").exists() and (tab / "group_oc.csv").exists():
        am = json.loads((tab / "amendments.json").read_text())
        g = pd.read_csv(tab / "group_oc.csv")
        sh = lambda d, v: float(g[(g.design == d) & (g.verdict == v)].share.sum())
        hp = sh("hot forced, cold null", "SUPPORTS H-DRIVEN ONLY")
        sep = sh("hot forced, cold null", "SEPARATES") + sh("hot forced, cold null", "SUPPORTS BOTH")
        af = sh("all forced", "SUPPORTS H-DRIVEN ONLY")
        qs = pd.read_csv(tab / "q95_ref_segments.csv")
        qc = qs[qs.role == "cold"].q95_T1.dropna()
        bp = am.get("best_power_f02", {})
        desc = am.get("descriptive") or []
        parts.append(
            "<h2>What the synthetic study says</h2><ul>"
            f"<li><b>T1 (rate bursts) works.</b> It finds 20 % forcing in 99-100 % of catalogs from 400 events up "
            f"(70 % at 200) and calls pure cascades driven in 6-7 % of catalogs, within the allowed range around "
            f"the nominal 5 %.</li>"
            f"<li><b>T3 and T4 are too weak to decide anything</b> (best power at a planning size "
            f"{bp.get('T3', float('nan')):.2f} and {bp.get('T4', float('nan')):.2f}), so under rule 12.4 they become "
            f"descriptive: computed and reported, not in the decision table ({', '.join(desc) or 'none'}).</li>"
            f"<li><b>T2 (foreshocks) stays</b> (power {bp.get('T2', float('nan')):.2f} at Blanco&rsquo;s size, less "
            f"below), but on v6.1 counts only Blanco has enough mainshocks, so T2 cannot decide for the hot group. "
            f"On v6.1 the decision rests on T1.</li>"
            f"<li><b>The cold side cannot be shown to cascade at v6.1 sizes.</b> A cold segment counts as "
            f"cascade-consistent only if its p is at least {qc.min():.2f}-{qc.max():.2f} (its 250-460 events cannot "
            f"exclude 5 % forcing). In the world the paper hopes for (hot forced, cold pure cascades) the rules "
            f"give SUPPORTS H-DRIVEN ONLY in {100 * hp:.0f} % of simulated draws and SEPARATES or SUPPORTS BOTH in "
            f"{100 * sep:.1f} %. When every segment is forced they also give SUPPORTS H-DRIVEN ONLY ({100 * af:.0f} "
            f"%). So the best reachable claim is &ldquo;the hot boundaries show rate bursts beyond cascades&rdquo;, "
            f"not &ldquo;cold boundaries cascade&rdquo;. This is now written into the rules (A2), as rule 12.3 "
            f"requires.</li>"
            "<li><b>No test needs calibrated p-values</b> at the v6.1 planning sizes, and no test is too dependent on "
            "T1. T1 does call 12-14 % of catalogs driven at 1,000 events under a misfit Omori law or detection "
            "steps; no v6.1 segment is that size for T1 (see the open questions if v6.2 moves one there).</li></ul>")
    parts.append("<h2>What is tested</h2><p>Each segment is compared with its own cascade model (a temporal ETAS "
                 "fitted to the segment, background constant within each station epoch). Four tests, each in the "
                 "direction &ldquo;driven&rdquo; (more than cascades explain):</p><ul>"
                 "<li><b>T1 rate bursts</b>: a scan for windows of 1 hour to 60 days with more events than the "
                 "cascade model expects, against refitted simulated catalogs.</li>"
                 "<li><b>T2 foreshocks</b>: share of isolated mainshocks with foreshocks, in three space-time "
                 "windows (minimum p).</li>"
                 "<li><b>T3 stress drop</b>: sequences of 20 or more events with a lower effective stress drop "
                 "than cascades of the same moment. Supports &ldquo;driven&rdquo; only.</li>"
                 "<li><b>T4 sequence shape</b>: the largest event later in its sequence than in cascades.</li></ul>"
                 "<p>Hot evidence segments: Blanco (BL), Gorda Ridge (GR). Cold: Gorda plate (GP), Mendocino fault "
                 "zone (MFZ), triple junction (MTJ), Gorda slab (GS). Axial (AX) is the known answer: T1 must call "
                 "its 2015 eruption driven, or T1 cannot support anything. Explorer plate and JdF plate interior are "
                 "the out-group. A cold segment counts as &ldquo;cascade-consistent&rdquo; only when the data "
                 "exclude a 5 % forced share (an equivalence call, not a failure to reject).</p>")
    pt = C.INV / "planning_table.csv"
    if pt.exists():
        P = pd.read_csv(pt)
        P = P[P.seg.isin(["BL", "GR", "JR", "GP", "MFZ", "MTJ", "GS", "AX", "MSH", "EXP"])]
        cols = {"seg": "segment", "role": "role", "Mc_s": "Mc_s", "n_ge_Mcs": "events >= Mc_s",
                "n_ge_McC": "events >= Mc_C", "n_ms_iso_Mcs": "mainshocks (Mc_s run)",
                "n_ms_iso_McC": "mainshocks (Mc_C run)", "sigma_loc_med_McC": "location error (km)"}
        P = P[[c for c in cols if c in P]].rename(columns=cols)
        fm = {"Mc_s": lambda v: f"{v:.2f}", "location error (km)": lambda v: f"{v:.2f}"}
        fm.update({c: (lambda v: f"{int(v):,}") for c in P.columns if c.startswith(("events", "mainshocks"))})
        parts.append("<h2>What can be tested on v6.1 (counts only)</h2>"
                     + table(P, fmt=fm, left=("segment", "role")) +
                     '<p class="muted">Uniform Mc_C = 2.15 for all segments (no group contrast confounded by '
                     'completeness). T1 runs at Mc_C with BL, GR against GP, MFZ, MTJ, GS. T2 has only one hot '
                     'segment with enough mainshocks (BL), so it cannot decide for the hot group. v6.2 counts '
                     'replace these.</p>')
    parts.append("<h2>What changed after the rules were committed (amendment A1)</h2>"
                 "<p>The first 152 synthetic replicates showed T2-T4 calling pure-cascade catalogs driven far too "
                 "often (T2 41 %, T4 16 % at p &lt; 0.05; T1 was fine at 4 %). The study was stopped; the cause was two "
                 "errors in how the simulated null catalogs were made, plus one variance assumption:</p><ol>"
                 "<li>Code: the short-term incompleteness window after an M &ge; 4.5 event started at the event "
                 "itself, so the event was dropped from the targets. Null catalogs then never held an M &ge; 4.5 "
                 "event (their magnitudes are drawn from the targets) and had about 10 % fewer events, and real "
                 "sequences lost their mainshock.</li>"
                 "<li>Rule: the null added a magnitude error to magnitudes that already carry one, then dropped "
                 "events that fell below Mc: null catalogs 16-20 % smaller than the fitted model.</li>"
                 "<li>T3 and T4 treated the sequences of one catalog as independent; the variance is now taken from "
                 "the null catalogs themselves.</li></ol>"
                 "<p>After the fixes, null catalogs match the observed number of events (ratio 1.00) and T2-T4 "
                 "reject 3-8 % of pure-cascade catalogs in checks of 48-64 catalogs. All of this was found and "
                 "fixed on synthetic catalogs; no real data were touched. The study was then rerun.</p>")
    F = tab / "fpr_table.csv"
    if F.exists():
        Ft = pd.read_csv(F)
        piv = Ft.pivot_table(index=["scen", "variant", "N"], columns="test", values="rej05").reset_index()
        piv = piv.rename(columns={"scen": "scenario"})
        parts.append("<h2>False alarms: share of catalogs called driven when there is no forcing (p &lt; 0.05)"
                     "</h2>" + table(piv, fmt={T: (lambda v: f"{v:.3f}") for T in ("T1", "T2", "T3", "T4")},
                                     cls=fpr_cls, left=("scenario", "variant")) +
                     '<p class="muted">Target 0.05. S0 plain cascades; S4 misfit Omori decay and an M 6.5; S5 '
                     'swarm-like cascades (alpha 1.0-1.2, branching 0.8); S6 short-term incompleteness; S7 '
                     'detection steps between station epochs. Green &le; 0.08, yellow &le; 0.12, red above. A test '
                     'above 0.05 + 2 standard errors at a planning size gets calibrated p-values there (rule '
                     '12.4).</p>')
    Pw = tab / "power_table.csv"
    if Pw.exists():
        Pt = pd.read_csv(Pw)
        pm = Pt[Pt.variant == "base"].groupby(["test", "f", "N"]).rej05.mean().reset_index()
        piv = pm.pivot_table(index=["f", "N"], columns="test", values="rej05").reset_index()
        parts.append("<h2>Power: share of forced catalogs called driven (p &lt; 0.05), mean of bursts, diffusive "
                     "fronts and slip fronts</h2>" +
                     table(piv, fmt={"f": lambda v: f"{v:.2f}", "N": lambda v: f"{int(v)}",
                                     **{T: (lambda v: f"{v:.2f}") for T in ("T1", "T2", "T3", "T4")}},
                           cls=pow_cls) +
                     '<p class="muted">f = forced share of background events; N = events above Mc. T2-T4 shares '
                     'are among catalogs where the test was testable. Planning sizes: BL about 2,000 events at '
                     'Mc_C, the others 250-480.</p>')
    Q = tab / "q95_ref_segments.csv"
    if Q.exists():
        parts.append("<h2>Equivalence thresholds for &ldquo;cascade-consistent&rdquo; at the planning sizes</h2>"
                     + table(pd.read_csv(Q), fmt={c: (lambda v: f"{v:.3f}") for c in ("q95_T1", "q95_T2")},
                             left=("seg", "role")) +
                     '<p class="muted">A cold segment is cascade-consistent in a test when its p is at least '
                     'max(0.10, q95): the 95th percentile of p in synthetic catalogs with 5 % forcing. Blank = no '
                     'threshold, so the segment can never be cascade-consistent in that test.</p>')
    no_q95 = True
    if (tab / "q95_ref_segments.csv").exists():
        qq = pd.read_csv(tab / "q95_ref_segments.csv")
        no_q95 = not np.isfinite(qq[["q95_T1", "q95_T2"]].to_numpy(dtype=float)).any()
    G = tab / "group_oc.csv"
    if G.exists():
        g = pd.read_csv(G)
        parts.append("<h2>The whole decision table on simulated groups of segments</h2>"
                     + table(g, fmt={"share": lambda v: f"{v:.2f}"}, left=("design", "verdict")) +
                     '<p class="muted">Each draw assembles synthetic results at the v6.1 planning sizes '
                     '(BL, GR hot; GP, MFZ, MTJ, GS cold; AX forced as the known answer) and runs the decision '
                     'code. &ldquo;Hot forced, cold null&rdquo; is the world the paper hopes for.</p>'
                     + ('<p class="muted"><b>No equivalence threshold exists yet</b> (q95_ref blank), so no cold '
                        'segment can be called cascade-consistent and SEPARATES cannot occur in this table.</p>'
                        if no_q95 else ''))
    A = tab / "amendments.json"
    if A.exists():
        am = json.loads(A.read_text())
        cal = am.get("calibrated") or []
        cal_s = "; ".join(f"{t} ({sc} {v}, N {n})" for t, sc, v, n in cal) or "none"
        pc = am.get("plan_cells", {})
        pc_s = "; ".join(f"{t}: {', '.join(str(x) for x in pc[t])}" for t in sorted(pc)) or "n/a"
        dc = am.get("dependence_counts_both_over_T1", {})
        dc_s = "; ".join(f"{k}: {v}" for k, v in dc.items() if not v.endswith("/0")) or "none"
        bp = am.get("best_power_f02", {})
        bp_s = ", ".join(f"{t} {v:.2f}" if isinstance(v, (int, float)) and np.isfinite(v) else f"{t} n/a"
                         for t, v in sorted(bp.items()))
        sens = am.get("sensitivity_event_cells_uniform", {})
        sens_cal = "; ".join(f"{t} ({sc} {v}, N {n})" for t, sc, v, n in (sens.get("calibrated") or [])) or "none"
        parts.append("<h2>What the study changes in the rules (amendment A2, rule 12.4)</h2>"
                     + ("" if done else '<p class="muted">Interim: these lists will change when the study is '
                        'finished.</p>') + "<ul>"
                     f"<li>Calibrated p-values (false alarms above 0.05 + 2 SE at a planning size): "
                     f"{html.escape(cal_s)}</li>"
                     f"<li>Descriptive tests (power below 0.5 at 20 % forcing at every planning size): "
                     f"{html.escape(', '.join(am.get('descriptive') or []) or 'none')}. Best power at a planning "
                     f"size: {html.escape(bp_s)}.</li>"
                     f"<li>Tests that do not count as a second test (called driven with T1 in more than half of "
                     f"the catalogs where T1 gave a false alarm, under S4 or S5): "
                     f"{html.escape(', '.join(am.get('dependent') or []) or 'none')}. Counts (both / T1): "
                     f"{html.escape(dc_s)}. Few catalogs, so this call is noisy.</li>"
                     f"<li>Planning sizes, as synthetic N cells: {html.escape(pc_s)} (T1 events at the uniform Mc; "
                     f"T2 mainshocks; T3, T4 events at the segment Mc). With every test on the event cells of the "
                     f"uniform run instead, calibrated: {html.escape(sens_cal)}; descriptive: "
                     f"{html.escape(', '.join(sens.get('descriptive') or []) or 'none')}.</li></ul>")
    if done:
        parts.append(
            "<h2>Open questions for you</h2><ol>"
            "<li><b>Approve the rules</b>: D-B140 to D-B149 and amendments A1 and A2. Fix 3 of A1 (T3/T4 variance "
            "taken from the null catalogs) and the four definitions of A2 were made after the rules were committed; "
            "A2 says that the size mapping was settled after an interim look at 1,809 replicates (the outcome is the "
            "same under the earlier mapping).</li>"
            "<li><b>The cold-side claim.</b> At v6.1 sizes the rules cannot support &ldquo;cold boundaries "
            "cascade&rdquo;. Either accept that the best result is &ldquo;hot boundaries show rate bursts beyond "
            "cascades&rdquo;, or change the design before any real-data run (for example a 10-20 % forced share as "
            "the equivalence margin, or one equivalence test on the cold group as a whole). Any change is a new "
            "amendment and needs part of the study rerun. My recommendation: decide this before the v6.2 counts "
            "exist.</li>"
            "<li><b>T1 at 1,000-1,999 events.</b> T1 calls 12-14 % of catalogs driven at 1,000 events under a "
            "misfit Omori law (S4) or detection steps (S7). No v6.1 segment is that size for T1, so rule 12.4 "
            "calibrates nothing there. If v6.2 moves a segment into that range, should the runner calibrate any "
            "segment that lands in a flagged cell? That is a one-line change, but it is a rule change.</li>"
            "<li><b>The dependence rule</b> (12.3) rests on few catalogs (T2 and T4 joined a T1 false alarm in 1 of "
            "7 and 1 of 14). No test is dependent now; the rule is noisy at this study size.</li>"
            "<li><b>Minor.</b> Control K6 on v6.2 needs the v6.2 family file (<code>--families</code>; the default "
            "is v6.1&rsquo;s). Control K3 applies its conversion variants to all segments at once, not to "
            "ocean-bottom and land segments separately as section 11 says; the conversion only enters T3 and T4, "
            "now descriptive, so no verdict can change. The real-data command takes the registered v6.2 file and "
            "needs its MD5SUMS entry next to it.</li></ol>")
    parts.append("<h2>Decisions for you (proposed, D-B140 to D-B149)</h2><ul>"
                 "<li>D-B140 one uniform Mc for both groups; primary run per test chosen by a fixed count rule.</li>"
                 "<li>D-B141 windows, station epochs and recording gaps (the 2012 and 2013 OBS gaps excluded).</li>"
                 "<li>D-B142 T1 is the rate-excess scan (the first T1 had no power).</li>"
                 "<li>D-B143 sequences from our own nearest-neighbour code; v6.x swarm labels never used.</li>"
                 "<li>D-B144 T3 against each segment's own null sequences; supports &ldquo;driven&rdquo; only.</li>"
                 "<li>D-B145 decision table, falsification rules and permitted claims.</li>"
                 "<li>D-B146 ML to Mw conversion; no magnitude error added to null catalogs (A1).</li>"
                 "<li>D-B147 Axial and Mount St Helens are not evidence; Axial is the T1 known answer.</li>"
                 "<li>D-B148 cascade-consistent is an equivalence call at 5 % forcing; any cold p &lt; 0.05 blocks "
                 "H-cascade; removing the largest episode (K8) is co-primary for H-cascade.</li>"
                 "<li>D-B149 T2-T4 null from the calm fit (T1 bursts set aside) with parameter uncertainty.</li>"
                 "</ul>")
    parts.append("<h2>The real-data run (after your approval and G0 for v6.2)</h2>"
                 "<pre>cd ~/wt_cascade/workflow/12_cascade_driven\n"
                 "bash run_s1.sh /wd1/mdenolle_data/catalog_v6/v6.2/cascadia_catalog_v6.2.csv</pre>"
                 '<p class="muted">(The v6.2 file name is the expected one; use the registered file and its '
                 'MD5SUMS entry.)</p>'
                 '<p class="muted">The runner refuses to start with uncommitted changes or a catalog whose md5 is '
                 'not in the MD5SUMS file next to it; it records the commit and the md5 of the rules and the test '
                 'code, runs the known-answer and calibration checks before any p-value is written, then the '
                 'primary runs, the decision table and the 34 control runs, each with its own calibration check '
                 '(about a day of computing on 48 cores).</p>')
    page = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>S1 catalog-test rules</title>"
            f"<style>{CSS}</style></head><body>" + "".join(parts) + "</body></html>")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(page)
    print(a.out, len(page))


if __name__ == "__main__":
    main()
