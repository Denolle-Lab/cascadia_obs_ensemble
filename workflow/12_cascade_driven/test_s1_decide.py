#!/usr/bin/env python3
"""Truth-table tests of s1_decide (RULES_catalog_tests.md sections 9-10). Run: python test_s1_decide.py"""
import numpy as np
import pandas as pd

import s1_decide as D

HOT = ["BL", "GR"]
COLD = ["GP", "MFZ", "MTJ", "GS"]


def table(ph, pc, tests=("T1", "T2", "T3", "T4"), q95=0.3, hot_testable=None, cold_testable=None):
    """ph, pc: dict test -> list of p for the hot evidence / cold segments (None = not testable)."""
    rows = []
    for T in D.TESTS:
        for segs, role, pp in ((HOT, "hot", ph), (COLD, "cold", pc)):
            vals = pp.get(T, [None] * len(segs))
            for s, p in zip(segs, vals):
                rows.append(dict(test=T, seg=s, role=role, testable=p is not None and T in tests,
                                 p=np.nan if p is None else p, p_mid=np.nan if p is None else p, q95_ref=q95,
                                 undetermined=False))
    rows.append(dict(test="T1", seg="AX", role="known", testable=True, p=0.001, p_mid=0.001, q95_ref=q95,
                     undetermined=False))
    return pd.DataFrame(rows)


def run(df, known_ok=True, **kw):
    d = D.segment_calls(df)
    G = D.group_calls(d)
    return D.overall(G, d, known_ok=known_ok, **kw), G, d


def case(name, df, expect, **kw):
    res, G, d = run(df, **kw)
    ok = res["verdict"] == expect
    print(("OK  " if ok else "FAIL"), name, "->", res["verdict"], "|", res["h_driven"], "/", res["h_cascade"],
          "| tests:", list(G.verdict))
    return ok


def main():
    lo, hi, mid = 0.001, 0.8, 0.2
    allT = ("T1", "T2", "T3", "T4")
    ok = []
    # both supported: hot DRIVEN in T1 and T4, cold CC in T1 and T4
    ok.append(case("separates T1+T4", table({"T1": [lo, lo], "T4": [lo, lo]},
                                           {"T1": [hi] * 4, "T2": [hi] * 4, "T4": [hi] * 4}), "SUPPORTS BOTH"))
    # known-answer failure
    ok.append(case("known answer fails", table({"T1": [lo, lo], "T4": [lo, lo]},
                                              {"T1": [hi] * 4, "T4": [hi] * 4}), "NEITHER (T1 INSENSITIVE)",
                   known_ok=False))
    # hot only: cold not CC (p between 0.10 and q95 -> undetermined)
    ok.append(case("hot only", table({"T1": [lo, lo], "T4": [lo, lo]},
                                    {"T1": [mid] * 4, "T4": [mid] * 4}), "SUPPORTS H-DRIVEN ONLY"))
    # cold only
    ok.append(case("cold only", table({"T1": [hi, hi], "T4": [hi, hi]},
                                     {"T1": [hi] * 4, "T4": [hi] * 4}), "SUPPORTS H-CASCADE ONLY"))
    # one cold raw p < 0.05 blocks H-cascade (not DRIVEN after BH within cold)
    ok.append(case("cold block", table({"T1": [hi, hi]}, {"T1": [0.04, hi, hi, hi], "T4": [hi] * 4}), "NEITHER"))
    # reversed: cold DRIVEN, hot CC
    ok.append(case("reversed", table({"T1": [hi, hi]}, {"T1": [lo, lo, hi, hi]}), "REVERSED"))
    # conflicting: T1 separates, T4 reversed
    ok.append(case("conflicting", table({"T1": [lo, lo], "T4": [hi, hi]},
                                       {"T1": [hi] * 4, "T4": [lo, lo, hi, hi]}), "CONFLICTING"))
    # mixed: DRIVEN in both groups in two tests
    ok.append(case("mixed", table({"T1": [lo, hi], "T4": [lo, hi]},
                                 {"T1": [lo, hi, hi, hi], "T4": [lo, hi, hi, hi]}), "MIXED"))
    # T1 only for hot: T2-T4 not testable for hot
    res, G, d = run(table({"T1": [lo, lo]}, {"T1": [mid] * 4}))
    ok.append(res["h_driven"] == "supported by T1 only" and res["verdict"] == "SUPPORTS H-DRIVEN ONLY")
    print("OK  " if ok[-1] else "FAIL", "T1-only hot ->", res["h_driven"], res["verdict"])
    # hot T1 supported, T4 testable but not supporting -> not supported
    ok.append(case("hot T1 yes, T4 no", table({"T1": [lo, lo], "T4": [hi, hi]}, {"T1": [mid] * 4}), "NEITHER"))
    # underpowered: T1 not testable
    ok.append(case("underpowered", table({"T1": [lo, None]}, {"T1": [mid] * 4}), "NEITHER (UNDERPOWERED)"))
    # T3 cannot support H-cascade: cold CC only via T3 -> H-cascade T1 only? T2/T4 not testable -> T1 only
    res, G, d = run(table({"T1": [hi, hi]}, {"T1": [hi] * 4, "T3": [hi] * 4}))
    ok.append(res["h_cascade"] == "supported by T1 only")
    print("OK  " if ok[-1] else "FAIL", "T3 never cascade ->", res["h_cascade"], res["verdict"])
    # falsification of H-cascade by T1
    res, G, d = run(table({"T1": [lo, lo]}, {"T1": [lo, lo, hi, hi]}))
    ok.append(res["h_cascade_falsified"])
    print("OK  " if ok[-1] else "FAIL", "H-cascade falsified by T1 ->", res["verdict"], res["h_cascade_falsified"])
    # K8 co-primary removes cold support
    df = table({"T1": [hi, hi], "T4": [hi, hi]}, {"T1": [hi] * 4, "T4": [hi] * 4})
    d = D.segment_calls(df)
    G = D.group_calls(d)
    dk = D.segment_calls(table({"T1": [hi, hi], "T4": [hi, hi]}, {"T1": [hi, hi, 0.04, hi], "T4": [hi] * 4}))
    Gk = D.group_calls(dk)
    res = D.overall(G, d, G_k8=Gk)
    ok.append(res["h_cascade"] == "not supported")
    print("OK  " if ok[-1] else "FAIL", "K8 co-primary ->", res["h_cascade"], res["verdict"])
    # claims
    res = dict(verdict="SUPPORTS BOTH", h_driven="supported", h_cascade="supported", h_driven_falsified=False,
               h_cascade_falsified=False)
    c1 = D.permitted_claim(res, False, True, False)
    c2 = D.permitted_claim(res, False, False, False)
    c3 = D.permitted_claim(res, True, True, False)
    ok.append(c1.startswith("cold boundaries behave") and "do not separate" in c2 and "FRAGILE" in c3)
    print("OK  " if ok[-1] else "FAIL", "claims:", c1, "|", c2, "|", c3)
    ok += descriptive_cases()
    print("ALL OK" if all(ok) else f"{sum(not x for x in ok)} FAILED")
    return all(ok)


def _decide_342ef82d():
    """s1_decide.py as committed at 342ef82d (before code fix CF2), for the before/after comparison."""
    import subprocess
    import types
    from pathlib import Path
    here = Path(__file__).resolve().parent
    src = subprocess.run(["git", "-C", str(here), "show", "342ef82d:workflow/12_cascade_driven/s1_decide.py"],
                         capture_output=True, text=True, check=True).stdout
    m = types.ModuleType("s1_decide_342ef82d")
    exec(compile(src, "s1_decide_342ef82d.py", "exec"), m.__dict__)
    return m


def descriptive_cases():
    """Code fix CF2 (RULES section 17, 2026-12-07): the tests that A2 made descriptive (T3, T4) leave the decision
    table. Each case compares the code at 342ef82d (called as the runner called it, descriptive passed to overall only)
    with the fixed code. Case 1 is the hand-built case of the point-process review of A3 (finding F3)."""
    lo, hi, mid = 0.001, 0.99, 0.2
    desc = ("T3", "T4")
    old = _decide_342ef82d()
    ok = []

    def runs(df):
        d0 = old.segment_calls(df)
        G0 = old.group_calls(d0)
        r0 = old.overall(G0, d0, descriptive=desc)
        d1 = D.segment_calls(df, descriptive=desc)
        G1 = D.group_calls(d1, descriptive=desc)
        return (r0, G0, d0), (D.overall(G1, d1, descriptive=desc), G1, d1)

    def show(name, cond, before, after):
        ok.append(bool(cond))
        print("OK  " if ok[-1] else "FAIL", f"CF2 {name}: {before} -> {after}")

    # 1. a REVERSED descriptive test sets the overall verdict; T4 p-values loosen the BH family of T1
    df = table({"T1": [lo, lo], "T4": [hi, hi]}, {"T1": [mid] * 4, "T4": [lo, lo, hi, hi]})
    (r0, G0, d0), (r1, G1, d1) = runs(df)
    q0 = d0[(d0.test == "T1") & (d0.seg == "BL")].q.iloc[0]
    q1 = d1[(d1.test == "T1") & (d1.seg == "BL")].q.iloc[0]
    show("F3 case (overall; BL T1 q)", r0["verdict"] == "REVERSED" and r1["verdict"] == "SUPPORTS H-DRIVEN ONLY"
         and abs(q0 - 0.002) < 1e-12 and abs(q1 - 0.001) < 1e-12
         and G1.set_index("test").loc["T4", "verdict"] == "REVERSED",
         f"{r0['verdict']}, q {q0:.3f}", f"{r1['verdict']}, q {q1:.3f} (T4 still reported REVERSED)")
    # 2. the MIXED count (10.2 rule 4) reads the decision tests only
    df = table({"T1": [lo, hi], "T4": [lo, hi]}, {"T1": [lo, hi, hi, hi], "T4": [lo, hi, hi, hi]})
    (r0, _, _), (r1, _, _) = runs(df)
    show("MIXED count", r0["verdict"] == "MIXED" and r1["verdict"] != "MIXED", r0["verdict"], r1["verdict"])
    # 3. falsification (10.3): 'the same in two of T2, T4' needs T4 in the decision table
    df = table({"T1": [hi, hi]}, {"T1": [mid] * 4, "T2": [lo, lo, hi, hi], "T4": [lo, lo, hi, hi]})
    (r0, _, _), (r1, _, _) = runs(df)
    show("H-cascade falsified via T2 and T4", r0["h_cascade_falsified"] and not r1["h_cascade_falsified"],
         r0["h_cascade_falsified"], r1["h_cascade_falsified"])
    # 4. a cold DRIVEN call in a descriptive test does not block H-cascade (10.2 rule 5)
    df = table({"T1": [hi, hi]}, {"T1": [hi] * 4, "T4": [lo, hi, hi, hi]})
    (r0, _, _), (r1, _, _) = runs(df)
    show("cold block by T4", r0["h_cascade"] == "not supported" and r1["h_cascade"] == "supported by T1 only",
         r0["h_cascade"], r1["h_cascade"])
    # 5. the Holm set of 9.2 holds the decision tests (T2 not testable here, so T1 alone)
    df = table({"T1": [0.02, 0.02], "T3": [0.3, 0.3], "T4": [0.3, 0.3]}, {"T1": [mid] * 4})
    (r0, G0, _), (r1, G1, _) = runs(df)
    h0 = G0.set_index("test").loc["T1", "p_Z_hot_holm"]
    h1 = G1.set_index("test").loc["T1", "p_Z_hot_holm"]
    pz = G1.set_index("test").loc["T1", "p_Z_hot"]
    show("T1 Holm p", abs(h1 - pz) < 1e-12 and abs(h0 - 3 * pz) < 1e-12, f"{h0:.4f}", f"{h1:.4f} (raw {pz:.4f})")
    # 6. the UNDERPOWERED label (10.2 rule 5) reads the calls of the decision tests only
    df = table({"T1": [lo, hi], "T3": [mid, mid], "T4": [mid, mid]},
               {"T1": [lo, hi, hi, hi], "T3": [mid] * 4, "T4": [mid] * 4})
    (r0, _, _), (r1, _, _) = runs(df)
    show("UNDERPOWERED label", r0["verdict"] == "NEITHER (UNDERPOWERED)" and r1["verdict"] == "NEITHER",
         r0["verdict"], r1["verdict"])
    # 7. with no descriptive test the fixed code gives the old answers (truth table above, and this case)
    df = table({"T1": [lo, lo], "T4": [hi, hi]}, {"T1": [hi] * 4, "T4": [lo, lo, hi, hi]})
    d = D.segment_calls(df)
    d0 = old.segment_calls(df)
    show("no descriptive test: unchanged", D.overall(D.group_calls(d), d)["verdict"] == "CONFLICTING"
         and np.allclose(d.q.values, d0.q.values, equal_nan=True), "CONFLICTING", "CONFLICTING")
    return ok

if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
