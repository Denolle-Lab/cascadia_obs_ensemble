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
    print("ALL OK" if all(ok) else f"{sum(not x for x in ok)} FAILED")
    return all(ok)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
