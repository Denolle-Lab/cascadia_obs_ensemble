#!/usr/bin/env python3
"""Tests of amendment A5 (P-4): the synthetic-study grids and the study a v61M run reads. Run: python test_s1_synth.py

The A2 grid "main" must stay as it ran (ids 0-8,799, seeds SEED + 1,000 x id + scenario index); the P-4 grid
"p4_v61m" must hold S4-S7 at N = 200 and 2,000 only, with ids and seeds (pool seeds + 7 included) that never meet the
A2 ones, and must start its longest expected replicates first. A v4B input with magnitude source v61M (A4) reads
SYN_V61M, and only with the registered md5s; other inputs read --syn as before.
Review of A5 (verify/review_A5, fix list FIXLIST_A5.md): a real run refuses a study that lists a cell with fewer than
30 testable replicates (F7) and refuses SYN_V61M for inputs that are not v61M (F8); T2 rows decided in the 200 cell
carry a label and no p or call changes (F3); the AX readings report the study-calibrated p beside the call (F11).
"""
from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import s1_synth as SY

A2_REPLICATES = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/s1/synthetic/replicates.csv")


def _seeds(rows):
    s = {r["seed"] for r in rows}
    return s | {x + 7 for x in s}           # run_rep seeds the magnitude pool with seed + 7


def test_main_grid_unchanged():
    rows = SY.grid("main")
    assert len(rows) == 8800
    assert [r["id"] for r in rows] == list(range(8800))
    assert all(r["seed"] == SY.SEED + 1000 * r["id"] + SY.SCEN_ID[r["scen"]] for r in rows)


def test_p4_grid_cells():
    rows = SY.grid("p4_v61m")
    assert len(rows) == 1100
    c = Counter((r["scen"], r["variant"], r["N"]) for r in rows)
    want = {("S4", "base", 200): 200, ("S4", "base", 2000): 100}
    for N in (200, 2000):
        want.update({("S5", "alpha1.0", N): 100, ("S5", "alpha1.2", N): 100, ("S6", "base", N): 100,
                     ("S7", "base", N): 100})
    assert dict(c) == want, c
    for r in rows:              # frozen parameters of 12.1 (0804c68a): only N is new
        assert r["f"] == 0.0 and r["h"] == 1.3
        if r["scen"] == "S5":
            assert r["n_br"] == 0.8 and r["alpha"] == (1.0 if r["variant"] == "alpha1.0" else 1.2)
        else:
            assert r["n_br"] == 0.45 and "alpha" not in r


def test_p4_ids_and_seeds_disjoint():
    main, p4 = SY.grid("main"), SY.grid("p4_v61m")
    assert min(r["id"] for r in p4) >= 100_000
    assert len({r["id"] for r in p4}) == len(p4)
    assert not ({r["id"] for r in main} & {r["id"] for r in p4})
    assert not (_seeds(main) & _seeds(p4))
    if A2_REPLICATES.exists():  # the seeds A2 actually used
        import pandas as pd
        a2 = pd.read_csv(A2_REPLICATES, usecols=["id", "seed"])
        assert set(a2.seed) == {r["seed"] for r in main}
        assert not ((set(a2.seed) | {x + 7 for x in a2.seed}) & _seeds(p4))


def test_p4_longest_first():
    rows = SY.order_todo(SY.grid("p4_v61m"), "p4_v61m")
    blocks = [(r["scen"], r["N"]) for r in rows]
    first = []
    for b in blocks:
        if not first or first[-1] != b:
            first.append(b)
    assert first == [("S4", 2000), ("S7", 2000), ("S6", 2000), ("S5", 2000), ("S4", 200), ("S5", 200), ("S6", 200),
                     ("S7", 200)], first
    # the A2 grid keeps its fixed random order
    m = SY.grid("main")
    assert [r["id"] for r in SY.order_todo(m, "main")][:5] != [0, 1, 2, 3, 4]


def test_runner_study_for_v61m():
    import tempfile
    import s1_common as C
    import s1_run as R
    keep = (R.SYN_V61M, dict(R.SYN_V61M_MD5))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        syn = td / "combined"
        syn.mkdir()
        (syn / "replicates_partial.jsonl").write_text("replicates_partial.jsonl\n")
        (syn / "amendments.json").write_text('{"calibrated": []}\n')     # F7 reads the list (empty: no load)
        try:
            R.SYN_V61M = str(syn)
            R.SYN_V61M_MD5 = {f: C.md5(syn / f) for f in ("replicates_partial.jsonl", "amendments.json")}
            assert R.study_for(C.MAG_V61M, R.SYN) == str(syn)
            assert R.study_for(C.MAG_V61M, str(syn)) == str(syn)
            for m in (C.MAG_V4BM, ""):                   # an A3 input, or not a v4B input: --syn as before A5
                assert R.study_for(m, R.SYN) == R.SYN
                assert R.study_for(m, str(td / "other")) == str(td / "other")
            assert R.study_for(C.MAG_V61M, str(td / "fake_syn"), dry_run=True) == str(td / "fake_syn")
            try:
                R.study_for(C.MAG_V61M, str(td / "other"))
                raise AssertionError("another study folder accepted for a real v61M run")
            except SystemExit as e:
                assert "A5" in str(e)
            (syn / "amendments.json").write_text("changed\n")      # a changed file is refused
            try:
                R.study_for(C.MAG_V61M, R.SYN)
                raise AssertionError("changed amendments.json accepted")
            except SystemExit as e:
                assert "amendments.json" in str(e)
            (syn / "amendments.json").unlink()                     # a missing file is refused
            try:
                R.study_for(C.MAG_V61M, R.SYN)
                raise AssertionError("missing amendments.json accepted")
            except SystemExit as e:
                assert "amendments.json" in str(e)
        finally:
            R.SYN_V61M, R.SYN_V61M_MD5 = keep


def test_registered_study_md5():
    import s1_common as C
    import s1_run as R
    assert set(R.SYN_V61M_MD5) == {"replicates_partial.jsonl", "amendments.json"}
    assert "TO_FILL" not in R.SYN_V61M_MD5.values()
    if Path(R.SYN_V61M).exists():               # the folder is private study output, not in git
        for f, h in R.SYN_V61M_MD5.items():
            assert C.md5(Path(R.SYN_V61M) / f) == h, f


# ------------------------------------------------------------------ review of A5: F7, F8, F3, F11
def _study(folder, n, p=0.02):
    """A tiny study folder: n testable T2 replicates of S0 base at N 200, listed in amendments.json."""
    import json
    folder.mkdir(parents=True, exist_ok=True)
    rows = [dict(id=i, scen="S0", variant="base", N=200, f=0.0, T1_p=0.5, T2_p=p, T3_p=0.5, T4_p=0.5,
                 T2_testable=True) for i in range(n)]
    (folder / "replicates_partial.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "amendments.json").write_text(json.dumps(dict(calibrated=[["T2", "S0", "base", 200]])))
    return folder


def _refused(fn, *words):
    try:
        fn()
    except SystemExit as e:
        for w in words:
            assert w in str(e), (w, str(e))
        return str(e)
    raise AssertionError("accepted: " + " ".join(words))


def test_a5_f7_listed_cell_below_floor():
    """F7: calibrate_p leaves a listed cell with fewer than 30 testable replicates unapplied without a word; a real
    run refuses such a study and names the cell (v61M: SYN_V61M; other inputs: --syn). A dry run is not checked."""
    import tempfile
    import numpy as np
    import s1_common as C
    import s1_power as P
    import s1_run as R
    keep = (R.SYN_V61M, dict(R.SYN_V61M_MD5))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        small, full = _study(td / "small", 12), _study(td / "full", 30)
        cal = [("T2", "S0", "base", 200)]
        units = {"T2": {N: float(6 * N // 200) for N in P.N_CELLS}}
        d12, d30 = P.load(small), P.load(full)
        assert P.calibrate_p(0.02, "T2", 100, 3, d12, cal, units) == (0.02, "")        # the silent skip of F7
        pc, lab = P.calibrate_p(0.02, "T2", 100, 3, d30, cal, units)
        assert lab and np.isclose(pc, 31 / 31), (pc, lab)
        assert R.listed_below_floor(full) == []
        bad = R.listed_below_floor(small)
        assert len(bad) == 1 and "T2 S0 base N=200 has 12 testable" in bad[0], bad
        other = _study(td / "other", 12)
        _refused(lambda: R.study_for("", str(other)), "F7", "T2 S0 base N=200")
        _refused(lambda: R.study_for(C.MAG_V4BM, str(other)), "F7", "T2 S0 base N=200")
        assert R.study_for("", str(other), dry_run=True) == str(other)
        assert R.study_for("", str(full)) == str(full)
        try:
            for folder, ok in ((small, False), (full, True)):
                R.SYN_V61M = str(folder)
                R.SYN_V61M_MD5 = {f: C.md5(folder / f) for f in ("replicates_partial.jsonl", "amendments.json")}
                if ok:
                    assert R.study_for(C.MAG_V61M, R.SYN) == str(folder)
                else:
                    _refused(lambda: R.study_for(C.MAG_V61M, R.SYN), "F7", "T2 S0 base N=200 has 12")
                    assert R.study_for(C.MAG_V61M, R.SYN, dry_run=True) == str(folder)
        finally:
            R.SYN_V61M, R.SYN_V61M_MD5 = keep
    if Path(R.SYN_V61M).exists():                  # the registered study: 6 listed cells, 98-100 testable each
        assert R.listed_below_floor(R.SYN_V61M) == []
    assert R.listed_below_floor(R.SYN) == []        # A2: empty list


def test_a5_f8_combined_study_for_v61m_only():
    """F8: a real run of an input that is not v61M refuses SYN_V61M, also written with a trailing slash; a dry run
    keeps the old behaviour."""
    import tempfile
    import s1_common as C
    import s1_run as R
    keep = (R.SYN_V61M, dict(R.SYN_V61M_MD5))
    with tempfile.TemporaryDirectory() as td:
        syn = _study(Path(td) / "combined", 30)
        try:
            R.SYN_V61M = str(syn)
            R.SYN_V61M_MD5 = {f: C.md5(syn / f) for f in ("replicates_partial.jsonl", "amendments.json")}
            for m in ("", C.MAG_V4BM):
                for path in (str(syn), str(syn) + "/", str(syn) + "/."):
                    _refused(lambda: R.study_for(m, path), "F8", "v61M inputs only")
                assert R.study_for(m, str(syn), dry_run=True) == str(syn)
            assert R.study_for(C.MAG_V61M, str(syn)) == str(syn)
        finally:
            R.SYN_V61M, R.SYN_V61M_MD5 = keep
    _refused(lambda: R.study_for("", R.SYN_V61M), "F8")         # the registered path itself


def _decide_rows():
    """Result rows for decide: hot BL, GR; cold GP, MFZ, MTJ, GS; AX (known) in the segment run. The event and
    mainshock counts are made up. Two testable T2 rows fall in the 200 cell, one T2 row there is not testable, and
    the other T2 rows fall in other cells."""
    import pandas as pd
    ev = dict(BL=440, GR=1500, GP=2500, MFZ=2500, MTJ=2500, GS=2500, AX=900)     # made up
    ms = dict(BL=6, GR=45, GP=64, MFZ=33, MTJ=6, GS=6)                             # made up
    roles = dict(BL="hot", GR="hot", GP="cold", MFZ="cold", MTJ="cold", GS="cold")
    r = []
    for run in ("uniform", "segment"):
        for s, role in roles.items():
            for t in ("T1", "T2", "T3", "T4"):
                pv = 0.001 if role == "hot" and t in ("T1", "T2") else 0.03 if s == "GP" and t == "T2" else 0.5
                size = ms[s] if t == "T2" else ev[s]
                r.append(dict(run=run, seg=s, role=role, test=t, testable=not (s == "GS" and t == "T2"), p=pv,
                              p_mid=pv, n_target=ev[s], size=size, sigma_loc_med=0.5, undetermined=False))
        if run == "segment":
            r.append(dict(run=run, seg="AX", role="known", test="T1", testable=True, p=0.001, p_mid=0.001,
                          n_target=ev["AX"], size=ev["AX"], sigma_loc_med=0.4, undetermined=False))
    return pd.DataFrame(r)


def test_a5_f3_t2_cell_label():
    """F3 (ruling L3): in a v61M run each testable T2 row decided in the 200 cell carries A5_T2_LABEL in column
    a5_label; p, p_mid, q, calls, group calls and the verdict equal those of the same rows without the label."""
    import numpy as np
    import s1_common as C
    import s1_run as R
    syn = R.SYN_V61M if Path(R.SYN_V61M).exists() else R.SYN
    d_syn, am, P = R.load_study(syn)
    if d_syn is None:
        print("SKIP test_a5_f3_t2_cell_label: no study at", syn)
        return
    rows = _decide_rows()
    keep = (R.MAGSRC, R.LABEL)
    try:
        R.MAGSRC, R.LABEL = "", ""
        d0, G0, res0, _ = R.verdict_of(rows, d_syn, am, P)
        R.MAGSRC, R.LABEL = C.MAG_V61M, C.V4B_LABEL_V61M
        d1, G1, res1, _ = R.verdict_of(rows, d_syn, am, P)
    finally:
        R.MAGSRC, R.LABEL = keep
    assert "a5_label" not in d0 and "a5_label" in d1
    lab = d1.set_index(["seg", "test"]).a5_label
    want = {("BL", "T2"), ("MTJ", "T2")}         # testable T2 rows in the 200 cell; GS's T2 row there is not testable
    got = {k for k, v in lab.items() if v}
    assert got == want, got
    assert set(lab[lab != ""]) == {R.A5_T2_LABEL} and R.A5_T2_LABEL == "T2 at 200: false-alarm rate not measured (A5)"
    for c in ("p", "p_mid", "q", "call", "use", "q95_ref"):
        a, b = d0[c].values, d1[c].values
        assert all((x == y) or (isinstance(x, float) and np.isnan(x) and np.isnan(y)) for x, y in zip(a, b)), c
    assert G0.equals(G1) and res0["verdict"] == res1["verdict"], (res0["verdict"], res1["verdict"])


def test_a5_f11_ax_study_p_reported():
    """F11: ax_study_columns adds AX's study-calibrated p and label beside each reading; the 9.4 call, p and the
    label rule are unchanged. Both calibrated T1 cells are exercised (made-up sizes, one per cell). With the combined
    study, a raw p of 0.001 reads 0.0099 at the 2,000 cell (S4, n 100) and is raised at the 1,000 cell; with A2's
    empty list p is unchanged."""
    import numpy as np
    import s1_run as R
    for n_target, cell in ((1500, 1000), (2500, 2000)):
        row = dict(seg="AX", Mc=1.5, n_target=n_target, testable=True, p=0.001, call="DRIVEN")
        t, rule = R.ax_readings(row, True, None, None)
        for syn in (R.SYN, R.SYN_V61M):
            if not Path(syn).exists():
                continue
            d_syn, am, P = R.load_study(syn)
            t2 = R.ax_study_columns(t, d_syn, am, P)
            assert t2.drop(columns=["p_study_calibrated", "study_calibrated"]).equals(t)
            main = t2.iloc[0]
            assert bool(main.driven) and main.p == 0.001 and main.call == "DRIVEN"
            if am.get("calibrated"):
                assert main.study_calibrated.startswith("study-calibrated (") and main.study_calibrated.endswith(
                    f"N={cell})"), main.to_dict()
                assert main.p_study_calibrated > 0.001, main.to_dict()
                if cell == 2000:
                    assert np.isclose(main.p_study_calibrated, 1 / 101), main.to_dict()
            else:
                assert main.p_study_calibrated == 0.001 and main.study_calibrated == ""
            assert np.isnan(t2.iloc[1].p_study_calibrated) and t2.iloc[1].study_calibrated == ""    # K8 not run
        assert R.ax_study_columns(t, None, {}, None).p_study_calibrated.isna().all()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            n += 1
            print("ok", k)
    print(f"{n} of {n} passed")
