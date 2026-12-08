#!/usr/bin/env python3
"""Tests of amendment A5 (P-4): the synthetic-study grids and the study a v61M run reads. Run: python test_s1_synth.py

The A2 grid "main" must stay as it ran (ids 0-8,799, seeds SEED + 1,000 x id + scenario index); the P-4 grid
"p4_v61m" must hold S4-S7 at N = 200 and 2,000 only, with ids and seeds (pool seeds + 7 included) that never meet the
A2 ones, and must start its longest expected replicates first. A v4B input with magnitude source v61M (A4) reads
SYN_V61M, and only with the registered md5s; other inputs read --syn as before.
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
        for f in ("replicates_partial.jsonl", "amendments.json"):
            (syn / f).write_text(f + "\n")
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


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            n += 1
            print("ok", k)
    print(f"{n} of {n} passed")
