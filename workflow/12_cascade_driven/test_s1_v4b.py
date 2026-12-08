#!/usr/bin/env python3
"""Tests of the amendment-A3 code (v4B runner input, loader branch, runner checks) on fake data only.

The fake rows come from the dry-run fake catalog (s1_fake_catalog.py: synthetic times and magnitudes at v6.1 epicentre
ranks); nothing is read from catalog v4B. The v6.x loader is compared with the code at 342ef82d. The runner guards
(A3.7) are tested on fake files with a scratch private folder and a scratch decision log (cases C1-C4 and D of the
circularity review); the real private registry is read only for its md5 list.
Run: python test_s1_v4b.py   (or pytest -q test_s1_v4b.py)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

import s1_common as C
import s1_v4b_input as VI

HERE = Path(__file__).resolve().parent
FAKE = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/s1/dryrun/fake_catalog.csv")      # read only
TMP = Path(tempfile.mkdtemp(prefix="s1_v4b_test_"))
N_SHIFT_FAKE = 21              # the v4 count of events dated one day early (utils/fix_catalog_v4.py)
INV = HERE.parents[1] / "data/paper_plan/cascade_driven/s1/inventory"


def fake_rows(n_per_seg=150, seed=1):
    """A few hundred fake events of several segments (v6.1 layout)."""
    f = pd.read_csv(FAKE, low_memory=False)
    f = C.PB.assign_segments(f.reset_index(drop=True))
    rng = np.random.default_rng(seed)
    parts = [g.sample(min(n_per_seg, len(g)), random_state=seed) for s, g in f.groupby("seg") if s in C.SIGMA_LOC_V4B]
    f = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)    # not in time order
    f["M"] = np.where(rng.random(len(f)) < 0.01, np.nan, f.M)
    return f


def fake_ingest(f, seed=2):
    """A fake ingest table and a fake source CSV in the v4B column format, 21 source times one day early."""
    rng = np.random.default_rng(seed)
    n = len(f)
    t = pd.to_datetime(f.time, utc=True, format="ISO8601")
    early = np.zeros(n, bool)
    early[rng.choice(n, N_SHIFT_FAKE, replace=False)] = True
    src = pd.DataFrame({"ID": np.arange(1000, 1000 + n), "raw_ID": np.arange(50000, 50000 + n),
                        "datetime": (t - pd.to_timedelta(early.astype(int), unit="D")).dt.strftime(
                            "%Y-%m-%dT%H:%M:%S.%fZ"),
                        "latitude": f.lat, "longitude": f.lon, "depth(km)": f.depth, "magnitude": f.M,
                        "Num_p_picks": rng.integers(1, 12, n), "Num_s_picks": rng.integers(0, 8, n),
                        "spatial_sigma(m)": 3000.0, "detection_value": 0.9})
    new = rng.random(n) < 0.05
    v61flag = np.where(rng.random(n) < 0.01, "explosion", None)
    flag = np.where(v61flag != None, v61flag, np.where(rng.random(n) < 0.01, "msh_test_signal", None))  # noqa: E711
    q = pd.DataFrame({"raw_ID": src.raw_ID, "time": t, "lat": f.lat, "lon": f.lon, "depth_km": f.depth,
                      "magnitude": f.M, "region": f.region, "segment": f.seg, "event_flag_v4b": flag,
                      "v61_event_flag": np.where(new, None, v61flag),
                      "v61_tier": np.where(new, None, rng.choice(["A", "B", "C", "D"], n)),
                      "v61_review_problems": np.where(~new & (rng.random(n) < 0.05), "P1;P3", None),
                      "v61_review_not_earthquake": np.where(new, None, np.where(rng.random(n) < 0.02, "True",
                                                                                 "False")),
                      "above_surface_bsl": rng.random(n) < 0.05, "above_surface_bsf": rng.random(n) < 0.02})
    sp = TMP / f"source_{seed}.csv"
    src.to_csv(sp, index=False, sep=",")
    sp.write_text(sp.read_text().replace(",", ", "))         # the v4B file uses ", "
    return q, sp, new


def derived(seed=2):
    f = fake_rows()
    q, sp, new = fake_ingest(f, seed)
    pq = TMP / f"ingest_{seed}.parquet"
    q.to_parquet(pq)
    out, ck = VI.build(pq, sp, source_md5=None, n_shift=N_SHIFT_FAKE)
    p = TMP / f"input_{seed}.csv"
    out.to_csv(p, index=False)
    return p, out, ck, q


def expect_exit(fn, what):
    try:
        fn()
    except SystemExit as e:
        return str(e)
    raise AssertionError(f"no refusal: {what}")


def test_sigma_table_matches_planning_table():
    t = pd.read_csv(INV / "planning_table.csv")
    for col, tab in (("sigma_loc_med_McC", C.SIGMA_LOC_V4B), ("sigma_loc_med_Mcs", C.SIGMA_LOC_V4B_MCS)):
        want = dict(zip(t.seg, t[col]))
        assert set(want) == set(tab), col
        for s in want:
            assert (np.isnan(want[s]) and np.isnan(tab[s])) or abs(want[s] - tab[s]) < 1e-12, (col, s)
    assert [s for s in C.SIGMA_LOC_V4B_MCS if np.isnan(C.SIGMA_LOC_V4B_MCS[s])] == ["EN", "SOV"]


def test_build_keeps_every_row_and_value():
    p, out, ck, q = derived()
    assert ck["n_rows"] == len(q) and ck["n_time_shifted"] == N_SHIFT_FAKE and ck["segment_mismatches"] == 0
    assert ck["n_pick_counts_missing"] == 0
    assert out.catalog_version.eq("v4B").all() and out.M_type.eq("Mw").all() and out.loc_source.eq("v4B").all()
    assert np.array_equal(np.isnan(out.M), np.isnan(out.ML)) and np.allclose(out.M.dropna(), out.ML.dropna())
    assert out.raw_ID.is_unique and out.ID.is_unique
    o = out.set_index("raw_ID").loc[q.raw_ID]
    assert np.allclose(o.lat, q.lat) and np.allclose(o.depth, q.depth_km)
    assert (o.above_surface.values == (q.above_surface_bsl | q.above_surface_bsf).values).all()
    assert o.tier.isna().values[q.v61_tier.isna().values].all()
    assert (pd.to_datetime(out.time, utc=True, format="ISO8601").diff().dropna() >= pd.Timedelta(0)).all()
    src = VI.read_source(TMP / "source_2.csv").set_index("raw_ID").loc[out.raw_ID]
    assert (out.n_p_picks.values == src.Num_p_picks.values).all() and (out.n_s_picks.values == src.Num_s_picks.values).all()


def real_schema(q, seed=3):
    """The fake ingest in the encodings of the real ingest table (18:24 schema): region_v4B, seg, bool v61_joined,
    a 0/1 double v61_review_not_earthquake, '' for an empty event_flag_v4b and v6.1's own v61_above_surface."""
    rng = np.random.default_rng(seed)
    r = q.rename(columns={"region": "region_v4B", "segment": "seg"}).copy()
    r["v61_joined"] = r.v61_tier.notna()
    r["v61_review_not_earthquake"] = r.v61_review_not_earthquake.map({"True": 1.0, "False": 0.0}).astype(float)
    r["event_flag_v4b"] = r.event_flag_v4b.fillna("")
    r["v61_above_surface"] = rng.random(len(r)) < 0.3          # must not enter the v4B above_surface flag
    return r


def test_build_real_schema():
    f = fake_rows()
    q, sp, new = fake_ingest(f)
    r = real_schema(q)
    pq = TMP / "ingest_real_schema.parquet"
    r.to_parquet(pq)
    out, ck = VI.build(pq, sp, source_md5=None, n_shift=N_SHIFT_FAKE)
    assert ck["ingest_columns"]["region"] == "region_v4B" and ck["ingest_columns"]["segment"] == "seg"
    assert "v61_above_surface" not in ck["above_surface_columns"]
    o = out.set_index("raw_ID").loc[r.raw_ID]
    assert (o.above_surface.values == (r.above_surface_bsl | r.above_surface_bsf).values).all()
    assert (o.v61_status.eq("joined").values == r.v61_joined.values).all()
    assert (o.review_not_earthquake.eq("True").values == (r.v61_review_not_earthquake == 1.0).values).all()
    assert o.review_not_earthquake.isna().values[~r.v61_joined.values].all()
    assert (o.event_flag.isna().values == (r.event_flag_v4b == "").values).all()
    p = TMP / "input_real_schema.csv"
    out.to_csv(p, index=False)
    E = C.load_events(p)
    assert not E.ID.isin(o.ID[o.review_not_earthquake.eq("True")]).any()
    assert not E.ID.isin(o.ID[o.event_flag.notna()]).any()
    bad = r.copy()
    bad.loc[bad.index[0], "v61_review_not_earthquake"] = 2.0
    bad.to_parquet(pq)
    assert "other than 0 and 1" in expect_exit(lambda: VI.build(pq, sp, source_md5=None, n_shift=N_SHIFT_FAKE),
                                               "rne 2.0")


def test_build_refuses_bad_ingest():
    f = fake_rows()
    q, sp, _ = fake_ingest(f, 3)

    def run(qq):
        pq = TMP / "bad.parquet"
        qq.to_parquet(pq)
        return VI.build(pq, sp, source_md5=None, n_shift=N_SHIFT_FAKE)
    bad = q.copy()
    bad.loc[5, "lat"] += 0.01
    assert "lat differs" in expect_exit(lambda: run(bad), "moved epicentre")
    bad = q.copy()
    bad["time"] = pd.to_datetime(read_src_times(sp), utc=True, format="ISO8601")     # fix not applied
    assert "origin times" in expect_exit(lambda: run(bad), "no +1 day fix")
    bad = q.copy()
    bad.loc[bad.index[:3], "segment"] = "XX"
    assert "segment" in expect_exit(lambda: run(bad), "segment mismatch")
    bad = q.drop(columns=["v61_tier"])
    assert "lacks" in expect_exit(lambda: run(bad), "missing column")
    bad = q.copy()
    i = bad.index[bad.v61_event_flag.notna()][0] if bad.v61_event_flag.notna().any() else 0
    bad.loc[i, "v61_event_flag"] = "quarry"
    bad.loc[i, "event_flag_v4b"] = None
    assert "union" in expect_exit(lambda: run(bad), "flag union")
    bad = q.iloc[:-1]
    assert "one to one" in expect_exit(lambda: run(bad), "dropped row")
    assert "md5" in expect_exit(lambda: VI.build(TMP / "bad.parquet", sp, source_md5="0" * 32,
                                                 n_shift=N_SHIFT_FAKE), "source md5")
    assert "n_shift" in expect_exit(lambda: VI.build(TMP / "bad.parquet", sp), "no n_shift")
    s2 = VI.read_source(sp)
    s2.loc[0, "Num_p_picks"] = -1
    sp2 = TMP / "source_negative_picks.csv"
    s2.to_csv(sp2, index=False)
    q.to_parquet(TMP / "bad.parquet")
    assert "non-negative" in expect_exit(lambda: VI.build(TMP / "bad.parquet", sp2, n_shift=N_SHIFT_FAKE), "picks")


def read_src_times(sp):
    s = VI.read_source(sp)
    return s.datetime.astype(str).str.strip().values


def test_loader_v4b_event_set():
    p, out, ck, q = derived(4)
    assert C.catalog_kind(p) == "v4B"
    E = C.load_events(p)
    o = out.copy()
    ok = o.event_flag.isna() & ~o.review_problems.fillna("").str.contains("P1") \
        & ~o.review_not_earthquake.astype(str).str.lower().eq("true") & np.isfinite(o.M)
    nph = o.n_p_picks + o.n_s_picks
    qc = nph >= C.QC_MIN_PHASES_V4B
    assert 0 < qc.sum() < len(o)                              # the fake pick counts exercise both sides
    assert set(E.ID) == set(o.ID[ok & qc])                    # A3.2 rule; no tier filter; new, above-surface kept
    assert E.tier.isna().any() and E.above_surface.astype(str).str.lower().eq("true").any()
    assert E.is_mw.all()
    assert set(C.load_events(p, qc=0).ID) == set(o.ID[ok])                            # K4_noqc
    assert set(C.load_events(p, qc=8).ID) == set(o.ID[ok & (nph >= 8)])               # K4_tierAB on v4B
    E2 = C.load_events(p, tiers=("A", "B", "C"))
    assert set(E2.ID) == set(o.ID[ok & qc & o.tier.isin(["A", "B", "C"])])
    E3 = C.load_events(p, no_above_surface=True)
    assert set(E3.ID) == set(o.ID[ok & qc & ~o.above_surface.astype(bool)])
    E5 = C.load_events(p, shared_only=True)                                          # K_shared
    assert set(E5.ID) == set(o.ID[ok & qc & o.v61_status.eq("joined")]) and len(E5) < len(E)
    E4 = C.load_events(p, ml_only=True)
    assert (~E4.is_mw).all() and np.allclose(E4.M, E.M)
    seg = E[E.seg.isin(list(C.SIGMA_LOC_V4B))]
    assert np.allclose(seg.sigma_loc_McC, seg.seg.map(C.SIGMA_LOC_V4B))
    assert np.allclose(seg.sigma_loc_Mcs, seg.seg.map(C.SIGMA_LOC_V4B_MCS), equal_nan=True)
    bad = out.drop(columns=["n_p_picks"])
    bad.to_csv(TMP / "no_picks.csv", index=False)
    assert "lacks" in expect_exit(lambda: C.load_events(TMP / "no_picks.csv"), "input without pick counts")
    v6 = TMP / "v61_layout_fake.csv"
    if not v6.exists():
        test_v6_path_unchanged()
    for kw in (dict(qc=0), dict(shared_only=True), dict(no_above_surface=True)):
        assert "v4B input only" in expect_exit(lambda: C.load_events(v6, **kw), kw)


def test_make_seg_v4b_sigma_and_id_order():
    p, out, ck, q = derived(5)
    E = C.load_events(p, keep_nomag=False)
    ep, gp = pd.read_csv(INV / "epochs.csv"), pd.read_csv(INV / "gaps.csv")
    s = E.seg.value_counts().index[0]
    for scale in (1.0, 2.0):
        sg = C.make_seg(E, s, Mc=float(np.nanmin(E.M)), ep_tab=ep, gap_tab=gp, err_scale=scale)
        assert np.allclose(sg.herr, C.SIGMA_LOC_V4B[s] * scale)
        assert abs(sg.sigma_lookup - C.SIGMA_LOC_V4B[s] * scale) < 1e-12
        sg2 = C.make_seg(E, s, Mc=float(np.nanmin(E.M)), ep_tab=ep, gap_tab=gp, err_scale=scale, sigma_run="Mcs")
        assert np.allclose(sg2.herr, C.SIGMA_LOC_V4B_MCS[s] * scale)
        assert abs(sg2.sigma_lookup - C.SIGMA_LOC_V4B_MCS[s] * scale) < 1e-12
    t_of = E.set_index("ID").tday
    assert np.allclose(t_of.loc[sg.ids].values, sg.t)          # ids follow the Seg time order (K6)
    # a segment without a v6.1 median at Mc_s (EN, SOV): tests use the Mc_C value, the lookup is NaN
    En = E[E.seg == s].copy()
    En["seg"] = "EN"
    En["sigma_loc_McC"], En["sigma_loc_Mcs"] = C.SIGMA_LOC_V4B["EN"], np.nan
    sg3 = C.make_seg(En, "EN", Mc=float(np.nanmin(En.M)), ep_tab=ep, gap_tab=gp, sigma_run="Mcs")
    assert np.allclose(sg3.herr, C.SIGMA_LOC_V4B["EN"]) and np.isnan(sg3.sigma_lookup)


def _old_common():
    """s1_common.py as committed at 342ef82d (before A3), loaded with this folder's imports."""
    src = subprocess.run(["git", "-C", str(HERE), "show", "342ef82d:workflow/12_cascade_driven/s1_common.py"],
                         capture_output=True, text=True, check=True).stdout
    src = src.replace("HERE = Path(__file__).resolve().parent", f"HERE = Path({str(HERE)!r})")
    m = types.ModuleType("s1_common_342ef82d")
    m.__file__ = str(HERE / "s1_common_342ef82d.py")
    exec(compile(src, m.__file__, "exec"), m.__dict__)
    return m


def test_v6_path_unchanged():
    old = _old_common()
    f = fake_rows(300, seed=9)
    f = f[list(pd.read_csv(FAKE, nrows=0).columns)].copy()
    f[["event_flag", "review_problems"]] = f[["event_flag", "review_problems"]].astype(object)
    f.loc[f.index[::17], "tier"] = "D"
    f.loc[f.index[::23], "event_flag"] = "explosion"
    f.loc[f.index[::29], "review_problems"] = "P1"
    f.loc[f.index[::31], "M_type"] = "Mw"
    p = TMP / "v61_layout_fake.csv"
    f.to_csv(p, index=False)
    assert C.catalog_kind(p) == "v6"
    for kw in ({}, dict(tiers=("A", "B")), dict(ml_only=True), dict(keep_nomag=True)):
        a, b = C.load_events(p, **kw), old.load_events(p, **kw)
        assert list(a.columns) == list(b.columns) and a.equals(b), kw
    E = C.load_events(p)
    ep = pd.read_csv(HERE.parents[1] / "data/paper_plan/cascade_driven/s1/inventory/epochs.csv")
    gp = pd.read_csv(HERE.parents[1] / "data/paper_plan/cascade_driven/s1/inventory/gaps.csv")
    s = E.seg.value_counts().index[0]
    a = C.make_seg(E, s, Mc=float(np.nanmin(E.M)), ep_tab=ep, gap_tab=gp)
    b = old.make_seg(E, s, Mc=float(np.nanmin(E.M)), ep_tab=ep, gap_tab=gp)
    for k in ("t", "M", "x", "y", "herr", "is_target", "is_mw"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    assert sorted(a.ids) == sorted(b.ids)                     # same events; only the K6 id order is fixed


class Private:
    """A scratch private folder and decision log for the runner guards (the real ones are never written)."""

    def __init__(self, R, name):
        self.R, self.dir = R, TMP / name
        (self.dir / "input").mkdir(parents=True, exist_ok=True)
        self.log = self.dir / "DECISIONS.md"
        self.keep = (R.V4B_PRIVATE, R.DECISION_LOG)

    def __enter__(self):
        self.R.V4B_PRIVATE, self.R.DECISION_LOG = self.dir, self.log
        return self

    def __exit__(self, *a):
        self.R.V4B_PRIVATE, self.R.DECISION_LOG = self.keep


def make_fake(name, seed=7):
    """A small fake file in the v4B layout with the marker column and sidecar, as s1_fake_catalog.py writes them."""
    p, out, ck, q = derived(seed)
    d = TMP / "fakes"
    d.mkdir(exist_ok=True)
    path = d / name
    out.assign(**{C.FAKE_COL: C.FAKE_VALUE}).to_csv(path, index=False)
    C.fake_sidecar(path).write_text(json.dumps(dict(fake=True, md5=C.md5(path))))
    return path


DECL = ("- S1-headline: v6.3, once it passes G2\n- S1-fallback: if v6.3 fails G2, S1 waits\n"
        "- v4B-promotion: never\n")


def go_entry(did, option="B", status="adopted, 2026-12-08 09:00 PST, PI", decl=DECL, go=None):
    """A fake decision-log entry in the CF3 form (never written into the real log)."""
    line = go if go is not None else f"- S1-v4B: GO option={option}\n"
    return f"### {did} S1 on catalog v4B under amendment A3 ({status})\nThe PI's answer to Q3.\n{line}{decl}"


def test_pi_decision_ids():
    import s1_run as R
    log = TMP / "DECISIONS_test.md"
    log.write_text("# Decision log (test)\n" + go_entry("D-B901") +
                   "### D-B902 Run S1 on v4B (proposed)\nS1 v4B.\n"
                   "### D-B903 Atlas shows v4B (adopted, 2026-12-08 09:00 PST, PI)\nv4B on the atlas.\n"
                   "### D-B904 S1 on v4B (adopted, 2026-12-08 09:00 PST, lead)\nS1 v4B.\n")
    assert R.pi_decision_problems("D-B901", log) == []
    for did, why in (("D-B902", "adopted"), ("D-B903", "S1 and v4B"), ("D-B904", "adopted"),
                     ("D-B905", "not a header"), ("D-B90", "D-Bnnn"), ("anything", "D-Bnnn"),
                     ("", "no --pi-decision")):
        bad = R.pi_decision_problems(did, log)
        assert bad and why in bad[0], (did, bad)
    for did in ("D-B123", "D-B158", "D-B163"):       # the real log, read only: none of these is a go for S1 on v4B
        assert R.pi_decision_problems(did), did


def test_dry_run_guard():
    """Cases C1, C3 and C4 of the circularity review: a dry run reads marked fake files only."""
    import s1_run as R
    with Private(R, "priv_dry") as P:
        ok = make_fake("fake_v4b_ok.csv")
        assert R.dry_run_guard(ok, C.md5(ok)) == []
        real = P.dir / "input" / R.V4B_INPUT_NAME                    # C1: the real-looking input
        pd.read_csv(ok).drop(columns=[C.FAKE_COL]).to_csv(real, index=False)
        (P.dir / "input" / "input_meta.json").write_text("{}")
        bad = R.dry_run_guard(real, C.md5(real))
        for why in ("'fake'", "sidecar", C.FAKE_COL, "input_meta.json"):
            assert any(why in x for x in bad), (why, bad)
        c3 = TMP / "fakes" / "fake_copy_of_input.csv"               # C3: a copy whose name says fake
        shutil.copy(real, c3)
        bad = R.dry_run_guard(c3, C.md5(c3))
        assert any("sidecar" in x for x in bad) and any(C.FAKE_COL in x for x in bad)
        (P.dir / "input" / "MD5SUMS").write_text(f"{C.md5(ok)}  {R.V4B_INPUT_NAME}\n")   # C4: a registered md5
        assert any("registered real input" in x for x in R.dry_run_guard(ok, C.md5(ok)))
        (P.dir / "input" / "MD5SUMS").unlink()
        t = pd.read_csv(ok)
        t.loc[0, C.FAKE_COL] = "real"
        f2 = TMP / "fakes" / "fake_bad_marker.csv"
        t.to_csv(f2, index=False)
        C.fake_sidecar(f2).write_text(json.dumps(dict(fake=True, md5=C.md5(f2))))
        assert any("every row" in x for x in R.dry_run_guard(f2, C.md5(f2)))
        C.fake_sidecar(f2).write_text(json.dumps(dict(fake=True, md5="0" * 32)))       # sidecar of another file
        assert any("does not mark" in x for x in R.dry_run_guard(f2, C.md5(f2)))
    v61 = Path(R.V61)                                                # the v6.1 release md5s are registered
    assert any(v.endswith(v61.name) for v in R.md5s_in(v61.parent / "MD5SUMS").values())


def test_real_run_preflight():
    """Cases A and B: a real v4B run needs the PI's adopted decision and the committed input of s1_v4b/input/."""
    import s1_run as R
    with Private(R, "priv_real") as P:
        P.log.write_text(go_entry("D-B901"))
        p, out, ck, q = derived(6)
        inp = P.dir / "input"
        real = inp / R.V4B_INPUT_NAME
        shutil.copy(p, real)
        m = C.md5(real)
        src = TMP / "source_6.csv"
        reg = dict(source=str(src), source_md5=C.md5(src), n_shift=N_SHIFT_FAKE, withdrawn_inputs={"0" * 32: "trial"})
        (P.dir / "A3_registry.json").write_text(json.dumps(reg))
        (inp / "MD5SUMS").write_text(f"{m}  {R.V4B_INPUT_NAME}\n")
        meta = dict(derived_md5=m, source=str(src), source_md5=C.md5(src), n_rows=len(out), script_uncommitted=False,
                    code_commit="c" * 40)
        (inp / "input_meta.json").write_text(json.dumps(meta))

        def go(md5=m, did="D-B901", head="c" * 40, cat=real, out_dir=TMP / "out_real"):
            return R.v4b_preflight(cat, md5, False, did, out_dir, head=head)
        assert go() == []
        assert any("--pi-decision" in x for x in go(did=""))          # case A
        assert go(did="x") and go(did="D-B123")                       # case B: any string is refused
        for k, v, why in (("script_uncommitted", True, "uncommitted"), ("code_commit", "d" * 40, "HEAD"),
                          ("derived_md5", "0" * 32, "derived_md5"), ("n_rows", 1, "rows")):
            (inp / "input_meta.json").write_text(json.dumps(dict(meta, **{k: v})))
            assert any(why in x for x in go()), k
        (inp / "input_meta.json").write_text(json.dumps(meta))
        assert any("is not the md5" in x for x in go(md5="1" * 32))
        (inp / "MD5SUMS").write_text(f"{'0' * 32}  {R.V4B_INPUT_NAME}\n")
        assert any("withdrawn" in x for x in go(md5="0" * 32))
        (inp / "MD5SUMS").write_text(f"{m}  {R.V4B_INPUT_NAME}\n")
        assert any("reads" in x for x in go(cat=p, md5=C.md5(p)))     # a copy elsewhere
        assert any("git work tree" in x for x in go(out_dir=HERE / "not_made_yet" / "run"))
        (P.dir / "A3_registry.json").write_text(json.dumps(dict(reg, source_md5="f" * 32)))
        assert any("source catalog" in x for x in go())
        assert R.v4b_preflight(real, m, True, "", TMP / "o2") == []    # dry run: the output folder here only


def test_cf3_pi_go():
    """CF3 (review N1): only an adopted entry with one line 'S1-v4B: GO option=B|D' and the three declarations of
    A3.1 is a go. Case B4 (an adopted option-A entry naming S1 and v4B), options C and E, stop, malformed or doubled
    GO lines, missing declarations, proposed entries and later entries are refused. Scratch logs only."""
    import s1_run as R
    log = TMP / "DECISIONS_cf3.md"

    def problems(text, did="D-B911"):
        log.write_text("# Decision log (test)\n" + text)
        return R.pi_go(did, log)

    bad, go = problems(go_entry("D-B911", "B"))
    assert bad == [] and go["option"] == "B" and go["segments"] == "all testable segments", (bad, go)
    assert go["declarations"] == {"S1-headline": "v6.3, once it passes G2", "S1-fallback": "if v6.3 fails G2, S1 waits",
                                  "v4B-promotion": "never"}, go
    bad, go = problems(go_entry("D-B911", go="S1-v4B: GO option=D\n"))                 # plain line, option D
    assert bad == [] and go["option"] == "D" and go["segments"] == ["AX", "MSH"], (bad, go)
    b4 = ("### D-B911 S1 on catalog v4B: no real-data run before the v6.3 primary (adopted, 2026-12-08 09:00 PST, PI)"
          "\nOption A of the PI question: S1 on v4B waits; v4B runs later as a catalog-version comparison.\n" + DECL)
    for text, why in (
            (b4, "no GO line"),                                                         # B4 as the review wrote it
            (go_entry("D-B911", "A"), "option A"),                                       # B4 with a GO line for A
            (go_entry("D-B911", "E"), "sealed mode"),
            (go_entry("D-B911", "C"), "option C"),
            (go_entry("D-B911", "F"), "not an option"),
            (go_entry("D-B911", go="- S1-v4B: STOP\n"), "not a GO line"),
            (go_entry("D-B911", go="- S1-v4B: stop, no run\n"), "not a GO line"),
            (go_entry("D-B911", go="- s1-v4b: GO option=B\n"), "not a GO line"),
            (go_entry("D-B911", go="- S1-v4B: GO option=B, D\n"), "not a GO line"),
            (go_entry("D-B911", go="- S1-v4B: go option=b\n"), "not a GO line"),
            (go_entry("D-B911", go="- S1-v4B : GO option=B\n"), "not a GO line"),
            (go_entry("D-B911", go="- S1-v4B: GO option=B\n- S1-v4B: GO option=B\n"), "exactly one GO line"),
            (go_entry("D-B911", go="- S1-v4B: GO option=B\n- S1-v4B: GO option=D\n"), "exactly one GO line"),
            (go_entry("D-B911", go="The line S1-v4B: GO option=A was not chosen.\n- S1-v4B: GO option=B\n"),
             "exactly one GO line"),
            (go_entry("D-B911", decl=""), "S1-headline"),
            (go_entry("D-B911", decl=DECL.replace("- S1-fallback: if v6.3 fails G2, S1 waits\n", "")), "S1-fallback"),
            (go_entry("D-B911", decl=DECL.replace("never", "")), "v4B-promotion"),
            (go_entry("D-B911", decl=DECL + "- S1-headline: v4B\n"), "S1-headline"),
            (go_entry("D-B911", status="proposed, 2026-12-08 09:00 PST"), "adopted"),     # a proposed entry
            (go_entry("D-B911", status="adopted, 2026-12-08 09:00 PST, lead"), "adopted"),
            (go_entry("D-B911", status="adopted, 2026-12-08 09:00 PST, PI) (superseded by D-B912"), "superseded"),
            (go_entry("D-B911") + "### D-B912 Atlas (adopted, 2026-12-08 10:00 PST, PI; supersedes D-B911)\nx\n",
             "superseded"),
            (go_entry("D-B911") + go_entry("D-B912", "D", status="proposed"), "later entry"),
            (go_entry("D-B911") + go_entry("D-B912", go="- S1-v4B: STOP\n"), "later entry"),
            (go_entry("D-B911") + go_entry("D-B911"), "header 2 times")):
        bad, go = problems(text)
        assert bad and go == {} and any(why in x for x in bad), (why, bad)
    bad, go = problems(go_entry("D-B910", "D", status="proposed") + go_entry("D-B911", "B"))   # earlier proposal: ok
    assert bad == [] and go["option"] == "B", bad
    bad, go = problems(go_entry("D-B911", "D", status="proposed") + go_entry("D-B912", "B"), did="D-B911")
    assert any("adopted" in x for x in bad), bad                                       # a GO line in a proposed entry
    assert "sealed mode" in R.GO_REFUSED["E"] and set(R.GO_SEGMENTS) == {"B", "D"}


def test_cf3_option_d_segments():
    """CF3: option D runs the known-answer segments AX and MSH only, in both runs, and per-segment tables keep their
    rows only; the decision code runs on them (tiny Monte Carlo sizes, fake data)."""
    import s1_run as R
    p, out, ck, q = derived(11)
    od = TMP / "setting_cf3"
    (od / "inventory").mkdir(parents=True, exist_ok=True)
    for f in ("epochs.csv", "gaps.csv"):
        shutil.copy(INV / f, od / "inventory" / f)
    spec = dict(n1_min=30)                         # the fake has about 150 events per segment
    keep = R.ONLY_SEGS
    try:
        R.ONLY_SEGS = None
        S = R.Setting(p, spec, od)
        full = {run: [s for s, _ in S.segments(run)] for run in ("uniform", "segment")}
        assert len(set(full["uniform"]) - {"AX", "MSH"}) >= 3 and {"AX", "MSH"} <= set(full["uniform"]), full
        R.ONLY_SEGS = R.GO_SEGMENTS["D"]
        for run in ("uniform", "segment"):
            got = [s for s, _ in S.segments(run)]
            assert set(got) <= {"AX", "MSH"} and set(got) == set(full[run]) & {"AX", "MSH"}, (run, got)
            assert got or run == "segment", (run, got)          # the small fake: few segments reach Mc_s
        assert set(R.seg_rows(S.mct).seg) == {"AX", "MSH"} and len(R.seg_rows(S.mct)) < len(S.mct)
        sizes = dict(B1=5, B2=5, N_REFIT2=3, N_CALIB=2, B_CALIB=3)
        Rr, S2 = R.run_setting("v4B_main", spec, p, od, sizes, 2, None, 0)
        assert {"AX", "MSH"} <= set(Rr.seg) <= {"AX", "MSH"} and "uniform" in set(Rr.run), Rr[["run", "seg"]]
        d_syn, am, P = R.load_study(R.SYN)
        ch = R.primary_choice(Rr)
        assert set(ch.values()) == {"segment"}, ch          # 3.4 needs evidence segments: the segment run (CF3)
        d, G, res, ext = R.verdict_of(Rr, d_syn, am, P)
        assert "verdict" in res and (d is None or set(d.seg) <= {"AX", "MSH"}), res
    finally:
        R.ONLY_SEGS = keep
    assert R.ONLY_SEGS is None


def test_cf3_cli():
    """CF3: --dry-run-option is for a v4B dry run only, takes B or D, and E does not exist."""
    ok = make_fake("fake_cf3_cli.csv")
    rc, txt = run_cli(ok, "--dry-run-option", "D")                    # a real run: the option comes from the log
    assert rc != 0 and "--dry-run-option is for a dry run" in txt, txt[-400:]
    rc, txt = run_cli(ok, "--dry-run", "--dry-run-option", "E")
    assert rc != 0 and "invalid choice" in txt, txt[-400:]
    rc, txt = run_cli(ok, "--dry-run", "--dry-run-option", "D")
    assert "refusing a dry run" not in txt and "CF3" not in txt and ("preflight ok" in txt or "uncommitted" in txt), \
        txt[-400:]
    assert not (TMP / "cli_out").exists()


def test_cf3_error_lines_labelled():
    """Label fix (EL-031): the message or traceback ending a failed v4B run carries the label; v6 runs are unchanged."""
    import contextlib
    import io
    import s1_run as R

    def fail_exit():
        raise SystemExit("ETAS known-answer recovery failed")

    def fail_error():
        raise ValueError("boom")
    keep = R.LABEL
    try:
        R.LABEL = C.V4B_LABEL
        try:
            R.labelled(fail_exit)
            raise AssertionError("no exit")
        except SystemExit as e:
            assert str(e.code).startswith(C.V4B_LABEL + ": ETAS"), e.code
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            try:
                R.labelled(fail_error)
                raise AssertionError("no exit")
            except SystemExit as e:
                assert e.code == 1
        lines = err.getvalue().splitlines()
        assert lines and all(x.startswith(C.V4B_LABEL + ": ") for x in lines) and "ValueError: boom" in lines[-1]
        R.LABEL = ""
        for fn, exc in ((fail_exit, SystemExit), (fail_error, ValueError)):
            try:
                R.labelled(fn)
                raise AssertionError("no exception")
            except exc as e:
                assert C.V4B_LABEL not in str(e)
    finally:
        R.LABEL = keep


def test_v4b_lookalike():
    """Case D: a v4B file without catalog_version is not taken for a v6 catalog."""
    import s1_run as R
    with Private(R, "priv_look") as P:
        p, out, ck, q = derived(8)
        d1 = TMP / "no_version.csv"
        out.drop(columns=["catalog_version"]).to_csv(d1, index=False)
        assert C.catalog_kind(d1) == "v6" and "v4B columns" in R.v4b_lookalike(d1, C.md5(d1))
        d2 = TMP / "no_version_no_cols.csv"
        out.drop(columns=["catalog_version", "v61_status", "n_p_picks", "n_s_picks"]).to_csv(d2, index=False)
        assert "loc_source" in R.v4b_lookalike(d2, C.md5(d2))
        d3 = TMP / "no_marks.csv"
        out.drop(columns=["catalog_version", "v61_status", "n_p_picks", "n_s_picks"]).assign(
            loc_source="nll3d").to_csv(d3, index=False)
        assert R.v4b_lookalike(d3, C.md5(d3)) == ""
        (P.dir / "input" / "MD5SUMS").write_text(f"{C.md5(d3)}  {R.V4B_INPUT_NAME}\n")
        assert "md5" in R.v4b_lookalike(d3, C.md5(d3))
    v6 = TMP / "v61_layout_fake.csv"
    if not v6.exists():
        test_v6_path_unchanged()
    assert R.v4b_lookalike(v6, C.md5(v6)) == ""


def run_cli(cat, *extra):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-B", str(HERE / "s1_run.py"), "--catalog", str(cat), "--md5", C.md5(cat),
                        "--out", str(TMP / "cli_out"), "--preflight-only", *extra], capture_output=True, text=True,
                       cwd=HERE, env=env)
    return r.returncode, r.stdout + r.stderr


def test_runner_cli_refusals():
    """s1_run.py itself (not run_s1.sh) refuses cases C1, C3 and D before writing anything."""
    p, out, ck, q = derived(9)
    d = TMP / "cli"
    d.mkdir(exist_ok=True)
    real = d / "v4B_s1_input.csv"
    out.to_csv(real, index=False)
    rc, txt = run_cli(real, "--dry-run")                               # C1
    assert rc != 0 and "refusing a dry run" in txt and "'fake'" in txt, txt[-400:]
    c3 = d / "fake_v4B_s1_input.csv"                                   # C3
    shutil.copy(real, c3)
    rc, txt = run_cli(c3, "--dry-run")
    assert rc != 0 and "refusing a dry run" in txt and "sidecar" in txt, txt[-400:]
    d1 = d / "no_version.csv"                                          # D
    out.drop(columns=["catalog_version"]).to_csv(d1, index=False)
    rc, txt = run_cli(d1)
    assert rc != 0 and "no catalog_version column" in txt, txt[-400:]
    ok = make_fake("fake_cli_ok.csv")                                  # a marked fake passes the guards
    rc, txt = run_cli(ok, "--dry-run")
    assert "refusing a dry run" not in txt and ("preflight ok" in txt or "uncommitted changes" in txt), txt[-400:]
    assert not (TMP / "cli_out").exists()


def test_cf4b_segment_axes_preflight():
    """CF4b (CF4 review F9): with the v2 axes file missing or another axes set named, pb_common would use the PB2002
    traces with no error; the runner refuses before writing anything, a real run and a dry run alike."""
    import s1_run as R
    st = R.segment_axes_state()
    assert st["problems"] == [] and st["axes"] == "v2" and st["md5"], st         # this checkout has the v2 file
    real = TMP / "cf4b_real.csv"
    derived(9)[1].to_csv(real, index=False)
    ok = make_fake("fake_cf4b.csv")
    env0 = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cases = [(dict(PB_AXES_FILE=str(TMP / "no_such_axes.csv")), "PB2002 traces"),
             (dict(PB_AXES="pb2002"), "uses the v2 axes"),
             (dict(PB_AXES_FILE=str(C.PB.AXES_FILES["v2proposal"])), "is not the adopted v2 axes file")]
    for extra, msg in cases:
        for cat, flags in ((real, ()), (ok, ("--dry-run",))):
            out = TMP / "cf4b_out"
            r = subprocess.run([sys.executable, "-B", str(HERE / "s1_run.py"), "--catalog", str(cat), "--md5",
                                C.md5(cat), "--out", str(out), "--preflight-only", *flags], capture_output=True,
                               text=True, cwd=HERE, env=dict(env0, **extra))
            txt = r.stdout + r.stderr
            assert r.returncode != 0 and "refusing to run (CF4b)" in txt and msg in txt, (extra, flags, txt[-400:])
            assert not out.exists()
    r = subprocess.run([sys.executable, "-B", str(HERE / "s1_run.py"), "--catalog", str(ok), "--md5", C.md5(ok),
                        "--out", str(TMP / "cf4b_out"), "--preflight-only", "--dry-run"], capture_output=True,
                       text=True, cwd=HERE, env=env0)
    assert "CF4b" not in r.stdout + r.stderr, (r.stdout + r.stderr)[-400:]   # the adopted file passes


def test_exp_condition_and_q95_status():
    """A3.5: a missing threshold or call is NOT COMPUTABLE and never meets the out-group condition of 10.5."""
    import s1_decide as D
    import s1_run as R

    def d_of(p, q95, testable=True):
        return D.segment_calls(pd.DataFrame([dict(test="T1", seg="EXP", role="outgroup", testable=testable,
                                                  undetermined=False, p=p, q95_ref=q95)]))
    assert R.exp_condition(d_of(0.9, 0.5)) == "CASCADE-CONSISTENT"
    assert R.exp_condition(d_of(0.3, 0.5)) == "not CASCADE-CONSISTENT"
    for d in (d_of(0.9, np.nan), d_of(0.9, 0.5, testable=False), d_of(0.9, 0.5).iloc[0:0]):
        assert R.exp_condition(d).startswith("NOT COMPUTABLE")
    res = dict(verdict="SUPPORTS BOTH", h_driven_falsified=False, h_cascade_falsified=False, h_driven="supported",
               h_cascade="supported")
    title = "cold boundaries behave as cascades; hot boundaries are driven"
    for st, want in (("not CASCADE-CONSISTENT", True), ("NOT COMPUTABLE (x)", False), ("CASCADE-CONSISTENT", False)):
        assert (D.permitted_claim(res, False, True, st != "not CASCADE-CONSISTENT") == title) == want
    syn = object()
    assert "no v6.1 sigma" in R.q95_status(pd.Series(dict(sigma_loc_med=np.nan)), np.nan, syn)
    assert "1.3 km" in R.q95_status(pd.Series(dict(sigma_loc_med=1.31)), np.nan, syn)
    r = pd.Series(dict(sigma_loc_med=0.5))
    assert "no synthetic cell" in R.q95_status(r, np.nan, syn) and R.q95_status(r, 0.4, syn) == "ok"
    assert "no synthetic study" in R.q95_status(r, np.nan, None)


def test_seed_spread_flags_and_fragile():
    """A3.8: calls within 2 SD of a threshold are flagged (F7); inert controls leave the FRAGILE denominator (F5)."""
    import s1_decide as D
    import s1_run as R
    sizes = dict(B1=999, B2=999)
    rows = [dict(test="T1", seg=s, role=r, testable=True, undetermined=False, p=p, q95_ref=q, run="segment",
                 stopped=True) for s, r, p, q in (("BL", "hot", 0.02, np.nan), ("GR", "hot", 0.30, np.nan),
                                                 ("JR", "hot", 0.60, np.nan), ("GP", "cold", 0.45, 0.43),
                                                 ("MFZ", "cold", 0.95, 0.43))]
    nt = R.near_threshold(D.segment_calls(pd.DataFrame(rows)), sizes)
    assert set(zip(nt.seg, nt.threshold)) == {("GP", "CASCADE-CONSISTENT"), ("BL", "DRIVEN")}, nt
    assert abs(R.p_sd(pd.Series(dict(test="T2", p=0.5, B=100)), sizes) - 0.05) < 1e-12
    assert abs(R.p_sd(pd.Series(dict(test="T1", p=0.45, stopped=True)), sizes) - 0.45 * np.sqrt(0.55 / 20)) < 1e-12
    K = pd.DataFrame(dict(control=["K8_largest_out", "K3_s060", "K6_df10", "K3_obs_hi", "K2_n100", "K9_window",
                                   "K4_noqc"], differs=[False, False, False, False, True, False, False],
                          newly_not_testable=[""] * 7))
    assert R.fragile_of(K, R.V4B_INERT) == (True, 3) and R.fragile_of(K, ()) == (False, 6)
    assert set(R.V4B_INERT) == {"K3_ml_only", "K3_s060", "K3_s075", "K3_Mt25", "K3_Mt40", "K3_obs_hi", "K3_obs_lo",
                                "K6_eta_minus", "K6_eta_plus", "K6_df10", "K6_df13", "K6_df20"}
    assert set(R.V4B_INERT) <= set(R.CONTROLS) | set(R.V4B_CONTROLS)


def test_window_diagnostic():
    """A3.8 (S8): new and missing events per T1 window above the 95th percentile of the null maximum."""
    import s1_run as R
    f = pd.read_csv(FAKE, low_memory=False)
    f = C.PB.assign_segments(f.reset_index(drop=True))
    bl = f[f.seg == "BL"].head(4)
    out = TMP / "wd"
    (out / "runs" / "v4B_main").mkdir(parents=True, exist_ok=True)
    t0 = 1000.0
    rec = dict(run="uniform", seg="BL", Mc=2.0, rows=[dict(test="T1", Smax_null_q95=10.0)],
               fit=dict(top_windows=[dict(LR=12.0, t0=t0, t1=t0 + 3, n=40, excess=20, dur=3.0),
                                     dict(LR=5.0, t0=t0 + 50, t1=t0 + 51, n=10, excess=3, dur=1.0)]))
    (out / "runs" / "v4B_main" / "uniform_BL.json").write_text(json.dumps(rec))
    E0 = pd.DataFrame(dict(seg=["BL"] * 5 + ["GR"], tday=[t0 + 0.5, t0 + 1, t0 + 2.9, t0 + 3.5, t0 + 1, t0 + 1],
                           M=[1.5, 2.5, 2.0, 3.0, 3.0, 3.0],
                           v61_status=["not evaluated", "not evaluated", "joined", "not evaluated", "joined",
                                       "not evaluated"]))
    S = types.SimpleNamespace(E0=E0)
    day = [str(C.EPOCH + pd.Timedelta(days=x)) for x in (t0 + 1, t0 + 2, t0 + 10, t0 + 1)]
    V = pd.DataFrame(dict(raw_ID=[1, 2, 3, 4], time=day, lat=bl.lat.values, lon=bl.lon.values, depth=bl.depth.values,
                          region=bl.region.values, v4_time=day, v4_lat=bl.lat.values, v4_lon=bl.lon.values,
                          v4_depth=bl.depth.values))
    V.loc[1, ["lat", "lon", "time"]] = np.nan                    # not located in v6.1: the v4 position is used
    vp, cp = TMP / "v61_fake.csv", TMP / "cat_fake.csv"
    V.to_csv(vp, index=False)
    pd.DataFrame(dict(raw_ID=[4, 99])).to_csv(cp, index=False)    # raw_ID 4 is in the v4B file: not missing
    keep = R.MAIN
    R.MAIN = "v4B_main"
    try:
        W = R.window_diagnostic(out, None, S, None, dry_run=True)
        assert len(W) == 1 and W.n_new.iloc[0] == 2 and W.n_new_ge_Mc.iloc[0] == 1 and np.isnan(W.n_v4_missing.iloc[0])
        W = R.window_diagnostic(out, cp, S, vp, dry_run=False)
        assert W.n_v4_missing.iloc[0] == 2, W
    finally:
        R.MAIN = keep


def test_k3_recording_class():
    """A3.3: K3_obs_hi and K3_obs_lo shift the moment on the ocean-bottom segments only, 0 at M 2.0."""
    import s1_run as R
    import s1_tests as TS
    for nm, d0, mt in (("K3_obs_hi", 0.6, 3.5), ("K3_obs_lo", -0.7, 4.0)):
        cv = R.V4B_CONTROLS[nm]["conv"]
        M = np.array([2.0, mt, mt + 1.0])
        assert np.allclose(TS.mw_from_m(M, np.zeros(3, bool), **cv) - M, [0.0, d0, d0])
        assert np.allclose(TS.mw_from_m(M, np.ones(3, bool), **cv), M)       # Mw reading: unchanged
    p, out, ck, q = derived(10)
    od = TMP / "setting_out"
    (od / "inventory").mkdir(parents=True, exist_ok=True)
    for f in ("epochs.csv", "gaps.csv"):
        shutil.copy(INV / f, od / "inventory" / f)
    S = R.Setting(p, R.V4B_CONTROLS["K3_obs_hi"], od)
    obs = S.E0.seg.isin(C.OBS_SEGMENTS)
    assert obs.any() and (~obs).any() and (~S.E0.is_mw[obs]).all() and S.E0.is_mw[~obs].all()
    assert R.Setting(p, {}, od).E0.is_mw.all()


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    bad = 0
    for t in tests:
        try:
            t()
            print("OK  ", t.__name__)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print("FAIL", t.__name__, repr(e)[:400])
    print("ALL OK" if not bad else f"{bad} FAILED")
    return bad == 0


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
