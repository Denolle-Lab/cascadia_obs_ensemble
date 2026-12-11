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
    # A4: the joined v6.1 magnitude of the same detection (another scale: v4B M - 0.3 + noise; 3 % of joined rows
    # without one; 3 % read as Mw from a tensor), its v6.1 ID and depth, and the R2 segment of the ingest
    m61 = np.round(f.M.to_numpy(float) - 0.3 + rng.normal(0, 0.15, n), 2)
    m61[new | (rng.random(n) < 0.03)] = np.nan
    mt61 = np.where(np.isnan(m61), None, np.where(rng.random(n) < 0.03, "Mw", "ML"))
    q["v61_ID"] = np.where(new, np.nan, 700000.0 + np.arange(n))
    q["v61_M"], q["v61_M_type"] = m61, mt61
    q["v61_depth"] = np.where(new, np.nan, f.depth.to_numpy(float) + rng.normal(0, 3.0, n))
    q["seg_R2"] = np.where(rng.random(n) < 0.1, "OC", f.seg.to_numpy())
    v61 = pd.DataFrame({"ID": q.v61_ID[~new].astype("int64"), "M": m61[~new], "M_type": mt61[~new]})
    v61["ML"] = np.where(v61.M_type.eq("Mw"), v61.M - 0.2, v61.M)
    v61 = pd.concat([v61, pd.DataFrame({"ID": [1, 2], "M": [1.0, np.nan], "M_type": ["ML", None], "ML": [1.0, 0.5]})])
    v61.to_csv(TMP / f"v61_release_{seed}.csv", index=False)
    sp = TMP / f"source_{seed}.csv"
    src.to_csv(sp, index=False, sep=",")
    sp.write_text(sp.read_text().replace(",", ", "))         # the v4B file uses ", "
    return q, sp, new


def derived(seed=2, magnitude=C.MAG_V4BM):
    f = fake_rows()
    q, sp, new = fake_ingest(f, seed)
    pq = TMP / f"ingest_{seed}.parquet"
    q.to_parquet(pq)
    out, ck = VI.build(pq, sp, source_md5=None, n_shift=N_SHIFT_FAKE, magnitude=magnitude,
                       v61=TMP / f"v61_release_{seed}.csv")
    p = TMP / f"input_{seed}{'_' + magnitude if magnitude != C.MAG_V4BM else ''}.csv"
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
    """A scratch private folder and decision log for the runner guards (the real ones are never written). v61: a fake
    v6.1 release file that stands for the registered one (s1_run.V61 and V61_MD5) inside the block."""

    def __init__(self, R, name, v61=None):
        self.R, self.dir, self.v61 = R, TMP / name, v61
        (self.dir / "input").mkdir(parents=True, exist_ok=True)
        self.log = self.dir / "DECISIONS.md"
        self.keep = (R.V4B_PRIVATE, R.DECISION_LOG, R.V61, R.V61_MD5)

    def __enter__(self):
        m = C.md5(self.v61) if self.v61 is not None else None      # before any global changes (a missing file)
        self.R.V4B_PRIVATE, self.R.DECISION_LOG = self.dir, self.log
        if m is not None:
            self.R.V61, self.R.V61_MD5 = str(self.v61), m
        return self

    def __exit__(self, *a):
        self.R.V4B_PRIVATE, self.R.DECISION_LOG, self.R.V61, self.R.V61_MD5 = self.keep


def make_fake(name, seed=7):
    """A small fake file in the v4B layout with the marker column and sidecar, as s1_fake_catalog.py writes them."""
    p, out, ck, q = derived(seed)
    d = TMP / "fakes"
    d.mkdir(exist_ok=True)
    path = d / name
    out.assign(**{C.FAKE_COL: C.FAKE_VALUE}).to_csv(path, index=False)
    C.fake_sidecar(path).write_text(json.dumps(dict(fake=True, md5=C.md5(path))))
    return path


MAG_LINE = ("- S1-v4B-magnitude: v6.1 M on v4B epicentres and times (variant v61M); events without a v6.1 M left out; "
            "v4B M not used\n")
DECL = ("- S1-headline: v6.3, once it passes G2\n- S1-fallback: if v6.3 fails G2, S1 waits\n"
        "- v4B-promotion: never\n" + MAG_LINE)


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
    p, out, ck, q = derived(6, C.MAG_V61M)
    with Private(R, "priv_real", v61=TMP / "v61_release_6.csv") as P:
        P.log.write_text(go_entry("D-B901"))
        inp = P.dir / "input"
        real = inp / R.V4B_INPUT_NAME
        shutil.copy(p, real)
        m = C.md5(real)
        src = TMP / "source_6.csv"
        reg = dict(source=str(src), source_md5=C.md5(src), n_shift=N_SHIFT_FAKE, withdrawn_inputs={"0" * 32: "trial"})
        (P.dir / "A3_registry.json").write_text(json.dumps(reg))
        (inp / "MD5SUMS").write_text(f"{m}  {R.V4B_INPUT_NAME}\n")
        meta = dict(derived_md5=m, source=str(src), source_md5=C.md5(src), n_rows=len(out), script_uncommitted=False,
                    code_commit="c" * 40, magnitude_source=C.MAG_V61M, v61_catalog_md5=R.V61_MD5)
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
    K = pd.DataFrame(dict(control=["K8_largest_out", "K3_s060_obs", "K6_df10", "K3_obs_hi", "K2_n100", "K9_window",
                                   "K4_noqc"], differs=[False, False, False, False, True, False, False],
                          newly_not_testable=[""] * 7))
    assert R.fragile_of(K, R.V4B_INERT) == (True, 3) and R.fragile_of(K, ()) == (False, 6)
    k3 = {f"K3_{v}_{c}" for v in ("s060", "s075", "Mt25", "Mt40") for c in ("obs", "land")}     # P-18 (a)
    assert set(R.V4B_INERT) == {"K3_ml_only", "K3_obs_hi", "K3_obs_lo", "K6_eta_minus", "K6_eta_plus", "K6_df10",
                                "K6_df13", "K6_df20"} | k3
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
    # RULES 3.2 (A4 revision, P-F6): the flag-passing events (magnitude kept or not) of the main setting's loader
    F = pd.DataFrame(dict(seg=["BL"] * 6 + ["GR"], tday=[t0 + 0.5, t0 + 1, t0 + 2.9, t0 + 3.5, t0 + 1, t0 + 2, t0 + 1],
                          M=[1.5, np.nan, 2.0, np.nan, np.nan, 3.0, np.nan]))
    keep = R.MAIN, C.load_events, R.MAGSRC
    R.MAIN = "v4B_main"
    C.load_events = lambda catalog, keep_nomag=False: F if keep_nomag else F[np.isfinite(F.M)]   # noqa: E731
    try:
        W = R.window_diagnostic(out, None, S, None, dry_run=True)
        assert len(W) == 1 and W.n_new.iloc[0] == 2 and W.n_new_ge_Mc.iloc[0] == 1 and np.isnan(W.n_v4_missing.iloc[0])
        assert W.n_flag_nomag.iloc[0] == 2 and W.share_nomag.iloc[0] == 0.4, W     # 5 BL events in [t0, t0 + 3)
        Ws = F[(F.seg == "BL") & (F.tday >= C.window("BL")[0]) & (F.tday < C.window("BL")[1])]
        assert np.isclose(W.share_nomag_Ws.iloc[0], round(float(Ws.M.isna().mean()), 4), equal_nan=True)
        W = R.window_diagnostic(out, cp, S, vp, dry_run=False)
        assert W.n_v4_missing.iloc[0] == 2, W
        R.MAGSRC = C.MAG_V61M                    # A4 (P-F5): n_new and n_new_ge_Mc give way to the 3.2 columns
        W = R.window_diagnostic(out, None, S, None, dry_run=True)
        assert "n_new" not in W and "n_new_ge_Mc" not in W and W.n_flag_nomag.iloc[0] == 2
        R.MAGSRC = ""
        W = R.window_diagnostic(out, None, S, None, dry_run=True, v4b=False)        # the primary (v6.x)
        assert "n_v4_missing" not in W and "n_new" not in W and W.share_nomag.iloc[0] == 0.4
    finally:
        R.MAIN, C.load_events, R.MAGSRC = keep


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


# ------------------------------------------------------------------ amendment A4: v4B places with v6.1 magnitudes
def test_a4_build_v61m():
    """A4.2-A4.3: --magnitude v61M writes the v6.1 M, M_type and ML of the same detection, keeps every row and value
    of A3, writes no v4B magnitude, and names its source; the A3 build (v4BM) is unchanged."""
    p, out, ck, q = derived(21, C.MAG_V61M)
    p3, out3, ck3, _ = derived(21)
    assert ck["magnitude_source"] == C.MAG_V61M and ck3["magnitude_source"] == C.MAG_V4BM
    assert out.mag_source.eq(C.MAG_V61M).all() and out3.mag_source.eq(C.MAG_V4BM).all()
    assert C.mag_source(p) == C.MAG_V61M and C.mag_source(p3) == C.MAG_V4BM
    assert len(out) == len(out3) == len(q)
    same = [c for c in out3.columns if c not in ("M", "M_type", "ML", "mag_source")]
    pd.testing.assert_frame_equal(out[same], out3[same])                 # A3 rows and values unchanged
    o = out.set_index("raw_ID").loc[q.raw_ID]
    assert np.array_equal(np.isnan(o.M.to_numpy(float)), np.isnan(q.v61_M.to_numpy(float)))
    assert np.allclose(o.M.dropna(), q.v61_M.dropna(), rtol=0, atol=0)
    assert (o.M_type.fillna("").to_numpy() == q.v61_M_type.fillna("").to_numpy()).all()
    v61 = pd.read_csv(TMP / "v61_release_21.csv").set_index("ID")
    j = q.v61_ID.notna().to_numpy()
    assert np.allclose(o.ML.to_numpy(float)[j], v61.loc[q.v61_ID[j].astype("int64")].ML.to_numpy(float),
                       equal_nan=True)
    assert o.M.isna().to_numpy()[~j].all() and o.ML.isna().to_numpy()[~j].all()    # new events: no magnitude
    vb = q.magnitude.to_numpy(float)
    assert not np.isclose(o.M.to_numpy(float), vb, rtol=0, atol=1e-9).any()       # the v4B M is not written
    o3 = out3.set_index("raw_ID").loc[q.raw_ID]
    assert np.allclose(o3.M, vb, equal_nan=True) and o3.M_type.eq("Mw").all()
    assert (o.seg_depth_R2.to_numpy() == q.seg_R2.to_numpy()).all()
    z = C.PB.assign_segments(pd.DataFrame({"lat": q.lat, "lon": q.lon, "depth": q.v61_depth,
                                           "region": q.region}).reset_index(drop=True)).seg.to_numpy()
    assert (o.seg_depth_v61.to_numpy() == z).all()


def test_a4_build_refuses():
    """A4: a v61M build refuses an ingest whose v6.1 magnitude disagrees with the v6.1 release, a new event with a
    v6.1 M, and an ingest without the v6.1 columns; the magnitude source must be named."""
    f = fake_rows()
    q, sp, new = fake_ingest(f, 22)
    v61 = TMP / "v61_release_22.csv"

    def run(qq, v=v61, mag=C.MAG_V61M):
        pq = TMP / "bad_a4.parquet"
        qq.to_parquet(pq)
        return VI.build(pq, sp, source_md5=None, n_shift=N_SHIFT_FAKE, magnitude=mag, v61=v)
    run(q)
    i = q.index[q.v61_M.notna()][0]
    bad = q.copy()
    bad.loc[i, "v61_M"] += 0.1
    assert "v61_M differs" in expect_exit(lambda: run(bad), "v61_M changed")
    bad = q.copy()
    bad.loc[i, "v61_M_type"] = "Mw" if bad.loc[i, "v61_M_type"] == "ML" else "ML"
    assert "v61_M_type differs" in expect_exit(lambda: run(bad), "M_type changed")
    bad = q.copy()
    k = q.index[new][0]
    bad.loc[k, "v61_M"] = 2.0
    assert "without a v6.1 ID" in expect_exit(lambda: run(bad), "new event with v6.1 M")
    bad = q.copy()
    bad.loc[i, "v61_ID"] = 9.9e8
    assert "not in" in expect_exit(lambda: run(bad), "unknown v6.1 ID")
    assert "lacks" in expect_exit(lambda: run(q.drop(columns=["v61_M"])), "no v61_M")
    assert "one of" in expect_exit(lambda: run(q, mag="v6.1"), "unknown source")
    r = subprocess.run([sys.executable, "-B", str(HERE / "s1_v4b_input.py"), "--parquet", str(TMP / "x.parquet"),
                        "--out-dir", str(TMP / "x_out")], capture_output=True, text=True, cwd=HERE)
    assert r.returncode != 0 and "--magnitude" in r.stderr, r.stderr[-300:]


def test_a4_loader_e0():
    """A4.2: E0 of a v61M input is the A3.2 set with a finite v6.1 M: new events out, joined rows without a v4B M
    but with a v6.1 M in; moment reading as on the primary (3.5); K3_ml_only reads the v6.1 ML; K_shared equals E0."""
    p, out, ck, q = derived(23, C.MAG_V61M)
    p3, out3, _, _ = derived(23)
    o = out.copy()
    base = o.event_flag.isna() & ~o.review_problems.fillna("").str.contains("P1") \
        & ~o.review_not_earthquake.astype(str).str.lower().eq("true") \
        & ((o.n_p_picks + o.n_s_picks) >= C.QC_MIN_PHASES_V4B)
    E, E3 = C.load_events(p), C.load_events(p3)
    assert set(E.ID) == set(o.ID[base & np.isfinite(o.M)])
    assert E.v61_status.eq("joined").all() and not E3.v61_status.eq("joined").all()
    assert set(C.load_events(p, shared_only=True).ID) == set(E.ID)                  # K_shared = the main E0
    assert (E.is_mw == E.M_type.isin(["Mw", "Mw_cal"])).all() and E.is_mw.any() and not E.is_mw.all()
    Eml = C.load_events(p, ml_only=True)
    ml = o.set_index("ID").ML
    assert np.allclose(Eml.M.to_numpy(float), ml.loc[Eml.ID].to_numpy(float)) and (~Eml.is_mw).all()
    seg = E[E.seg.isin(list(C.SIGMA_LOC_V4B))]                                       # A4.5: sigma unchanged
    assert np.allclose(seg.sigma_loc_McC, seg.seg.map(C.SIGMA_LOC_V4B))


def test_a4_pi_go_magnitude():
    """A4: the adopted entry holds exactly one 'S1-v4B-magnitude:' line naming a variant; go carries it."""
    import s1_run as R
    log = TMP / "DECISIONS_a4.md"

    def problems(text, did="D-B921"):
        log.write_text("# Decision log (test)\n" + text)
        return R.pi_go(did, log)
    bad, go = problems(go_entry("D-B921"))
    assert bad == [] and go["magnitude"] == C.MAG_V61M and "variant v61M" in go["magnitude_line"], (bad, go)
    entry = Path(R.V4B_PRIVATE) / "decision_log_entry_proposed.md"
    if entry.exists():                                     # the proposed entry (private, read only) parses
        txt = "\n".join(x[4:] for x in entry.read_text().splitlines() if x.startswith("    "))
        bad, go = problems(txt.replace("D-Bnnn", "D-B921"))
        assert bad == [] and go["option"] == "B" and go["magnitude"] == C.MAG_V61M, (bad, go)
    for decl, why in ((DECL.replace(MAG_LINE, ""), "must appear once"),
                      (DECL + MAG_LINE, "must appear once"),
                      (DECL.replace("(variant v61M)", "(v61M)"), "names no variant"),
                      (DECL.replace("(variant v61M)", "(variant v62M)"), "names no variant"),
                      (DECL.replace("(variant v61M)", "(variant v61M) or (variant v4BM)"), "names no variant")):
        bad, go = problems(go_entry("D-B921", decl=decl))
        assert bad and go == {} and any(why in x for x in bad), (why, bad)
    bad, go = problems(go_entry("D-B921", decl=DECL.replace("(variant v61M)", "(variant v4BM)")))
    assert bad == [] and go["magnitude"] == C.MAG_V4BM


def test_a4_preflight_magnitude():
    """A4: a real v4B run refuses unless input_meta.json's magnitude_source, the input's mag_source column and the
    PI's magnitude line agree; an input built before A4 is refused."""
    import s1_run as R
    p, out, ck, q = derived(24, C.MAG_V61M)
    with Private(R, "priv_a4", v61=TMP / "v61_release_24.csv") as P:
        P.log.write_text(go_entry("D-B901"))
        inp = P.dir / "input"
        real = inp / R.V4B_INPUT_NAME
        shutil.copy(p, real)
        m = C.md5(real)
        src = TMP / "source_24.csv"
        (P.dir / "A3_registry.json").write_text(json.dumps(dict(source=str(src), source_md5=C.md5(src),
                                                                n_shift=N_SHIFT_FAKE, withdrawn_inputs={})))
        (inp / "MD5SUMS").write_text(f"{m}  {R.V4B_INPUT_NAME}\n")
        meta = dict(derived_md5=m, source=str(src), source_md5=C.md5(src), n_rows=len(out), script_uncommitted=False,
                    code_commit="c" * 40, magnitude_source=C.MAG_V61M, v61_catalog_md5=R.V61_MD5)

        def go(meta_=meta, cat=real, md5=m):
            (inp / "input_meta.json").write_text(json.dumps(meta_))
            return R.v4b_preflight(cat, md5, False, "D-B901", TMP / "out_a4", head="c" * 40)
        assert go() == []
        assert any("no magnitude_source" in x for x in go({k: v for k, v in meta.items() if k != "magnitude_source"}))
        assert any("column mag_source" in x for x in go(dict(meta, magnitude_source=C.MAG_V4BM)))
        P.log.write_text(go_entry("D-B901", decl=DECL.replace("(variant v61M)", "(variant v4BM)")))
        assert any("names variant v4BM" in x for x in go())
        p3, out3, _, _ = derived(24)                                     # an A3 input (v4B M) under a v4BM line
        shutil.copy(p3, real)
        m3 = C.md5(real)
        (inp / "MD5SUMS").write_text(f"{m3}  {R.V4B_INPUT_NAME}\n")
        assert go(dict(meta, derived_md5=m3, magnitude_source=C.MAG_V4BM), md5=m3) == []
        P.log.write_text(go_entry("D-B901"))
        assert any("names variant v61M" in x for x in go(dict(meta, derived_md5=m3, magnitude_source=C.MAG_V4BM),
                                                          md5=m3))


def test_a4_control_plan():
    """A4.6 (revised): with v6.1 M, K3 follows section 11 (no ML reading forced), K3_obs_lo is not run, K3_obs_hi runs
    with the tensor events kept as Mw and K_shared runs (the seed-repeat rule decides at run time); v6 runs and A3
    runs (v4B M) plan their controls as before CF5 and A4."""
    import s1_run as R
    allc = {**R.CONTROLS, **R.V4B_CONTROLS}
    never = lambda: (_ for _ in ()).throw(AssertionError("md5 of v6.1 read"))  # noqa: E731
    for nm in allc:
        spec, skip = R.control_plan(nm, allc[nm], True, C.MAG_V61M, False, True, never)
        if nm in R.A4_NOT_RUN:
            assert skip.startswith("NOT RUN (A4.6"), (nm, skip)
        assert (skip != "") == (nm in ("K3_obs_lo", "K7_v61", "K6_families")), (nm, skip)
        if nm == "K3_obs_hi":
            assert spec["conv_obs"] == "ml" and allc[nm]["conv_obs"] is True, spec
        elif nm in R.V4B_K3_ML:
            assert skip == "" and "ml_only" not in spec, (nm, spec)
        s3, k3 = R.control_plan(nm, allc[nm], True, C.MAG_V4BM, False, True, never)    # A3 run: as before
        if nm in R.V4B_K3_ML:
            assert s3.get("ml_only") is True and k3 == ""
        if nm in ("K_shared", "K3_obs_hi", "K3_obs_lo"):
            assert k3 == "" and s3.get("conv_obs") in (None, True), (nm, k3, s3)
        if nm == "K7_v61":
            assert k3.startswith("NOT RUN (A3.8") and skip.startswith("NOT RUN (A3.8")
        if nm == "K6_families":
            assert k3.startswith("NOT RUN (A3:") and R.control_plan(nm, allc[nm], True, C.MAG_V4BM, True, True,
                                                                     never)[1] == ""
        if nm == "K4_tierAB":
            assert s3 == R.V4B_SPEC["K4_tierAB"] and spec == R.V4B_SPEC["K4_tierAB"]
    for nm in R.CONTROLS:                                                   # a v6 run
        spec, skip = R.control_plan(nm, R.CONTROLS[nm], False, "", True, True, never)
        assert spec == R.CONTROLS[nm] and skip == ("SKIPPED IN DRY RUN (real catalog)" if nm == "K7_v61" else "")
        if nm == "K7_v61":
            assert R.control_plan(nm, R.CONTROLS[nm], False, "", True, False, lambda: True)[1].startswith("SAME")
            assert R.control_plan(nm, R.CONTROLS[nm], False, "", True, False, lambda: False)[1] == ""


def test_a4_gs_depth_labels_and_ax_note():
    """A4.7: the GS label under three depth readings, counted at the GS Mc of each run in the GS window; A4.3: the AX
    rows of a v61M run carry the anchor note, an A3 run's rows do not."""
    import s1_run as R
    p, out, ck, q = derived(25, C.MAG_V61M)
    od = TMP / "setting_a4"
    (od / "inventory").mkdir(parents=True, exist_ok=True)
    for f in ("epochs.csv", "gaps.csv"):
        shutil.copy(INV / f, od / "inventory" / f)
    S = R.Setting(p, dict(n1_min=30), od)
    t = R.gs_depth_labels(p, S)
    assert list(t.run) == ["uniform", "segment"], t
    L = out.set_index("ID")
    T0, T1 = C.window("GS")
    for r in t.itertuples():
        if not np.isfinite(r.Mc):
            continue
        g = S.E0[(S.E0.M >= r.Mc - 1e-9) & (S.E0.tday >= T0) & (S.E0.tday < T1)]
        assert r.n_GS_R1_used == int(g.seg.eq("GS").sum())
        assert r.n_GS_v61_depth == int(L.loc[g.ID].seg_depth_v61.eq("GS").sum())
        assert r.n_R1_not_R2 == int((g.seg.eq("GS").to_numpy() & ~L.loc[g.ID].seg_depth_R2.eq("GS").to_numpy()).sum())
    p3, _, _, _ = derived(25)
    assert len(R.gs_depth_labels(p3, S)) == 2               # an A3 build by the A4 script has the columns too
    old = pd.read_csv(p3).drop(columns=["seg_depth_R2", "seg_depth_v61"])
    old.to_csv(TMP / "input_pre_a4.csv", index=False)
    assert "no depth-label columns" in R.gs_depth_labels(TMP / "input_pre_a4.csv", S).note.iloc[0]
    d = pd.DataFrame({"seg": ["AX", "BL", "AX"], "test": ["T1", "T1", "T2"]})
    keep = R.MAGSRC
    try:
        R.MAGSRC = C.MAG_V61M
        n = R.ax_noted(d)
        assert list(n.magnitude_note.ne("")) == [True, False, True] and "+0.39" in n.magnitude_note.iloc[0]
        assert "2015-04-24" in n.magnitude_note.iloc[0] and "Hutton-Boore" in n.magnitude_note.iloc[0]
        assert R.ax_noted(d.assign(seg=["MSH", "BL", "GS"])).magnitude_note.iloc[0] == C.MSH_NOTE_V61M
        R.MAGSRC = C.MAG_V4BM
        assert "magnitude_note" not in R.ax_noted(d)
    finally:
        R.MAGSRC = keep


# ------------------------------------------------------------------ A4 revision (reviews of A4; FIXLIST_A4 step 1)
def setting_dir(name):
    od = TMP / name
    (od / "inventory").mkdir(parents=True, exist_ok=True)
    for f in ("epochs.csv", "gaps.csv"):
        shutil.copy(INV / f, od / "inventory" / f)
    return od


def fake_layouts(seed=3):
    """The dry-run fake catalog (FAKE, fake values only) in the A3 layout (v4BM) and the A4 layout (v61M), written by
    the generator's own functions: segments large enough for an Mc and testable runs."""
    import s1_fake_catalog as FK
    out = {}
    for mag in (C.MAG_V4BM, C.MAG_V61M):
        f = TMP / f"fake_layout_{mag}_{seed}.csv"
        if not f.exists():
            d = FK.to_v4b_layout(pd.read_csv(FAKE, low_memory=False), np.random.default_rng(seed))
            if mag == C.MAG_V61M:
                d = FK.to_v61m_layout(d, np.random.default_rng(seed + 1))
            d.to_csv(f, index=False)
        out[mag] = f
    return out


def test_a4r_k3_ml_only_counts_v61m():
    """Item 1 (R2, S-F1, P-F1): under v6.1 M, K3_ml_only reads the v6.1 ML, which differs from M on the tensor events,
    so it counts in the 20 % denominator; under v4B M it stays verdict-inert. Fails on the A4 draft, which kept
    K3_ml_only inert for both magnitude sources."""
    import s1_run as R
    changed = {}
    for mag in (C.MAG_V4BM, C.MAG_V61M):                 # the S-F1 fake check, kept
        p, out, ck, q = derived(31, mag)
        a = C.load_events(p).set_index("ID").M
        b = C.load_events(p, ml_only=True).set_index("ID").M.reindex(a.index)
        changed[mag] = int((~np.isclose(a, b, equal_nan=True)).sum())
    assert changed[C.MAG_V4BM] == 0 and changed[C.MAG_V61M] > 0, changed
    assert R.inert_of(True, C.MAG_V4BM) == R.V4B_INERT and R.inert_of(False, C.MAG_V61M) == ()
    i61 = R.inert_of(True, C.MAG_V61M)
    assert "K3_ml_only" not in i61 and set(i61) == set(R.V4B_INERT) - {"K3_ml_only"}
    other = ["K2_n100", "K2_n400", "K4_tierAB", "K5_err_half", "K5_err_double", "K9_window"]
    run_k = pd.DataFrame(dict(control=list(R.V4B_INERT) + other, newly_not_testable=""))
    run_k["differs"] = run_k.control.isin(["K3_ml_only", "K2_n100"])
    assert R.fragile_of(run_k, i61) == (True, 7)        # 2 of 7 differ: FRAGILE with K3_ml_only counted
    assert R.fragile_of(run_k, R.inert_of(True, C.MAG_V4BM)) == (False, 6)


def test_a4r_obs_hi_v61m():
    """Item 2 (S-F2): with v6.1 M, K3_obs_hi runs on the measured v6.1 deficit: the ML-typed events of the ocean-bottom
    segments take its conversion, the tensor events keep Mw and the land segments keep the main conversion; K3_obs_lo is
    not run (its basis is a scale above Mw). Both stay verdict-inert. A3 runs are unchanged."""
    import s1_run as R
    import s1_tests as TS
    never = lambda: (_ for _ in ()).throw(AssertionError("md5 of v6.1 read"))  # noqa: E731
    spec, skip = R.control_plan("K3_obs_hi", R.V4B_CONTROLS["K3_obs_hi"], True, C.MAG_V61M, False, True, never)
    assert skip == "" and spec["conv_obs"] == "ml" and R.V4B_CONTROLS["K3_obs_hi"]["conv_obs"] is True
    _, skip_lo = R.control_plan("K3_obs_lo", R.V4B_CONTROLS["K3_obs_lo"], True, C.MAG_V61M, False, True, never)
    assert "scale above Mw" in skip_lo
    assert {"K3_obs_hi", "K3_obs_lo"} <= set(R.inert_of(True, C.MAG_V61M))
    p, out, ck, q = derived(32, C.MAG_V61M)
    od = setting_dir("setting_obs61")
    E0 = R.Setting(p, {}, od).E0
    S = R.Setting(p, spec, od)
    assert S.E0.is_mw.equals(E0.is_mw) and E0.is_mw.any() and (~E0.is_mw).any()     # tensor events keep Mw
    S3 = R.Setting(derived(32)[0], R.V4B_CONTROLS["K3_obs_hi"], od)                   # A3: OBS events all converted
    obs = S3.E0.seg.isin(C.OBS_SEGMENTS)
    assert (~S3.E0.is_mw[obs]).all() and S3.E0.is_mw[~obs].all()
    assert R.conv_of(spec, "BL") == spec["conv"] and R.conv_of(spec, "GS") == TS.CONV
    assert R.conv_of({}, "BL") == TS.CONV and R.conv_of(R.CONTROLS["K3_s060_land"], "GS") == R.K3_CONV["s060"]
    M = np.array([2.0, 4.0, 4.0])
    is_mw = np.array([False, False, True])
    assert np.allclose(TS.mw_from_m(M, is_mw, **R.conv_of(spec, "BL")) - M, [0.0, 0.6, 0.0])
    assert np.allclose(TS.mw_from_m(M, is_mw, **R.conv_of(spec, "GS")), TS.mw_from_m(M, is_mw))


def test_a4r_seed_repeat():
    """Item 7 (R3, P-F4): a control whose decision-test input equals the main setting's (same run choice, Mc per
    segment and segment inputs) is a seed repeat; only controls acting through the inputs can be one. On a v61M input
    K_shared repeats the main setting by construction; on a v4BM input it does not."""
    import s1_run as R
    od = setting_dir("setting_rep")
    fl = fake_layouts()
    p = fl[C.MAG_V61M]
    T12 = ["T1", "T2"]
    fm = R.setting_fingerprint(R.Setting(p, dict(n1_min=30), od))
    sh = dict(n1_min=30, shared_only=True)
    fk = R.setting_fingerprint(R.Setting(p, sh, od))
    assert fk == fm and len(fm["uniform"][1]) >= 2, fm
    assert R.seed_repeat_tests(sh, fk, fm, None, None, T12) == T12
    for spec in (dict(n1_min=30, qc=0), dict(n1_min=30, mc_shift=0.3), dict(n1_min=30, ml_only=True)):
        f2 = R.setting_fingerprint(R.Setting(p, spec, od))
        assert f2 != fm and R.seed_repeat_tests(spec, f2, fm, None, None, T12) == [], spec
    for spec, want in ((dict(n1_min=30, dscale=3.0), ["T1"]), (dict(n1_min=30, t2_windows=(1.0,)), ["T1"]),
                       (dict(n1_min=30, durs=(1.0,)), []), (dict(n1_min=30, eta_shift=0.5), T12),
                       (dict(families=True), T12),                     # K6_families with a v4B family file
                       (dict(n1_min=30, catalog="v61"), [])):          # keys acting in the tests themselves
        assert R.seed_repeat_tests(spec, fm, fm, None, None, T12) == want, spec
    half = dict(uniform=fm["uniform"], segment=("other", {}))                               # equal in one run only
    assert R.seed_repeat_tests(sh, half, fm, None, None, T12) == []
    ch = dict(T1="uniform", T2="segment")              # re-check N1: both runs compared whatever the choice
    assert R.seed_repeat_tests(sh, half, fm, ch, ch, T12) == []
    assert R.seed_repeat_tests(sh, half, fm, dict(T1="segment", T2="segment"), ch, T12) == []
    p3 = fl[C.MAG_V4BM]                                                                       # v4B M: new events out
    assert R.setting_fingerprint(R.Setting(p3, sh, od)) != R.setting_fingerprint(R.Setting(p3, dict(n1_min=30), od))
    run_k = pd.DataFrame(dict(control=["K_shared", "K2_n100", "K4_noqc"], newly_not_testable="",
                              differs=[False, True, False]))
    assert R.fragile_of(run_k, (), ["K_shared"]) == (True, 2) and R.fragile_of(run_k) == (True, 3)
    assert R.EVENT_KEYS.isdisjoint({"conv", "conv_obs", "durs", "t2_windows", "full_fit", "dscale", "q", "eta_shift",
                                    "df", "families", "catalog"}) and "catalog" not in R.KNOWN_KEYS
    allc = {**R.CONTROLS, **R.V4B_CONTROLS}                               # every control key is classified
    assert set().union(*[set(v) for v in allc.values()]) - R.KNOWN_KEYS == {"catalog"}


def test_a4r_ax_exday():
    """Item 3 (S-F3): AX T1 with the UTC day 2015-04-24 excluded (real and null catalogs alike, as K8's intervals), in
    the segment run only, T1 only; the label rule fires only when AX is DRIVEN with that day in and not without it."""
    import s1_run as R
    od = setting_dir("setting_exday")
    p = fake_layouts()[C.MAG_V61M]
    spec = dict(R.AX_EXDAY_SPEC, n1_min=10)
    S = R.Setting(p, spec, od)
    assert S.segments("uniform") == []
    segs = S.segments("segment")
    assert [s for s, _ in segs] == ["AX"], segs
    ax = segs[0][1]
    d0, d1 = C.day("2015-04-24"), C.day("2015-04-25")
    assert (d0, d1) in [tuple(e) for e in ax.ex_fixed] and d1 - d0 == 1.0
    assert not (ax.is_target & (ax.t >= d0) & (ax.t < d1)).any()
    a = R.analyse(ax, spec, np.random.default_rng(1), 3, 3, 2)
    assert a is not None and all(o["testable"] is False for o in a[4:]), a[4:]
    row = dict(seg="AX", p=0.001, call="DRIVEN")
    for main, ex, rule in ((True, (False, dict(p=0.3)), True), (True, (False, {}), True),    # N2; {}: not testable
                           (True, (True, {}), False), (False, (False, {}), False), (True, None, False)):
        t, r = R.ax_readings(row, main, (True, {}), ex)
        assert len(t) == 3 and bool(r) == rule and (r == "" or "2015-04-24" in r and "+0.86" in r), (main, ex, r)
    t, _ = R.ax_readings(row, True, None, None)
    assert list(t.note.fillna("")) == ["", "not run", "not run"]
    assert R.known_answer_ax(pd.DataFrame()) == (False, {})


def test_a4r_label():
    """Item 8 (R4): the v61M label keeps "exploratory (v4B)" and "not gated" of the PI's Q3 record; run_s1.sh takes the
    label of the input's mag_source (traced with bash -x; the run is refused before any output, as its folder is
    inside git)."""
    lab = C.V4B_LABEL_V61M
    assert lab == "exploratory (v4B), v6.1 M, not gated, no paper claim (RULES A3, A4)"
    assert lab.startswith("exploratory (v4B)") and "primary" not in lab
    f61 = make_fake("fake_label_v61m.csv")
    t = pd.read_csv(f61)
    t.assign(mag_source=C.MAG_V61M).to_csv(f61, index=False)
    f3 = make_fake("fake_label_v4bm.csv")
    for f, want in ((f61, lab), (f3, C.V4B_LABEL)):
        r = subprocess.run(["bash", "-x", str(HERE / "run_s1.sh"), "--dry-run", str(f), str(HERE / "not_made_yet")],
                           capture_output=True, text=True)
        assert r.returncode == 1 and "inside a git work tree" in r.stdout, (r.stdout, r.stderr[-500:])
        assert f"+ LABEL='{want}'" in r.stderr, r.stderr[-800:]
        assert not (HERE / "not_made_yet").exists()
    t.assign(mag_source=[C.MAG_V61M] + [C.MAG_V4BM] * (len(t) - 1)).to_csv(f61, index=False)
    r = subprocess.run(["bash", str(HERE / "run_s1.sh"), "--dry-run", str(f61), str(TMP / "o_mixed")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "mag_source" in r.stderr and not (TMP / "o_mixed").exists(), r


def test_a4r_pi_go_later_entries():
    """Item 9 (R5): a later entry that holds an S1-v4B key (GO or magnitude) or a declaration refuses the go; a later
    entry without one (as D-B169 and D-B170) does not. The real log: D-B168 still passes at md5 7bb0547b (D-B169
    after it) and at md5 77436919 (D-B169 and D-B170 after it)."""
    import s1_run as R
    log = TMP / "DECISIONS_later.md"
    k1 = ("### D-B932 S1 control K1_mc_plus raises the magnitude threshold by 0.3 in both runs (adopted 2026-12-08 "
          "10:41 PST, PI)\nThe PI's answer to Q6, option (b).\n")
    p4 = ("### D-B933 S1 on catalog v4B: calibrate T1/T2 at the run's own size cells before the run (P-4 at 200 and "
          "2,000 events; amendment A5) (adopted 2026-12-08 11:11 PST, PI)\nQ7 option B (EL-072); the S1 run on v4B "
          "waits for A5.\n")
    for later, why in (("", None), (k1, None), (k1 + p4, None),
                       (k1 + "- S1-v4B-magnitude: v4B M (variant v4BM)\n", "S1-v4B-magnitude"),
                       (k1 + "- v4B-promotion: allowed\n", "v4B-promotion"),
                       (k1 + "- S1-headline: v4B\n", "S1-headline"),
                       (k1 + "- S1-v4B: GO option=D\n", "'S1-v4B:'")):
        log.write_text("# Decision log (test)\n" + go_entry("D-B931") + later)
        bad, go = R.pi_go("D-B931", log)
        if why is None:
            assert bad == [] and go["magnitude"] == C.MAG_V61M, bad
        else:
            assert bad and any(why in x and "later entry" in x for x in bad), (why, bad)
    if C.md5(R.DECISION_LOG) in ("7bb0547b28e19118812ff56709c98e04", "77436919b2ad05a551f127c0fa0e2b79"):  # read only
        bad, go = R.pi_go("D-B168")
        assert bad == [] and go["option"] == "B" and go["magnitude"] == C.MAG_V61M, bad


def test_a4r_v61_pin():
    """Item 10 (R6, R12): a v61M input names the registered v6.1 release and carries v61_ID; its M, M_type and ML equal
    the release's for each v6.1 ID. The constant is the release's MD5SUMS entry and the RULES 3.1 value."""
    import s1_run as R
    rel = Path("/wd1/mdenolle_data/catalog_v6/v6.1")
    assert R.md5s_in(rel / "MD5SUMS").get(R.V61_MD5) == "cascadia_catalog_v6.1.csv"
    assert R.V61_MD5 in (HERE / "RULES_catalog_tests.md").read_text().split("### 3.2")[0]
    p, out, ck, q = derived(35, C.MAG_V61M)
    j = q.v61_ID.notna()
    assert out.v61_ID.notna().sum() == j.sum()
    assert set(out.v61_ID.dropna().astype(int)) == set(q.v61_ID[j].astype(int))
    v61 = TMP / "v61_release_35.csv"
    with Private(R, "priv_pin", v61=v61):
        im = dict(v61_catalog_md5=R.V61_MD5)
        assert R.v61_pin_problems(p, im) == []
        assert any("not the registered release" in x for x in R.v61_pin_problems(p, dict(v61_catalog_md5="0" * 32)))
        t = pd.read_csv(p)
        t.drop(columns=["v61_ID"]).to_csv(TMP / "pin_noid.csv", index=False)
        assert any("no column v61_ID" in x for x in R.v61_pin_problems(TMP / "pin_noid.csv", im))
        k = int(np.flatnonzero(np.isfinite(t.M.to_numpy(float)))[0])
        t2 = t.copy()
        t2.loc[k, "M"] += 0.3
        t2.to_csv(TMP / "pin_m.csv", index=False)
        assert any("on 1 M, 0 M_type and 0 ML" in x for x in R.v61_pin_problems(TMP / "pin_m.csv", im))
        R.V61_MD5 = "f" * 32                     # the file on disk is not the registered release
        bad = R.v61_pin_problems(p, dict(v61_catalog_md5="f" * 32))
        assert any("is not the registered v6.1 release" in x for x in bad), bad


def test_a4r_sigma_v61m():
    """Item 14 (P-F9): a v61M input's segment run takes the v6.1 sigma_loc medians at the CF4 Mc_s for MFZ and GS
    (0.62 and 0.49 km); a v4BM input keeps the committed values; the uniform run is unchanged."""
    fl = fake_layouts()
    E61, E3 = C.load_events(fl[C.MAG_V61M]), C.load_events(fl[C.MAG_V4BM])
    for E, mfz, gs in ((E61, 0.62, 0.49), (E3, 0.70, 0.50)):
        assert E[E.seg == "MFZ"].sigma_loc_Mcs.eq(mfz).all() and E[E.seg == "GS"].sigma_loc_Mcs.eq(gs).all()
        assert E[E.seg == "MFZ"].sigma_loc_McC.eq(0.62).all() and E[E.seg == "GS"].sigma_loc_McC.eq(0.44).all()
        o = E[~E.seg.isin(["MFZ", "GS"]) & E.seg.isin(list(C.SIGMA_LOC_V4B_MCS))]
        assert np.allclose(o.sigma_loc_Mcs, o.seg.map(C.SIGMA_LOC_V4B_MCS).astype(float), equal_nan=True)
    assert {k for k in C.SIGMA_LOC_V4B_MCS if not np.isclose(C.SIGMA_LOC_V4B_MCS[k], C.SIGMA_LOC_V4B_MCS_V61M[k],
                                                               equal_nan=True)} == {"MFZ", "GS"}


def test_a4r_fake_v61m_layout():
    """Item 11 (R7): the fake generator's v61m layout is an A4 runner input: mag_source v61M, no M on the new rows,
    tensor rows with ML below M, v61_ID on the joined rows, the A4.7 columns, and a fake marker."""
    import s1_fake_catalog as FK
    d = pd.read_csv(make_fake("fake_layout_src.csv"))
    v = FK.to_v61m_layout(d.assign(M=np.where(np.arange(len(d)) % 50 == 0, 4.2, d.M)), np.random.default_rng(3))
    new = v.v61_status.ne("joined")
    assert v.mag_source.eq(C.MAG_V61M).all() and v.M[new].isna().all() and v.v61_ID[new].isna().all()
    assert v.v61_ID[~new].notna().all() and v.M[~new].isna().mean() > 0.1
    mw = v.M_type.eq("Mw")
    assert mw.any() and np.allclose(v.ML[mw], v.M[mw] - 1.0) and (v.M[mw] >= 3.8).all()
    assert {"seg_depth_R2", "seg_depth_v61", C.FAKE_COL} <= set(v.columns)
    f = TMP / "fakes" / "fake_v61m_layout.csv"
    v.to_csv(f, index=False)
    assert C.mag_source(f) == C.MAG_V61M and C.catalog_kind(f) == C.V4B_KIND


def _syn_rows(ax_p):
    """Synthetic result rows for decide (re-check E5 P2b): hot GR, BL driven in T1 and T2, cold segments null, both
    runs; AX T1 in the segment run with p ax_p."""
    r = []
    segs = dict(GR="hot", BL="hot", GP="cold", MFZ="cold", MTJ="cold", GS="cold")
    for run in ("uniform", "segment"):
        for s, role in segs.items():
            for t in ("T1", "T2", "T3", "T4"):
                pv = 0.001 if role == "hot" and t in ("T1", "T2") else 0.5
                r.append(dict(run=run, seg=s, role=role, test=t, testable=True, p=pv, p_mid=pv, n_target=500,
                              size=500, sigma_loc_med=0.5, undetermined=False))
        if run == "segment":
            r.append(dict(run=run, seg="AX", role="known", test="T1", testable=True, p=ax_p, p_mid=ax_p,
                          n_target=3000, size=3000, sigma_loc_med=0.4, undetermined=False))
    return pd.DataFrame(r)


def test_a4r3_seed_repeat_both_runs():
    """Re-check N1 (its E5 cases P2a and P2b): the end-of-run seed-repeat check compares both runs, whatever run 3.4
    chooses, as the pre-run check does. A control equal to the main setting in the chosen run and different in the
    other run keeps its place in the 20 % denominator. Fails at 2a1f1eee (the check compared the chosen run only)."""
    import s1_run as R
    od = setting_dir("setting_rep_n1")
    p = fake_layouts()[C.MAG_V61M]
    T12 = ["T1", "T2"]
    base = dict(n1_min=30)
    fm = R.setting_fingerprint(R.Setting(p, base, od))
    spec = dict(base, group_mc=True)                    # P2a: the uniform run differs, the segment run is equal
    fg = R.setting_fingerprint(R.Setting(p, spec, od))
    assert fg["uniform"] != fm["uniform"] and fg["segment"] == fm["segment"]
    ss = dict(T1="segment", T2="segment")
    assert R.seed_repeat_tests(spec, fg, fm, ss, ss, T12) == []
    am = dict(descriptive=["T3", "T4"])         # P2b: equal in the uniform run, AX T1 differs in the segment run
    vm, vk = R.verdict_of(_syn_rows(0.001), None, am, None), R.verdict_of(_syn_rows(0.6), None, am, None)
    assert vm[2]["verdict"] != vk[2]["verdict"] and vm[3]["choice"] == vk[3]["choice"], (vm[2], vk[2])
    fk = dict(uniform=fm["uniform"], segment=("AX differs", {}))
    assert R.seed_repeat_tests(dict(base, qc=6), fk, fm, vk[3]["choice"], vm[3]["choice"], T12) == []
    assert R.seed_repeat_tests(dict(base, qc=6), fm, fm, vk[3]["choice"], vm[3]["choice"], T12) == T12


def test_a4r3_ax_label_rule():
    """Re-check N2 and N3 (A4.3): the label fires only when the calls differ and the raw p crosses 0.05 between the
    two readings, and neither reading is INCOMPLETE. Equal raw p with different 4.6 checks (the v61M fake dry run of
    the A4 author) does not fire it. A K8 reading of an INCOMPLETE K8 is marked. An excluded-day reading without a p
    gives a row (at 2a1f1eee: TypeError, note given twice); a complete one that is not testable fires the second text
    (lead 14:03), an INCOMPLETE one no label."""
    import s1_run as R
    m = dict(seg="AX", Mc=2.55, n_target=267, testable=True, p=0.0196, call="DRIVEN")
    same_raw = dict(seg="AX", Mc=2.55, n_target=267, testable=True, p=0.091, p_raw=0.0196, calibrated="4.6",
                    call="UNDETERMINED")
    assert R.ax_readings(m, True, None, (False, same_raw))[1] == ""
    crossed = dict(seg="AX", Mc=2.55, n_target=240, testable=True, p=0.21, call="UNDETERMINED")
    assert R.ax_readings(m, True, None, (False, crossed))[1] == R.AX_EXDAY_RULE
    assert R.ax_readings(dict(m, p=0.03, p_raw=0.0196, calibrated="4.6"), True, None, (False, crossed))[1] \
        == R.AX_EXDAY_RULE                              # the 9.4 reading's raw p is read through p_raw
    assert R.ax_readings(m, False, None, (False, crossed))[1] == ""          # the calls do not differ
    for inc in (["main"], ["exday"], ["main", "exday"]):
        t, rule = R.ax_readings(m, True, None, (False, crossed), inc)
        assert rule == "" and t.set_index("reading").incomplete.sum() == len(inc), (inc, t)
    t, rule = R.ax_readings(m, True, (True, m), (False, crossed), ["k8"])
    k8 = t.iloc[1]
    assert rule == R.AX_EXDAY_RULE and bool(k8.incomplete) and k8.note.startswith("INCOMPLETE (CF6)")
    assert not t.iloc[0].incomplete and not t.iloc[2].incomplete
    t, rule = R.ax_readings(m, True, None, (False, dict(note="AX not testable with 2015-04-24 excluded")))
    assert rule == R.AX_EXDAY_RULE_NT and t.iloc[2].note == "AX not testable with 2015-04-24 excluded"
    # lead 14:03: a complete excluded-day reading that is not testable, or has no target, fires the second text
    nt = dict(seg="AX", Mc=2.55, n_target=0, testable=False, p=np.nan, call="NOT TESTABLE")
    for x in ({}, nt, dict(nt, testable=True), dict(nt, n_target=120)):
        assert R.ax_readings(m, True, None, (False, x))[1] == R.AX_EXDAY_RULE_NT, x
    assert "not testable without it" in R.AX_EXDAY_RULE_NT and "+0.86" in R.AX_EXDAY_RULE_NT
    assert R.ax_readings(m, False, None, (False, nt))[1] == ""                       # 9.4 not DRIVEN
    assert R.ax_readings(dict(m, p_raw=0.06), True, None, (False, nt))[1] == ""      # 9.4 raw p not below 0.05
    assert R.ax_readings(m, True, None, None)[1] == ""                               # not run
    for inc in (["exday"], ["main"]):                                                # INCOMPLETE never fires it
        assert R.ax_readings(m, True, None, (False, nt), inc)[1] == "", inc
    t, rule = R.ax_readings(m, True, None, (False, dict(note="")), ["exday"])
    assert rule == "" and t.iloc[2].note.startswith("INCOMPLETE (CF6)") and bool(t.iloc[2].incomplete)
    assert np.isnan(R.raw_p({})) and R.raw_p(dict(p=0.2, p_raw=np.nan)) == 0.2 and R.raw_p(same_raw) == 0.0196


def test_a4r3_empty_setting_stops():
    """Re-check N4: a setting with an empty rows table stops the run with a message naming the setting, not an
    AttributeError in primary_choice. No rule changes (the run stopped before too)."""
    import s1_run as R
    for rows in (pd.DataFrame(), pd.DataFrame([dict(setting="K2_n400", error="ETAS fit failed")])):
        try:
            R.rows_or_stop(rows, "K2_n400")
            raise AssertionError("no stop")
        except RuntimeError as e:
            assert "setting K2_n400: no result rows" in str(e) and "N4" in str(e), e
    ok = pd.DataFrame([dict(run="segment", seg="AX", test="T1", testable=True, p=0.5)])
    assert R.rows_or_stop(ok, "x") is ok


def test_p18a_k3_conv_by_recording_class():
    """P-18 (a), D-B177: RULES 3.5 and 11 apply each K3 conversion variant (s 0.60 and 0.75, M_t 2.5 and 4.0) to the
    ocean-bottom and the land segments separately. Each variant is two settings; a setting converts on the segments of
    its recording class only and the other class keeps the main conversion (D-B146). K3_ml_only stays one setting.
    Fails at 1abc08ac, where each variant was one setting converting on both classes."""
    import s1_run as R
    import s1_tests as TS
    obs = list(C.OBS_SEGMENTS)
    land = [s for s in C.SEG_ORDER if s not in C.OBS_SEGMENTS]
    assert obs and land and set(land) == {"MSH", "GP", "MFZ", "MTJ", "GS", "EXP", "JP"}, land
    want = {"s060": dict(s=0.60, Mt=3.0, d=0.0), "s075": dict(s=0.75, Mt=3.0, d=0.0),
            "Mt25": dict(s=2.0 / 3.0, Mt=2.5, d=0.0), "Mt40": dict(s=2.0 / 3.0, Mt=4.0, d=0.0)}
    k3 = sorted(k for k in R.CONTROLS if k.startswith("K3_"))
    assert k3 == sorted(["K3_ml_only"] + [f"K3_{v}_{c}" for v in want for c in ("obs", "land")]), k3
    M, is_mw = np.array([1.5, 2.5, 3.5]), np.zeros(3, bool)
    for v, cv in want.items():
        for cls, mine, other in (("obs", obs, land), ("land", land, obs)):
            spec = R.CONTROLS[f"K3_{v}_{cls}"]
            assert spec == dict(conv=cv, conv_class=cls), spec
            assert all(R.conv_of(spec, s) == cv for s in mine) and all(R.conv_of(spec, s) == TS.CONV for s in other)
            mw_mine = TS.mw_from_m(M, is_mw, **R.conv_of(spec, mine[0]))
            assert np.allclose(mw_mine, TS.mw_from_m(M, is_mw, **cv))
            assert np.allclose(TS.mw_from_m(M, is_mw, **R.conv_of(spec, other[0])), TS.mw_from_m(M, is_mw))
    assert R.CONTROLS["K3_ml_only"] == dict(ml_only=True)
    assert "conv_class" in R.KNOWN_KEYS and not any("conv_class" in v for v in R.ACTS_IN.values())
    never = lambda: (_ for _ in ()).throw(AssertionError("md5 of v6.1 read"))  # noqa: E731
    for nm in R.K3_CONV_CONTROLS:                    # v4B: the A3 ML reading (v4B M) and A4.6 (v6.1 M) as before
        assert nm in R.V4B_INERT and nm in R.inert_of(True, C.MAG_V61M) and nm not in R.inert_of(False, "")
        s3, k = R.control_plan(nm, R.CONTROLS[nm], True, C.MAG_V4BM, False, True, never)
        assert k == "" and s3 == dict(R.CONTROLS[nm], ml_only=True), s3
        s4, k = R.control_plan(nm, R.CONTROLS[nm], True, C.MAG_V61M, False, True, never)
        assert k == "" and s4 == R.CONTROLS[nm], s4
    # run index 10 + 2 i (seeds, RULES 4.7): each control of 1abc08ac keeps its place; K3_<v>_obs takes the joint
    # K3_<v>'s place and the land variants come last, so no other setting's seeds change
    old = ("K1_mc_plus K1_group_mc K2_n100 K2_n400 K3_ml_only K3_s060 K3_s075 K3_Mt25 K3_Mt40 K4_tierAB K5_err_half "
           "K5_err_double K6_eta_minus K6_eta_plus K6_df10 K6_df13 K6_df20 K6_families K7_v61 K8_largest_out K9_window "
           "K10_no1h60d K10_ge1d K11_w0 K11_w1 K11_w2 K12_no_stic K13_full_fit K14_kernel_x3 K14_q25 K15_tmem100 "
           "K16_nomag K17_external K18_no_gaps").split()
    old_v4b = "K4_noqc K4_v61tierABC K4_no_above_surface K_shared K3_obs_hi K3_obs_lo".split()
    for v4b, before in ((False, old), (True, old + old_v4b)):
        now = R.control_names(v4b)
        moved = [n + "_obs" if n in ("K3_s060", "K3_s075", "K3_Mt25", "K3_Mt40") else n for n in before]
        assert now[:len(before)] == moved and now[len(before):] == [f"K3_{v}_land" for v in want], now


def test_k3_one_conversion_per_pair_and_segment():
    """P-18 (a), review EL-261 (R1): for each K3 variant, each segment of SEG_ORDER and an unknown name get the
    variant's conversion from exactly one of K3_<v>_obs and K3_<v>_land and the main conversion from the other, after
    control_plan on a v6, a v4B (v4B M) and a v4B v61M run; the class of a segment is the same on the three, and the
    ocean-bottom class is OBS_SEGMENTS. Fails at 1abc08ac (no K3_CONV)."""
    import s1_run as R
    import s1_tests as TS
    never = lambda: (_ for _ in ()).throw(AssertionError("v6.1 md5 read"))  # noqa: E731
    ML, is_mw = np.array([1.5, 2.5, 3.5]), np.zeros(3, bool)
    main = TS.mw_from_m(ML, is_mw, **TS.CONV)
    cls = {}
    for v, cv in R.K3_CONV.items():
        assert not np.allclose(TS.mw_from_m(ML, is_mw, **cv), main), v
        for v4b, mag in ((False, ""), (True, C.MAG_V4BM), (True, C.MAG_V61M)):
            pair = [f"K3_{v}_obs", f"K3_{v}_land"]
            assert all(R.control_names(v4b).count(n) == 1 for n in pair)
            sp = {n: R.control_plan(n, R.CONTROLS[n], v4b, mag, False, True, never) for n in pair}
            assert all(k == "" for _, k in sp.values())
            for s in list(C.SEG_ORDER) + ["UNKNOWN_SEG"]:
                got = [n for n in pair if R.conv_of(sp[n][0], s) == cv]
                kept = [n for n in pair if R.conv_of(sp[n][0], s) == TS.CONV]
                assert len(got) == 1 and len(kept) == 1, (v, s, got, kept)
                c = got[0].rsplit("_", 1)[1]
                assert cls.setdefault(s, c) == c, s
    assert {s for s, c in cls.items() if c == "obs"} == set(C.OBS_SEGMENTS)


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
