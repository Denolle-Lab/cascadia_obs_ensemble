#!/usr/bin/env python3
"""Code fix CF1 (RULES_catalog_tests.md section 17, 2026-12-07): s1_common.make_seg gives the event ids in the time
order of the segment arrays, so control K6_families matches its families to the right events on a catalog file that
is not sorted by time (v6.1 is not). Test of the point-process review of amendment A3 (finding F8), on fake data only:
the 12-05 dry-run fake catalog (v6.1 layout), rows shuffled.
Code fix CF4 (RULES 17, P-16): exact integer-tenth magnitude bins in the Mc estimator (a magnitude on a tenth goes in
the upper bin) and K1_mc_plus as RULES 11 writes it (Mc_C + 0.3, uniform run only); synthetic magnitudes only.
Run: python test_s1_common.py
"""
from __future__ import annotations

import subprocess
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

import s1_common as C
import s1_run as R

HERE = Path(__file__).resolve().parent
FAKE = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/s1/dryrun/fake_catalog.csv")
INV = HERE.parents[1] / "data/paper_plan/cascade_driven/s1/inventory"
TMP = Path(tempfile.mkdtemp(prefix="s1_common_test_"))


def _common_342ef82d():
    """s1_common.py as committed at 342ef82d (before CF1), loaded with this folder's imports."""
    src = subprocess.run(["git", "-C", str(HERE), "show", "342ef82d:workflow/12_cascade_driven/s1_common.py"],
                         capture_output=True, text=True, check=True).stdout
    src = src.replace("HERE = Path(__file__).resolve().parent", f"HERE = Path({str(HERE)!r})")
    m = types.ModuleType("s1_common_342ef82d")
    m.__file__ = str(HERE / "s1_common_342ef82d.py")
    exec(compile(src, m.__file__, "exec"), m.__dict__)
    return m


def _one_family_sets(seg, fam, true_ids):
    """Number of K6 member sets (R.family_members) whose events all belong to one true family, and their count."""
    fid_of = fam.set_index("event_id").family_id
    mem = R.family_members(seg, fam)
    ok = sum(int(len(set(fid_of.reindex(true_ids[m]).values)) == 1) for m in mem)
    return ok, len(mem)


def test_make_seg_ids_follow_time_order():
    old = _common_342ef82d()
    f = pd.read_csv(FAKE, low_memory=False).sample(frac=1.0, random_state=3).reset_index(drop=True)
    p = TMP / "fake_shuffled.csv"
    f.to_csv(p, index=False)
    E = C.load_events(p)
    ep, gp = pd.read_csv(INV / "epochs.csv"), pd.read_csv(INV / "gaps.csv")
    s = E.seg.value_counts().index[0]
    mc = float(np.nanmin(E.M))
    new_seg = C.make_seg(E, s, mc, ep_tab=ep, gap_tab=gp)
    old_seg = old.make_seg(E, s, mc, ep_tab=ep, gap_tab=gp)
    tday = E.set_index("ID").tday
    assert np.allclose(tday.loc[new_seg.ids].values, new_seg.t)                   # aligned with the arrays
    mis = float(np.mean(~np.isclose(tday.loc[old_seg.ids].values, old_seg.t)))
    assert mis > 0.5, mis                                                         # the old ids were not
    for k in ("t", "M", "x", "y", "herr", "is_target"):
        assert np.array_equal(getattr(new_seg, k), getattr(old_seg, k)), k        # arrays unchanged
    # fake families: time-contiguous runs of 8 target events of the segment, keyed by ID
    g = E[(E.seg == s) & (E.M >= mc - 1e-9)].sort_values("tday", kind="stable")
    fam = pd.DataFrame(dict(event_id=g.ID.values, family_id=np.arange(len(g)) // 8 + 1))
    ok_new, n_new = _one_family_sets(new_seg, fam, new_seg.ids)
    ok_old, n_old = _one_family_sets(old_seg, fam, new_seg.ids)
    print(f"  segment {s}: K6 member sets that are one true family: fixed {ok_new} of {n_new}, "
          f"342ef82d {ok_old} of {n_old}; old ids misaligned {mis:.3f}")
    assert n_new > 0 and ok_new == n_new
    assert ok_old < 0.5 * max(n_old, 1)
    # a file sorted by time: old and new ids agree
    ps = TMP / "fake_sorted.csv"
    f.sort_values(["time", "ID"], kind="stable").to_csv(ps, index=False)
    Es = C.load_events(ps)
    a = C.make_seg(Es, s, mc, ep_tab=ep, gap_tab=gp)
    b = old.make_seg(Es, s, mc, ep_tab=ep, gap_tab=gp)
    assert np.array_equal(a.ids, b.ids)



# ---------------------------------------------------------------- code fix CF4 (RULES 17; P-16): magnitude bins, K1
PRE_CF4 = "718fc1ad"                     # the branch head before CF4 (S1 code as at 523041cc)


def _module_at(commit, name):
    """workflow/12_cascade_driven/<name>.py as committed at `commit`, loaded with this folder's imports."""
    src = subprocess.run(["git", "-C", str(HERE), "show", f"{commit}:workflow/12_cascade_driven/{name}.py"],
                         capture_output=True, text=True, check=True).stdout
    src = src.replace("HERE = Path(__file__).resolve().parent", f"HERE = Path({str(HERE)!r})")
    m = types.ModuleType(f"{name}_{commit}")
    m.__file__ = str(HERE / f"{name}_{commit}.py")
    exec(compile(src, m.__file__, "exec"), m.__dict__)
    return m


def test_cf4_tenth_bins():
    """A magnitude on a tenth goes in the upper bin, robust to float error; mid-bin values are unchanged."""
    v = np.array([0.3, 4.85, 2.9999999999, -0.1, 2.6, 2.95, 0.0, -2.0, 2.9999994, 7.95])
    want = np.array([3, 48, 30, -1, 26, 29, 0, -20, 29, 79])
    got = C.tenth_bin(v)
    assert np.array_equal(got, want), got
    # the float edges used before CF4 put 0.3, -0.1, 2.6 and 0.0 in the bin below
    old_k = np.digitize(v, np.arange(-2, 8, 0.1)) - 1 - 20
    assert list(old_k[[0, 3, 4, 6]]) == [2, -2, 25, -1], old_k


def test_cf4_mc_on_tenths():
    """60 events at M 3.1 and 59 at 3.05: the mode bin is [3.1, 3.2), so Mc = 3.1 + 0.05 + 0.2 = 3.35. The code before
    CF4 put the 60 events at 3.1 in [3.0, 3.1) and gave 3.25."""
    old = _module_at(PRE_CF4, "s1_common")
    m = np.r_[np.full(60, 3.1), np.full(59, 3.05)]
    assert np.isclose(C.mc_maxc(m), 3.35), C.mc_maxc(m)
    assert np.isclose(old.mc_maxc(m), 3.25), old.mc_maxc(m)
    # magnitudes written to 0.01 (as catalogs write them): each value on a tenth moves up one bin
    rng = np.random.default_rng(4)
    m2 = np.round(rng.exponential(1 / np.log(10), 5000) + 1.0, 2)
    on = np.isclose(m2 * 10, np.round(m2 * 10))
    assert on.sum() > 300
    k_new, k_old = C.tenth_bin(m2), np.digitize(m2, np.arange(-2, 8, 0.1)) - 1 - 20
    assert np.array_equal(k_new[on], k_old[on] + 1) and np.array_equal(k_new[~on], k_old[~on])


def test_cf4_mc_unchanged_off_tenths():
    """Magnitudes off the tenths (continuous values): Mc is bit-identical to the code before CF4, in 300 of 300
    samples; nmin and non-finite values are handled as before."""
    old = _module_at(PRE_CF4, "s1_common")
    rng = np.random.default_rng(11)
    for i in range(300):
        n = int(rng.integers(40, 3000))
        m = rng.exponential(1 / np.log(10) / rng.uniform(0.7, 1.3), n) + rng.uniform(-0.5, 3.0)
        m[rng.random(n) < 0.02] = np.nan
        a, b = C.mc_maxc(m), old.mc_maxc(m)
        assert (np.isnan(a) and np.isnan(b)) or a == b, (i, a, b)
    assert np.isnan(C.mc_maxc(np.full(49, 2.0))) and np.isfinite(C.mc_maxc(np.full(50, 2.0)))


def test_cf4_one_estimator():
    """The planning inventory and the runner use the same estimator (s1_inventory imports s1_common.mc_maxc)."""
    import s1_inventory as INVM
    assert INVM.mc_maxc is C.mc_maxc
    src = "".join(p.read_text() for p in HERE.glob("s1_*.py"))
    assert "np.arange(-2, 8, 0.1))" not in src.replace("MC_EDGES = np.arange(-2, 8, 0.1)", "")


def test_cf4_k1_uniform_only():
    """K1_mc_plus. CF4 (RULES 11 as written then): the uniform run at Mc_C + 0.3, the segment run at each Mc_s.
    Amendment K1, option (b) of Q6: the segment run at each Mc_s + 0.3 again, as the code before CF4 had it."""
    old = _module_at(PRE_CF4, "s1_run")
    mct = pd.DataFrame(dict(seg=["BL", "GR", "GP", "MTJ"], role=["hot", "hot", "cold", "cold"],
                            Mc_s=[1.75, 2.15, 2.05, 1.85], Mc_C=2.15, testable_Mcs=True))
    def mk(mod, spec):
        S = mod.Setting.__new__(mod.Setting)
        S.spec, S.mct = spec, mct
        return S
    new_k1, old_k1, main = mk(R, R.CONTROLS["K1_mc_plus"]), mk(old, old.CONTROLS["K1_mc_plus"]), mk(R, {})
    assert main.mc_of("segment") == dict(zip(mct.seg, mct.Mc_s))
    assert all(np.isclose(new_k1.mc_of("segment")[s], v + 0.3) for s, v in zip(mct.seg, mct.Mc_s))   # Q6 (b)
    assert new_k1.mc_of("segment") == old_k1.mc_of("segment")                  # as before CF4
    assert all(np.isclose(v, 2.45) for v in new_k1.mc_of("uniform").values())
    assert all(np.isclose(old_k1.mc_of("segment")[s], v + 0.3) for s, v in zip(mct.seg, mct.Mc_s))
    assert new_k1.mc_of("uniform") == old_k1.mc_of("uniform")
    g = mk(R, R.CONTROLS["K1_group_mc"]).mc_of("uniform")                  # K1_group_mc unchanged
    assert g == mk(old, old.CONTROLS["K1_group_mc"]).mc_of("uniform")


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
