#!/usr/bin/env python3
"""Code fix CF1 (RULES_catalog_tests.md section 17, 2026-12-07): s1_common.make_seg gives the event ids in the time
order of the segment arrays, so control K6_families matches its families to the right events on a catalog file that
is not sorted by time (v6.1 is not). Test of the point-process review of amendment A3 (finding F8), on fake data only:
the 12-05 dry-run fake catalog (v6.1 layout), rows shuffled. Run: python test_s1_common.py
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
