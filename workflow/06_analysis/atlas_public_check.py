#!/usr/bin/env python3
"""Checks of a public atlas build (D-B163, D-B164): expected event counts from the source files, and what the page embeds.

1. Expected counts, computed from the catalog files without the builder's code, written as JSON for atlas_check.js:
     <out>/expect_m2.json    events drawn at Min M 2.0 per view (round(M * 100) >= 200, the page's int16 magnitudes)
     <out>/expect_all.json   events drawn at every magnitude per view
     <out>/expect_qc.json    events drawn with "QC only" (>= 4 P and >= 4 S picks of the catalog shown) in v4.1, v4B
   v4.1: every event of the v4 csv, Route A magnitudes (converged, D-B091; mag_paths.v41()).
   v4B: every row of McBrearty's file, his magnitude column. Compare (v4.1 A, v4B B): v4.1 events with a v4B event of
   the same raw_ID, v4B magnitudes.
2. The page: the catalog list (exactly v4.1, v4B: D-B164 removed the v4-NLL3D iteration-1 view), the event arrays, Mc
   sets, Cluster and Moves layers of the embedded payload, and a scan of the whole HTML for v5 / v6 catalog strings
   (payload hits are errors; template-code hits are listed) and for v4-NLL3D strings (any hit is an error).

  LD_LIBRARY_PATH=.pixi/envs/default/lib .pixi/envs/default/bin/python workflow/06_analysis/atlas_public_check.py \\
      --page /tmp/atlas.html --out /tmp/atlas_check [--v4b data/catalog_v4B/Cascadia_relocated_file_ver_2.csv]
Exit 1 on any payload error.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "workflow" / "05_magnitude"))
import mag_paths  # noqa: E402

MAIN = Path("/home/mdenolle/cascadia_obs_ensemble")
KEEP = ["v4.1", "v4B"]                           # D-B164 (d): the public atlas shows v4.1 and v4B only
GONE = ["v5.0", "v5.1", "v6.0", "v6.1", "v6.2", "v6.3"]
SCAN = GONE + ["SSST", "NLL-coherence", "mc_maps_v5", "mc_maps_v6", "events_zbz", "families_zbz", "loc_source"]
# the removed v4-NLL3D iteration-1 view (registry id, label, method, file name): an error anywhere in the HTML
SCAN_NLL3D = ["NLL3D", "v4-NLL", "iteration 1", "static station terms", "trackA", "iter1", "vpvs176", "CRESCENT Gen0",
              "tiers A-D"]


def ian(path):
    d = pd.read_csv(path, skipinitialspace=True, na_values=["nan"])
    d.columns = [c.strip() for c in d.columns]
    return d


def m2(M):
    M = np.asarray(M, float)
    return int((np.isfinite(M) & (np.round(M * 100) >= 200)).sum())


def expected(v4b_file):
    v4 = ian(MAIN / "data" / "catalog_v4" / "Cascadia_relocated_catalog_v4.csv")
    mag = pd.read_csv(mag_paths.v41()).drop_duplicates("event_id").set_index("event_id")["M"]
    M4 = mag.reindex(v4["ID"]).to_numpy(float)
    b = ian(v4b_file)
    has = v4["raw_ID"].notna()
    both = v4[has]["raw_ID"].astype("int64").isin(b["raw_ID"].astype("int64"))
    bm = b.set_index(b["raw_ID"].astype("int64"))["magnitude"]
    Mc = bm.reindex(v4[has][both]["raw_ID"].astype("int64")).to_numpy(float)
    e2 = {"v4.1": m2(M4), "v4B": m2(b["magnitude"]), "Compare": m2(Mc)}
    qc = lambda d: int(((d["Num_p_picks"] >= 4) & (d["Num_s_picks"] >= 4)).sum())   # QC filter: >= 4 P and >= 4 S
    eq = {"v4.1": qc(v4), "v4B": qc(b)}
    ea = {"v4.1": len(v4), "v4B": len(b), "Compare": int(both.sum())}
    info = dict(v4_events=len(v4), v4_with_M=int(np.isfinite(M4).sum()),
                v4b_events=len(b), v4b_with_M=int(b["magnitude"].notna().sum()), matched_raw_id=int(both.sum()),
                v4b_only=int(len(b) - both.sum()), v4_only=int(len(v4) - both.sum()), mag_file=str(mag_paths.v41()))
    return e2, ea, eq, info


def payload(page: Path):
    h = page.read_text()
    i = h.find('{"meta":')
    p, end = json.JSONDecoder().raw_decode(h[i:])
    return h, p, (i, i + end)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--page", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--v4b", default=str(MAIN / "data" / "catalog_v4B" / "Cascadia_relocated_file_ver_2.csv"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    e2, ea, eq, info = expected(a.v4b)
    (out / "expect_m2.json").write_text(json.dumps(e2, indent=1))
    (out / "expect_qc.json").write_text(json.dumps(eq, indent=1))
    (out / "expect_all.json").write_text(json.dumps(ea, indent=1))
    print("expected events drawn at Min M 2.0:", e2)
    print("expected events drawn at every magnitude:", ea)
    print("expected events drawn with QC only (>= 4 P and >= 4 S, the catalog's own pick counts):", eq)
    print("sources:", info)

    page = Path(a.page)
    h, p, (i0, i1) = payload(page)
    bad = 0
    m = p["meta"]; ev = m["events"]
    ids = [c["id"] for c in ev["cats"]]
    print(f"page: {page} ({page.stat().st_size / 1e6:.1f} MB); catalogs {ids}; relocated (Compare B) "
          f"{ids[ev['rel']]}; moves {ev['moves']}; clusters {None if not ev['clu'] else ev['clu']['cat_id']}; "
          f"Mc sets {[s['cat'] for s in (m['mc'] or {}).get('sets', [])]}; model {m['tomo']['version'] if m['tomo'] else None}")
    if ids != KEEP:
        print(f"ERROR catalogs {ids}, expected {KEEP}"); bad += 1
    if any(c.get("has_tiers") for c in ev["cats"]):   # the tier colours and filter were v4-NLL3D's (the only tier catalog)
        print("ERROR a catalog with tier classes is on the page"); bad += 1
    if ev["moves"] is not None or ev["clu"] is not None:
        print("ERROR Moves or Cluster layer present"); bad += 1
    if m["mc"] and [s["cat"] for s in m["mc"]["sets"]] != ["v4.1"]:
        print("ERROR Mc sets other than v4.1"); bad += 1
    keys = list(p["events"]["table"])
    pc = re.compile(r"c\d+_")
    per = sorted({k.split("_")[0] for k in keys if pc.match(k)})
    base = [k for k in keys if not pc.match(k)]
    print(f"event arrays: {len(keys)}; per-catalog prefixes {per}; base {base}")
    if per != [f"c{k}" for k in range(1, len(ids))]:
        print("ERROR per-catalog arrays for catalogs not on the page"); bad += 1
    js = json.dumps(p)
    for s in SCAN:
        n_pay = js.count(s)
        n_all = h.count(s)
        if n_pay:
            ctx = [js[max(0, k.start() - 60):k.start() + 60] for k in re.finditer(re.escape(s), js)][:3]
            print(f"ERROR payload holds '{s}' {n_pay}x: {ctx}"); bad += 1
        if n_all - n_pay:
            lines = [ln.strip()[:110] for ln in (h[:i0] + h[i1:]).splitlines() if s in ln]
            print(f"note: template code mentions '{s}' {n_all - n_pay}x (code comments / generic text, no data): {lines[:2]}")
    for s in SCAN_NLL3D:
        n_all = h.count(s)
        if n_all:
            ctx = [h[max(0, k.start() - 60):k.start() + 60] for k in re.finditer(re.escape(s), h)][:3]
            print(f"ERROR the page holds '{s}' {n_all}x: {ctx}"); bad += 1
    print(f"v4-NLL3D strings {SCAN_NLL3D}: " + ("none on the page" if not any(h.count(s) for s in SCAN_NLL3D) else "FOUND"))
    if not 5e6 < page.stat().st_size < 40e6:
        print("ERROR page size outside 5-40 MB"); bad += 1
    print(f"payload errors: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
