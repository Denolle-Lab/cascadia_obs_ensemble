"""Forward check (rule G6) of bayes1d's C forward backend for B2a, extended to 250 km.

  python tools/fwdcheck250.py --out <dir> --work <scratch> --indep <dir with VB1-A va_fwd.py> \
      --syn <dataset.npz> --truth <truth.json> [--nproc 6] [--h 0.05,0.025]

Candidate: bayes1d.cforward (the C port used by the B2a chains), raw first-arrival times, no terms.
References:
  exact_seismo  `seismo forward reference` (seismo_agents.locate1d, exact layered). Its on-interface defect (P-DF3)
                is avoided: rows whose source lies exactly on a layer top are left out of this reference (they are
                covered by exact_indep).
  exact_indep   VB1-A's independent exact code (va_fwd.py: bisection on the take-off angle, head waves with an
                inclusive interface rule), every row.
  numpy         bayes1d.forward (the B1 numpy forward; same algorithm, identity check of the port).
  nll_fine      NonLinLoc Grid2Time 2D (Podvin-Lecomte finite-difference eikonal, another algorithm family), h = 0.025 km;
  nll_rich      Richardson extrapolation from h 0.05 and 0.025 km.
Rows: three model classes (oceanic Kuna 2020 Blanco column, thin slow top 0.4 km with Vs 0.40 km/s, wedge column
with a 3 s vertical S delay), P and S, distance 0-250 km, source 0.05-30 km below the station surface. Real paths: every
syn50 pick at the true hypocentres (station-hung column, receiver at depth 0) in each of the three columns, against
exact_indep and numpy.
Each candidate/reference pair goes through `seismo forward compare` (median, p95 and max |dt|, trends with distance and
depth); a combined checks file is written to <out>/../checks/forward/forward_check.json.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))
import fwdcheck as F1  # noqa: E402
from bayes1d import __version__  # noqa: E402
from bayes1d.cforward import first_arrival_c, first_arrival_ps, info as cinfo  # noqa: E402
from bayes1d.forward import first_arrival  # noqa: E402

DMAX250 = 252.0
DIST = np.r_[F1.DISTANCES, np.arange(155.0, 250.1, 5.0)]
SEISMO = os.environ.get("SEISMO_BIN", "/home/mdenolle/wt_agents_v1/plugins/seismo-agents/bin/seismo")  # as fwdcheck.py
TOL = {"P": (0.02, 0.05), "S": (0.035, 0.0875)}


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    return r.returncode, r.stdout, r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--indep", required=True)
    ap.add_argument("--syn", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--nproc", type=int, default=6)
    ap.add_argument("--h", default="0.05,0.025")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(a.work)
    sys.path.insert(0, a.indep)
    import va_fwd as VA  # noqa: E402

    hs = sorted((float(x) for x in a.h.split(",")), reverse=True)
    F1.DMAX = DMAX250                                   # NLL grids to 252 km (module global read by nll_grid)
    jobs = [(m, ph, h, str(work / f"{m}_{ph}_h{h:g}")) for m in F1.MODELS for ph in ("P", "S") for h in hs]
    with ProcessPoolExecutor(a.nproc) as ex:
        paths = list(ex.map(F1.nll_grid, jobs))
    grids = {(j[0], j[1], j[2]): np.load(p) for j, p in zip(jobs, paths)}

    rows, mrows = [], []
    for name, (tops, vp, vs) in F1.MODELS.items():
        tops = np.array(tops, float)
        for k in range(len(tops)):
            mrows.append(dict(model=name, layer_top_km_below_station_surface=tops[k], vp=vp[k], vs=vs[k]))
        for ph, v in (("P", vp), ("S", vs)):
            v = np.array(v, float)
            Dg, Zg = np.meshgrid(DIST, F1.DEPTHS, indexing="ij")
            D, Z = Dg.ravel(), Zg.ravel()
            row = dict(model=name, phase=ph, distance_km=D, source_depth_km=Z, receiver_depth_km=0.0,
                       t_c=first_arrival_c(tops, v, D, Z, 0.0), t_numpy=first_arrival(tops, v, D, Z, 0.0),
                       t_exact_indep=VA.first_arrival(tops, v, D, Z, 0.0),
                       on_interface=np.isin(np.round(Z, 9), np.round(tops[1:], 9)))
            for h in hs:
                g = grids[(name, ph, h)]
                iy = np.rint(D / h).astype(int)
                iz = np.rint((Z - F1.ZMIN) / h).astype(int)
                assert np.allclose(iy * h, D) and np.allclose(F1.ZMIN + iz * h, Z)
                row[f"t_nll_h{h:g}"] = g[iy, iz]
            row["t_nll_rich"] = 2 * row[f"t_nll_h{hs[-1]:g}"] - row[f"t_nll_h{hs[-2]:g}"]
            rows.append(pd.DataFrame(row))
    tab = pd.concat(rows, ignore_index=True)
    # exact_seismo on the rows off interfaces, one model file per column
    tab["t_exact_seismo"] = np.nan
    for name, (tops, vp, vs) in F1.MODELS.items():
        mdir = work / "seismo_ref" / name
        mdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(dict(depth_km=tops, vp=vp, vs=vs)).to_csv(mdir / "model.csv", index=False)
        sel = (tab.model == name) & ~tab.on_interface
        g = tab.loc[sel, ["phase", "source_depth_km", "receiver_depth_km", "distance_km"]]
        g.to_csv(mdir / "geometry.csv", index=False, float_format="%.6f")
        rc, so, se = run([SEISMO, "forward", "reference", "--model", str(mdir / "model.csv"), "--geometry",
                          str(mdir / "geometry.csv"), "--out", str(mdir / "reference.csv")])
        if rc != 0:
            raise RuntimeError(f"seismo forward reference failed for {name}: {so} {se}")
        r = pd.read_csv(mdir / "reference.csv")
        assert len(r) == sel.sum()
        tab.loc[sel, "t_exact_seismo"] = r.time_s.values
    fine = f"t_nll_h{hs[-1]:g}"
    for ref in ("numpy", "exact_indep", "exact_seismo", "nll_rich"):
        tab[f"dt_{ref}"] = tab.t_c - tab[f"t_{ref}"]
    tab["dt_nll_fine"] = tab.t_c - tab[fine]
    tab.to_csv(out / "table.csv", index=False, float_format="%.7f")
    pd.DataFrame(mrows).to_csv(out / "models.csv", index=False)

    # real syn50 paths at the true hypocentres, every column
    z = np.load(a.syn, allow_pickle=False)
    t = json.loads(Path(a.truth).read_text())
    pe, ps, pph = z["pk_ev"], z["pk_sta"], z["pk_ph"]
    ex, ey, ez = (np.array(t[k], float) for k in ("ev_x", "ev_y", "ev_z"))
    D = np.ascontiguousarray(np.hypot(ex[pe] - z["sta_x"][ps], ey[pe] - z["sta_y"][ps]))
    zc = np.ascontiguousarray(ez[pe] - z["sta_w"][ps])
    prow = []
    for name, (tops, vp, vs) in F1.MODELS.items():
        tops, vp, vs = (np.array(x, float) for x in (tops, vp, vs))
        tc = first_arrival_ps(tops, vp, vs, D, zc, np.ascontiguousarray(pph, dtype=np.int32))
        tn = np.where(pph == 0, first_arrival(tops, vp, D, zc, 0.0), first_arrival(tops, vs, D, zc, 0.0))
        ti = np.where(pph == 0, VA.first_arrival(tops, vp, D, zc, 0.0), VA.first_arrival(tops, vs, D, zc, 0.0))
        prow.append(pd.DataFrame(dict(model=name, phase=np.where(pph == 0, "P", "S"), distance_km=D,
                                      source_depth_km=zc, receiver_depth_km=0.0, t_c=tc, t_numpy=tn, t_exact_indep=ti)))
    paths = pd.concat(prow, ignore_index=True)
    paths["dt_numpy"] = paths.t_c - paths.t_numpy
    paths["dt_exact_indep"] = paths.t_c - paths.t_exact_indep
    paths.to_csv(work / "real_paths_table.csv", index=False, float_format="%.7f")   # private geometry: /wd4 only

    # seismo forward compare per model and reference
    checks, summ = [], []
    refs = {"exact_seismo": "seismo forward reference (seismo_agents.locate1d exact layered), sources off interfaces",
            "exact_indep": "VB1-A independent exact code (va_fwd.py)",
            "numpy": "bayes1d.forward numpy (B1), identity check of the C port",
            "nll_fine": "NonLinLoc Grid2Time 2D h=0.025 km",
            "nll_rich": "NonLinLoc Richardson (0.05, 0.025 km)"}
    for name in F1.MODELS:
        sel = tab.model == name
        base = tab.loc[sel, ["phase", "source_depth_km", "receiver_depth_km", "distance_km"]]
        cdir = out / "compare" / name
        cdir.mkdir(parents=True, exist_ok=True)
        for ref, lab in refs.items():
            col = fine if ref == "nll_fine" else f"t_{ref}"
            ok = tab.loc[sel, col].notna().values
            base[ok].assign(time_s=tab.loc[sel, "t_c"].values[ok]).to_csv(cdir / f"candidate_{ref}.csv", index=False,
                                                                          float_format="%.7f")
            base[ok].assign(time_s=tab.loc[sel, col].values[ok]).to_csv(cdir / f"reference_{ref}.csv", index=False,
                                                                       float_format="%.7f")
            odir = cdir / ref
            rc, so, se = run([SEISMO, "forward", "compare", "--candidate", str(cdir / f"candidate_{ref}.csv"),
                              "--reference", str(cdir / f"reference_{ref}.csv"), "--out-dir", str(odir), "--label",
                              f"bayes1d {__version__} C forward vs {lab}, {name}, 0-250 km"])
            (odir / "compare_stdout.json").write_text(so)
            res = json.loads(so) if so.strip().startswith("{") else dict(error=se)
            checks.append(dict(model=name, reference=ref, exit_code=rc, result=res))
            for ph in ("P", "S"):
                m = sel & (tab.phase == ph) & tab[col].notna()
                dt = tab.loc[m, "t_c"] - tab.loc[m, col]
                summ.append(dict(model=name, reference=ref, phase=ph, n=int(m.sum()), median_dt_s=float(dt.median()),
                                 p95_abs_dt_s=float(dt.abs().quantile(0.95)), max_abs_dt_s=float(dt.abs().max()),
                                 n_beyond_150km=int((tab.loc[m, "distance_km"] > 150).sum()),
                                 max_abs_dt_beyond_150km_s=float(dt[tab.loc[m, "distance_km"] > 150].abs().max()),
                                 compare_exit=rc))
    for name in F1.MODELS:
        for ph in ("P", "S"):
            for ref in ("exact_indep", "numpy"):
                m = (paths.model == name) & (paths.phase == ph)
                dt = paths.loc[m, f"dt_{ref}"]
                summ.append(dict(model=name, reference=ref + "_syn50_real_paths", phase=ph, n=int(m.sum()),
                                 median_dt_s=float(dt.median()), p95_abs_dt_s=float(dt.abs().quantile(0.95)),
                                 max_abs_dt_s=float(dt.abs().max()),
                                 n_beyond_150km=int((paths.loc[m, "distance_km"] > 150).sum()),
                                 max_abs_dt_beyond_150km_s=float(dt[paths.loc[m, "distance_km"] > 150].abs().max()),
                                 compare_exit=None))
    S = pd.DataFrame(summ)
    exact = S.reference.isin(["exact_seismo", "exact_indep", "numpy", "exact_indep_syn50_real_paths",
                              "numpy_syn50_real_paths"])
    S["verdict"] = "pass"
    S.loc[exact & (S.max_abs_dt_s > 1e-5), "verdict"] = "fail"
    nll = S.reference.isin(["nll_fine", "nll_rich"])
    for i in S.index[nll]:
        b, p95 = TOL[S.loc[i, "phase"]]
        if abs(S.loc[i, "median_dt_s"]) > b or S.loc[i, "p95_abs_dt_s"] > p95 or S.loc[i, "compare_exit"] not in (0,):
            S.loc[i, "verdict"] = "fail"
    S.to_csv(out / "forward_check_summary.csv", index=False, float_format="%.7f")
    now = run(["date", "-Iseconds"])[1].strip()
    git = run(["git", "-C", str(HERE), "rev-parse", "HEAD"])[1].strip()
    combined = dict(command="compare (combined by bayes1d tools/fwdcheck250.py)", generated_at=now,
                    label=f"bayes1d {__version__} (commit {git[:8]}) C forward backend, raw first-arrival times, "
                          "0-250 km, three model classes, P and S, against two exact codes, the numpy forward and "
                          "NonLinLoc Grid2Time 2D; plus every syn50 path at the truth against the independent exact "
                          "code",
                    candidate="bayes1d.cforward (C port of bayes1d.forward)", cforward=cinfo(),
                    verdict="pass" if (S.verdict == "pass").all() else "fail",
                    rule="exact references: max |dt| <= 1e-5 s; NonLinLoc: median and p95 within the seismo forward "
                         "compare defaults (P 0.02/0.05 s, S 0.035/0.0875 s) and compare exit 0",
                    summary=S.to_dict("records"), compare=checks,
                    draft_test_run="region config signed_off: null")
    cdir = out.parent / "checks" / "forward"
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "forward_check.json").write_text(json.dumps(combined, indent=1, default=str))
    print(json.dumps(dict(verdict=combined["verdict"], rows=len(tab), real_paths=len(paths),
                          fails=S[S.verdict != "pass"][["model", "reference", "phase", "max_abs_dt_s"]].to_dict("records")),
                     indent=1))


if __name__ == "__main__":
    main()
