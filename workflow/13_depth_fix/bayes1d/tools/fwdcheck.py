"""Forward-operator check of bayes1d (rule G6): raw times against an independent code of another family
(NonLinLoc Grid2Time, Podvin-Lecomte finite-difference eikonal, 2D grids) and an independent exact-1D implementation
(seismo_agents.locate1d, the code behind `seismo forward reference`), P and S, by distance and depth, in three model
classes: a normal oceanic column, a thin slow-top stress column and a wedge-like column (2-3 s vertical S delay).

  python tools/fwdcheck.py --out <dir> [--work <scratch>] [--nproc 6] [--h 0.05,0.025] [--paths paths.csv]

Frame: column depth = km below the station's solid surface (the station sits at depth 0, top layer continued upward).
NonLinLoc grids: flat (no Earth flattening, like bayes1d), slowness of the cell between nodes k and k+1 taken at the
cell centre (NLL applies the value stored at node k to the cell [k, k+1]), every interface on a node, the station on a
node; times read at nodes (no interpolation) for the node table. Richardson extrapolation (first order) from the two
finest spacings. --paths: optional table (phase, distance_km, source_depth_km, model) of production-like paths read
from the finest grid by bilinear interpolation.
Writes: models.csv, table.csv (every row), summary.csv (by model, phase, distance bin, depth bin), the candidate and
reference CSVs for `seismo forward compare`, and NLL logs.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from bayes1d.forward import first_arrival  # noqa: E402

NLLBIN = Path("/wd1/mdenolle_data/reloc_v5/src/NonLinLoc/src/bin")
PLUGIN_LIB = Path("/home/mdenolle/wt_agents_v1/plugins/seismo-agents/lib")

# layer tops (km below the station surface), Vp, Vs
MODELS = {
    # Kuna (2020, OSU thesis, Ch. II Table 1, whole BTFZ), the verified Blanco column of the start-model literature
    # table (blanco_models.csv, datum below seafloor)
    "oceanic_kuna2020": ([0.0, 1.5, 3.3, 7.0], [4.20, 6.00, 6.90, 7.87], [1.56, 3.24, 3.73, 4.55]),
    # stress column: 0.4 km of slow sediment (Vs 0.40 km/s, Vp/Vs 4.25) over oceanic crust and mantle
    "slowtop_0p4km_vs0p40": ([0.0, 0.4, 1.9, 3.9, 6.4], [1.70, 4.50, 6.00, 6.80, 8.00], [0.40, 2.30, 3.30, 3.85, 4.60]),
    # wedge-like column: 3 km of slow wedge sediment, vertical S delay about 3.0 s against Vs 3.5 km/s
    "wedge_3s": ([0.0, 1.0, 3.0, 6.0, 12.0, 20.0], [1.90, 2.80, 4.50, 6.20, 6.80, 7.90],
                 [0.55, 1.20, 2.40, 3.50, 3.90, 4.50]),
}
DISTANCES = np.r_[0.0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12.5, 15, 17.5, 20, 25, np.arange(30, 151, 5)]
DEPTHS = np.r_[0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 7.5, 10, 12.5, 15, 20, 25, 30]
ZMIN, ZMAX, DMAX = -1.0, 41.0, 152.0


def vertical_delay(tops, v, depth, vref):
    tops = np.asarray(tops, float)
    v = np.asarray(v, float)
    bot = np.append(tops[1:], np.inf)
    th = np.clip(np.minimum(bot, depth) - tops, 0, None)
    return float(np.sum(th / v) - depth / vref)


def nll_grid(args):
    """Run Grid2Time for one model, phase and spacing; returns the (ny, nz) time array path."""
    name, ph, h, wd = args
    wd = Path(wd)
    wd.mkdir(parents=True, exist_ok=True)
    out = wd / "times.npy"
    if out.exists():
        return str(out)
    tops, vp, vs = MODELS[name]
    v = np.array(vp if ph == "P" else vs, float)
    tops = np.array(tops, float)
    for t in tops[1:]:
        assert abs(t / h - round(t / h)) < 1e-9, f"interface {t} not on a node at h={h}"
    ny = int(round(DMAX / h)) + 1
    nz = int(round((ZMAX - ZMIN) / h)) + 1
    zc = ZMIN + h * (np.arange(nz) + 0.5)                              # cell centres
    vc = v[np.clip(np.searchsorted(tops, zc, side="right") - 1, 0, len(v) - 1)]
    sl = (h / vc).astype("<f4")
    a = np.broadcast_to(sl[None, None, :], (2, ny, nz)).copy()
    a.tofile(wd / "mod.X.mod.buf")
    (wd / "mod.X.mod.hdr").write_text(f"2 {ny} {nz}  0.000000 0.000000 {ZMIN:f}  {h:f} {h:f} {h:f} SLOW_LEN FLOAT\n"
                                      "TRANSFORM  NONE\n")
    del a
    (wd / "g2t.in").write_text("CONTROL 1 54321\nTRANS NONE\nGTFILES mod t X\nGTMODE GRID2D ANGLES_NO\n"
                               "GTSRCE STA XYZ 0.0 0.0 0.0 0.0\nGT_PLFD 1.0e-3 0\n")
    t0 = time.time()
    with open(wd / "g2t.log", "w") as f:
        subprocess.run([str(NLLBIN / "Grid2Time"), "g2t.in"], cwd=wd, stdout=f, stderr=subprocess.STDOUT, check=True)
    hdr = (wd / "t.X.STA.time.hdr").read_text().split()
    assert int(hdr[1]) == ny and int(hdr[2]) == nz, hdr[:3]
    g = np.fromfile(wd / "t.X.STA.time.buf", "<f4")[: ny * nz].reshape(ny, nz)   # first x plane = the station plane
    assert np.isfinite(g).all() and g.min() >= 0.0, "NLL grid has negative or non-finite times"
    np.save(out, g.astype(np.float64))
    (wd / "run.json").write_text(json.dumps(dict(model=name, phase=ph, h=h, ny=ny, nz=nz, seconds=time.time() - t0)))
    for f in ("mod.X.mod.buf", "t.X.STA.time.buf", "t.X.mod.buf"):
        (wd / f).unlink(missing_ok=True)
    return str(out)


def bilinear(g, h, D, z):
    fy, fz = D / h, (z - ZMIN) / h
    iy = np.clip(np.floor(fy).astype(int), 0, g.shape[0] - 2)
    iz = np.clip(np.floor(fz).astype(int), 0, g.shape[1] - 2)
    ay, az = fy - iy, fz - iz
    return ((1 - ay) * (1 - az) * g[iy, iz] + ay * (1 - az) * g[iy + 1, iz] + (1 - ay) * az * g[iy, iz + 1]
            + ay * az * g[iy + 1, iz + 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--nproc", type=int, default=6)
    ap.add_argument("--h", default="0.05,0.025")
    ap.add_argument("--paths", default=None)
    ap.add_argument("--work", default=None, help="scratch folder for the NLL grids (default <out>/nll_work)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hs = sorted((float(x) for x in a.h.split(",")), reverse=True)
    scratch = Path(a.work) if a.work else out / "nll_work"
    jobs = [(m, ph, h, str(scratch / f"{m}_{ph}_h{h:g}")) for m in MODELS for ph in ("P", "S") for h in hs]
    with ProcessPoolExecutor(a.nproc) as ex:
        paths = list(ex.map(nll_grid, jobs))
    grids = {(j[0], j[1], j[2]): np.load(p) for j, p in zip(jobs, paths)}

    sys.path.insert(0, str(PLUGIN_LIB))
    from seismo_agents.locate1d import Layered1D, first_arrival as plugin_fa

    rows, mrows = [], []
    for name, (tops, vp, vs) in MODELS.items():
        for k in range(len(tops)):
            mrows.append(dict(model=name, layer_top_km_below_station_surface=tops[k], vp=vp[k], vs=vs[k]))
        for ph, v in (("P", vp), ("S", vs)):
            Dg, Zg = np.meshgrid(DISTANCES, DEPTHS, indexing="ij")
            D, Z = Dg.ravel(), Zg.ravel()
            t, kind = first_arrival(tops, v, D, Z, 0.0, return_kind=True)
            tp = np.empty(D.size)
            for z in DEPTHS:
                m = Z == z
                tp[m] = plugin_fa(Layered1D(np.array(tops, float), np.array(v, float)), float(z), 0.0, D[m])[0]
            row = dict(model=name, phase=ph, distance_km=D, source_depth_km=Z, receiver_depth_km=0.0,
                       t_bayes1d=t, kind=kind, t_exact_plugin=tp)
            for h in hs:
                g = grids[(name, ph, h)]
                iy = np.rint(D / h).astype(int)
                iz = np.rint((Z - ZMIN) / h).astype(int)
                assert np.allclose(iy * h, D) and np.allclose(ZMIN + iz * h, Z)
                row[f"t_nll_h{h:g}"] = g[iy, iz]
            if len(hs) >= 2:
                row["t_nll_rich"] = 2 * row[f"t_nll_h{hs[-1]:g}"] - row[f"t_nll_h{hs[-2]:g}"]
            rows.append(pd.DataFrame(row))
    tab = pd.concat(rows, ignore_index=True)
    fine = f"t_nll_h{hs[-1]:g}"
    tab["dt_nll_fine"] = tab.t_bayes1d - tab[fine]
    if "t_nll_rich" in tab:
        tab["dt_nll_rich"] = tab.t_bayes1d - tab.t_nll_rich
    tab["dt_exact_plugin"] = tab.t_bayes1d - tab.t_exact_plugin
    tab.to_csv(out / "table.csv", index=False, float_format="%.6f")
    pd.DataFrame(mrows).to_csv(out / "models.csv", index=False)
    # vertical delays of the model columns (context: the wedge column must give 2-3 s of vertical S delay)
    vd = [dict(model=n, vertical_S_delay_0_10km_vs_3p5=vertical_delay(t_, s_, 10.0, 3.5),
               vertical_P_delay_0_10km_vs_6p2=vertical_delay(t_, p_, 10.0, 6.2)) for n, (t_, p_, s_) in MODELS.items()]
    pd.DataFrame(vd).to_csv(out / "vertical_delays.csv", index=False, float_format="%.4f")

    # summary by model, phase, distance bin and depth bin
    tab["dbin"] = pd.cut(tab.distance_km, [-0.1, 5, 15, 30, 60, 100, 151])
    tab["zbin"] = pd.cut(tab.source_depth_km, [0, 0.5, 2, 5, 10, 31])
    summ = []
    for col in [c for c in ("dt_nll_fine", "dt_nll_rich", "dt_exact_plugin") if c in tab]:
        for (m, ph), g in tab.groupby(["model", "phase"]):
            summ.append(dict(reference=col, model=m, phase=ph, bin="all", n=len(g), median=g[col].median(),
                             p95_abs=g[col].abs().quantile(0.95), max_abs=g[col].abs().max()))
            for by in ("dbin", "zbin"):
                for b, gg in g.groupby(by, observed=True):
                    summ.append(dict(reference=col, model=m, phase=ph, bin=f"{by}={b}", n=len(gg),
                                     median=gg[col].median(), p95_abs=gg[col].abs().quantile(0.95),
                                     max_abs=gg[col].abs().max()))
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False, float_format="%.5f")

    # tables for `seismo forward compare` (one candidate/reference pair per reference type, all models)
    base = tab[["model", "phase", "source_depth_km", "receiver_depth_km", "distance_km"]].copy()
    # model-specific rows must not collide in compare's join: encode the model in the receiver depth key? no:
    # compare joins on phase + depths + distance, so write one pair of files per model
    for m in MODELS:
        sel = tab.model == m
        cdir = out / "compare" / m
        cdir.mkdir(parents=True, exist_ok=True)
        b = base[sel].drop(columns="model")
        b.assign(time_s=tab.loc[sel, "t_bayes1d"].values).to_csv(cdir / "candidate.csv", index=False,
                                                                  float_format="%.6f")
        b.assign(time_s=tab.loc[sel, fine].values).to_csv(cdir / "reference_nll_fine.csv", index=False,
                                                          float_format="%.6f")
        if "t_nll_rich" in tab:
            b.assign(time_s=tab.loc[sel, "t_nll_rich"].values).to_csv(cdir / "reference_nll_rich.csv", index=False,
                                                                      float_format="%.6f")
        b.assign(time_s=tab.loc[sel, "t_exact_plugin"].values).to_csv(cdir / "reference_exact_plugin.csv",
                                                                      index=False, float_format="%.6f")

    if a.paths:
        p = pd.read_csv(a.paths)
        res = []
        for (m, ph), g in p.groupby(["model", "phase"]):
            tops, vp, vs = MODELS[m]
            v = vp if ph == "P" else vs
            t = first_arrival(tops, v, g.distance_km.values, g.source_depth_km.values, 0.0)
            gg = grids[(m, ph, hs[-1])]
            tn = bilinear(gg, hs[-1], g.distance_km.values, g.source_depth_km.values)
            res.append(g.assign(t_bayes1d=t, t_nll_fine_bilinear=tn, dt=t - tn))
        pd.concat(res).to_csv(out / "paths_table.csv", index=False, float_format="%.6f")
    shutil.rmtree(scratch / "tmp", ignore_errors=True)
    print(json.dumps(dict(rows=len(tab), out=str(out)), indent=1))


if __name__ == "__main__":
    main()
