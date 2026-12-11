"""R1a recovery diagnosis (draft/test run, region config not signed off): why a synthetic event's maximum-likelihood
depth missed the true depth.

  python r1a_recovery_diag.py --recovery RECOVERY.csv --work RECOVERY_WORK --grid-root-fmt FMT --tile NAME=DATASET.npz
      [--tile ...] --g6-meta G6_META.json --bayes1d DIR --out OUTDIR [--min-abs-dz 0.25]

FMT is the grid root with {tile} and {column}, e.g. <g6 work>/sta/{tile}/{column}/g. For each located synthetic event
(all events; the exact-time profile only for |dz| >= --min-abs-dz), with the arrivals NLLoc used (hyp weight > 0) and
the recipe's noise model (pick error and LOCGAU 0.2 s in quadrature), origin time solved in closed form:

  chi2(x, y, z) = sum w (r - rbar_w)^2,  r = t_obs - T(x, y, z),  w = 1 / (err^2 + 0.2^2)

on a lattice around the true epicentre (+-4 km, 0.2 km) and in depth (true depth +-8 km, 0.05 km), T from
  grid  : the recipe's 2-D grids read exactly as NLLoc reads them (nll1d.GridReader);
  exact : bayes1d C forward, station-hung (the times the synthetic picks were made with).
Per event: chi2 and RMS at the truth and at NLLoc's ML hypocentre for both T; depth of the lattice minimum of the grid
misfit (search check: NLLoc's ML against the grid minimum); depth intervals where the profile min_xy chi2(z) is
within 1 and 4 of its minimum (exact T: the depth resolution of the geometry under the recipe's own noise model);
NLLoc's posterior sigma_z. For events with |dz| >= --min-abs-dz also NLLoc's own objective on the same lattice, the
EDT_OT_WT log-likelihood as NLLocLib.c computes it (LOCGAU correlation length 0, no station-density weights):
  ln L = N log( sum_{i<j} exp(-0.5 (r_i - r_j)^2 / s_ij) / sqrt(s_ij) ) + max(-var_OT / mean(sigma^2), log 1e-5),
  s_ij = sigma_i^2 + sigma_j^2, var_OT the pair-probability weighted variance of the per-arrival origin times.
Reading: ML at the lattice maximum of ln L (grid times) = the objective with the grid's millisecond error puts it
there (no search failure); ML away from it = oct-tree resolution.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nll1d as N  # noqa: E402

SIG_MODEL = 0.2


def lattice(x0, y0, z0, zmin, half_xy=4.0, dxy=0.2, half_z=8.0, dzz=0.05, zmax=80.0):
    xs = x0 + np.arange(-half_xy, half_xy + 1e-9, dxy)
    ys = y0 + np.arange(-half_xy, half_xy + 1e-9, dxy)
    zs = np.arange(max(zmin, z0 - half_z), min(zmax, z0 + half_z) + 1e-9, dzz)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    return xs, ys, zs, X.ravel(), Y.ravel(), Z.ravel()


def misfit(T_fn, picks, X, Y, Z):
    """Weighted chi2 (origin time solved) and unweighted RMS at points X, Y, Z. T_fn(sta, phase, X, Y, Z)."""
    S0 = S1 = S2 = 0.0
    U1 = U2 = 0.0
    n = 0
    for sta, ph, t, err in picks:
        T = T_fn(sta, ph, X, Y, Z)
        r = t - T
        w = 1.0 / (err ** 2 + SIG_MODEL ** 2)
        S0, S1, S2 = S0 + w, S1 + w * r, S2 + w * r * r
        U1, U2 = U1 + r, U2 + r * r
        n += 1
    chi2 = S2 - S1 * S1 / S0
    rms = np.sqrt(np.maximum(U2 / n - (U1 / n) ** 2, 0.0))
    return chi2, rms


def edt_lnl(T_fn, picks, X, Y, Z):
    """NLLoc EDT_OT_WT ln(probability density) at points X, Y, Z (NLLocLib.c, correlation length 0)."""
    n = len(picks)
    R = np.empty((n, np.size(X)))
    s2 = np.empty(n)
    for k, (sta, ph, t, err) in enumerate(picks):
        R[k] = t - T_fn(sta, ph, X, Y, Z)
        s2[k] = err ** 2 + SIG_MODEL ** 2
    edt = np.zeros(R.shape[1])
    ot_sum = np.zeros(R.shape[1])
    ot2_sum = np.zeros(R.shape[1])
    ot_w = np.zeros(R.shape[1])
    for i in range(n):
        ot_prob = np.zeros(R.shape[1])
        for j in range(i + 1, n):
            w2 = 1.0 / (s2[i] + s2[j])
            prob = np.exp(-0.5 * (R[i] - R[j]) ** 2 * w2) * np.sqrt(w2)
            edt += prob
            ot_prob += prob
        ot_sum += ot_prob * R[i]
        ot2_sum += ot_prob * R[i] ** 2
        ot_w += ot_prob
    with np.errstate(invalid="ignore", divide="ignore"):
        ot_var = ot2_sum / ot_w - (ot_sum / ot_w) ** 2
        otw = np.maximum(-ot_var / s2.mean(), np.log(1e-5))
        return n * np.log(np.maximum(edt, 1e-300)) + otw


def interval(zs, prof, level):
    m = prof - np.nanmin(prof) <= level
    return (float(zs[m].min()), float(zs[m].max())) if m.any() else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recovery", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--grid-root-fmt", required=True)
    ap.add_argument("--tile", action="append", required=True)
    ap.add_argument("--g6-meta", required=True)
    ap.add_argument("--bayes1d", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-abs-dz", type=float, default=0.25)
    a = ap.parse_args()
    sys.path.insert(0, a.bayes1d)
    from bayes1d.cforward import first_arrival_c

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    g6 = json.loads(Path(a.g6_meta).read_text())
    cols = {c["name"]: N.Column(c["name"], c["tops_km_below_station_surface"], c["vp"], c["vs"])
            for c in g6["columns"]}
    tiles = dict(s.split("=", 1) for s in a.tile)
    rec = pd.read_csv(a.recovery)
    rows, profs = [], []
    for (tname, cname), grp in rec.groupby(["tile", "column"]):
        z = np.load(tiles[tname])
        names = z["sta_names"].astype(str)
        st = {n: (float(x), float(y), float(w)) for n, x, y, w in zip(names, z["sta_x"], z["sta_y"], z["sta_w"])}
        col = cols[cname]
        rd = N.GridReader(a.grid_root_fmt.format(tile=tname, column=cname))
        obs = {}
        for f in sorted((Path(a.work) / tname / cname / "runs").glob("*/events.obs")):
            for eid, pk in N.read_obs(f):
                obs[eid] = pk
        hyps = {}
        for f in sorted((Path(a.work) / tname / cname / "runs").glob("*/loc/loc.*.grid0.loc.hyp")):
            if not f.name.startswith("loc.sum."):
                H = N.parse_hyp(f)
                hyps[H.get("public_id") or f.name.split("_", 1)[1].split(".grid0")[0]] = H

        def T_grid(sta, ph, X, Y, Z):
            return rd.tt(ph, sta, X, Y, Z)

        def T_exact(sta, ph, X, Y, Z):
            sx, sy, sw = st[sta]
            D = np.hypot(np.asarray(X) - sx, np.asarray(Y) - sy)
            v = col.vp if ph == "P" else col.vs
            return first_arrival_c(col.tops, v, np.atleast_1d(D), np.atleast_1d(np.asarray(Z) - sw),
                                   np.zeros(np.atleast_1d(D).size))

        for _, e in grp.iterrows():
            H = hyps[e.eid]
            used = {(p["sta"], p["phase"]) for p in H["phases"] if p["weight"] > 0}
            t0 = np.datetime64(pd.Timestamp(e.t0_true).to_datetime64(), "ns")
            picks = [(s_, p_, (t - t0) / np.timedelta64(1, "ns") * 1e-9, err)
                     for s_, p_, t, err, _ in obs[e.eid] if (s_, p_) in used]
            pts = {"truth": (e.x_true, e.y_true, e.z_true), "ml": (H["x"], H["y"], H["z"])}
            r = dict(tile=tname, column=cname, eid=e.eid, kind=e.kind, n_used=len(picks), nearest_km=e.nearest_km,
                     z_true=e.z_true, z_ml=H["z"], dz=H["z"] - e.z_true, sigma_z_nlloc=np.sqrt(H.get("cov_zz", np.nan)),
                     expect_z=H.get("expect_z", np.nan))
            for lab, (px, py, pz) in pts.items():
                for fn_lab, fn in (("grid", T_grid), ("exact", T_exact)):
                    c2, rm = misfit(fn, picks, np.array([px]), np.array([py]), np.array([pz]))
                    r[f"chi2_{fn_lab}_{lab}"], r[f"rms_ms_{fn_lab}_{lab}"] = float(c2[0]), 1e3 * float(rm[0])
            xs, ys, zs, X, Y, Z = lattice(e.x_true, e.y_true, e.z_true, e.w_local + 0.05)
            big = abs(r["dz"]) >= a.min_abs_dz
            todo = [("grid", T_grid)] + ([("exact", T_exact)] if big else [])
            if big:
                for lab, (px, py, pz) in pts.items():
                    r[f"lnL_edt_grid_{lab}"] = float(edt_lnl(T_grid, picks, np.array([px]), np.array([py]),
                                                              np.array([pz]))[0])
                L = edt_lnl(T_grid, picks, X, Y, Z).reshape(xs.size, ys.size, zs.size)
                k = np.nanargmax(L)
                ix, iy, iz = np.unravel_index(k, L.shape)
                r["z_latmax_edt_grid"] = float(zs[iz])
                r["dh_latmax_edt_grid_from_truth"] = float(np.hypot(xs[ix] - e.x_true, ys[iy] - e.y_true))
                r["lnL_latmax_edt_grid"] = float(L[ix, iy, iz])
                profs.append(pd.DataFrame(dict(tile=tname, column=cname, eid=e.eid, T="edt_lnL_grid", z=zs,
                                               chi2_min_xy=-np.nanmax(L.reshape(-1, zs.size), axis=0))))
            for fn_lab, fn in todo:
                c2, _ = misfit(fn, picks, X, Y, Z)
                c2 = c2.reshape(xs.size, ys.size, zs.size)
                prof = np.nanmin(c2.reshape(-1, zs.size), axis=0)
                k = np.nanargmin(c2)
                ix, iy, iz = np.unravel_index(k, c2.shape)
                r[f"z_latmin_{fn_lab}"] = float(zs[iz])
                r[f"dh_latmin_{fn_lab}_from_truth"] = float(np.hypot(xs[ix] - e.x_true, ys[iy] - e.y_true))
                r[f"chi2_latmin_{fn_lab}"] = float(c2[ix, iy, iz])
                for lev, tag in ((1.0, "1"), (4.0, "4")):
                    lo, hi = interval(zs, prof, lev)
                    r[f"z_dchi2le{tag}_{fn_lab}_lo"], r[f"z_dchi2le{tag}_{fn_lab}_hi"] = lo, hi
                profs.append(pd.DataFrame(dict(tile=tname, column=cname, eid=e.eid, T=fn_lab, z=zs,
                                               chi2_min_xy=prof)))
            rows.append(r)
            print(f"{tname} {cname} {e.eid} dz {r['dz']:+.3f} | grid chi2 truth {r['chi2_grid_truth']:.4f} "
                  f"ml {r['chi2_grid_ml']:.4f} latmin z {r['z_latmin_grid']:.2f} | exact rms ml "
                  f"{r['rms_ms_exact_ml']:.2f} ms | sigma_z {r['sigma_z_nlloc']:.2f}", flush=True)
    tab = pd.DataFrame(rows)
    tab["search_ok"] = (tab.chi2_grid_ml <= tab.chi2_latmin_grid + 1e-3) | ((tab.z_ml - tab.z_latmin_grid).abs() <= 0.1)
    tab["ml_beats_truth_on_grid"] = tab.chi2_grid_ml <= tab.chi2_grid_truth
    tab.to_csv(out / "recovery_diag_PRIVATE.csv", index=False, float_format="%.5f")
    if profs:
        pd.concat(profs, ignore_index=True).to_csv(out / "recovery_diag_profiles_PRIVATE.csv.gz", index=False,
                                                   float_format="%.5f")


if __name__ == "__main__":
    main()
