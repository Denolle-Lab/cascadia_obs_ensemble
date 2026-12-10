"""Q9A step 2 stage a, V1 diagnosis (DRAFT/TEST RUN, region config not signed off; post hoc, after V1 failed): a third,
independent 1-D first-arrival time for the failing V1 rows, by tau-p integration in the same flattened column as the
shooting section (v'(z') = v(unflat z') exp(z'/R), v linear in true depth between the model nodes, constant above and
below; section bottom z' = 80 km as production, or no bottom). Branches: turning rays (p > 1/v'max below the source:
ray turns where v' = 1/p), the up-going direct ray, and the grazing path along the velocity maximum of the column
(the limit an eikonal solver reaches: tau(pmax) + pmax X). Integration on 0.005 km sub-layers (constant v'); turning depths sampled every 0.02 km.
Usage: python q9a2_v1diag.py --config CONFIG
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q9a2_common as C  # noqa: E402

RE = 6371.0
RUN = "DRAFT/TEST RUN, region config not signed off"


def flat(z):
    return RE * np.log(RE / (RE - np.asarray(z, float)))


def unflat(zf):
    return RE * (1 - np.exp(-np.asarray(zf, float) / RE))


def legs(zf_top, zf_bot, v, z_edges, p):
    """X and T of a leg from z' = zf_top down to zf_bot (sub-layers between z_edges), ray parameter p."""
    m = (z_edges[:-1] >= zf_top - 1e-12) & (z_edges[1:] <= zf_bot + 1e-12)
    h = np.diff(z_edges)[m]
    vv = v[m]
    q = 1.0 - (p * vv) ** 2
    if np.any(q <= 0):
        return np.nan, np.nan
    s = np.sqrt(q)
    return float(np.sum(h * p * vv / s)), float(np.sum(h / (vv * s)))


def times(model, ph, zr_true, zs_true, X, zbot):
    zn = model.depth_km.to_numpy(float)
    vn = model["vp" if ph == "P" else "vs"].to_numpy(float)
    dz = 0.005
    ze = np.arange(-5.0, zbot + 1e-9, dz)
    zm = 0.5 * (ze[:-1] + ze[1:])
    v = np.interp(unflat(zm), zn, vn) * np.exp(zm / RE)
    zr, zs = float(flat(zr_true)), float(flat(zs_true))
    zr_, zs_ = round(zr / dz) * dz, round(zs / dz) * dz          # endpoints on sub-layer edges
    zsh, zdp = min(zr_, zs_), max(zr_, zs_)
    out = {}
    # turning branches: turning depth k below zdp; p = 1/v[k]; need v above k (from zsh) < v[k]
    kdp = int(np.searchsorted(ze, zdp - 1e-9))
    ksh = int(np.searchsorted(ze, zsh - 1e-9))
    vmax_above = np.maximum.accumulate(v[ksh:])                  # running max from the shallow end
    best_turn = np.inf
    Xs, Ts = [], []
    for k in list(range(kdp, v.size, 4)):
        if v[k] < vmax_above[k - ksh] - 1e-12:                    # a faster layer above: no turning at k
            continue
        p = 1.0 / v[k] * (1 - 1e-9)
        x1, t1 = legs(zsh, ze[k], v, ze, p)
        x2, t2 = legs(zdp, ze[k], v, ze, p)
        if np.isfinite(x1) and np.isfinite(x2):
            Xs.append(x1 + x2); Ts.append(t1 + t2)
    Xs, Ts = np.array(Xs), np.array(Ts)
    # turning rays reaching X: interpolate T on each monotone piece that brackets X
    for i in range(len(Xs) - 1):
        if (Xs[i] - X) * (Xs[i + 1] - X) <= 0 and Xs[i] != Xs[i + 1]:
            w = (X - Xs[i]) / (Xs[i + 1] - Xs[i])
            best_turn = min(best_turn, Ts[i] + w * (Ts[i + 1] - Ts[i]))
    out["turning"] = best_turn if np.isfinite(best_turn) else np.nan
    out["turning_Xmax"] = float(Xs.max()) if Xs.size else np.nan
    # grazing along the velocity maximum below zdp (eikonal limit), if faster than everything above it
    kk = kdp + int(np.argmax(v[kdp:]))
    if v[kk] >= v[ksh:kk].max():
        p = 1.0 / v[kk]
        x1, t1 = legs(zsh, ze[kk], v, ze, p * (1 - 1e-12))
        x2, t2 = legs(zdp, ze[kk], v, ze, p * (1 - 1e-12))
        tau = (t1 - p * x1) + (t2 - p * x2)
        out["graze"] = tau + p * X if X >= x1 + x2 else np.nan
        out["graze_z_true"] = float(unflat(ze[kk]))
    else:
        out["graze"], out["graze_z_true"] = np.nan, np.nan
    # grazing along the fastest layer between the two endpoints' depths is the head-up case: covered by the max above
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    out = Path(cfg["out"]) / "tables" / "validation"
    d = pd.read_csv(out / "valid_rows.csv")
    model = pd.read_csv(Path(cfg["scr"]) / "work" / "valid" / "model_lvz_real.csv")
    g = d[(d.variant == "lvz") & (d.frame == "real") & (d.distance_km >= 300)].copy()
    rows = []
    for _, r in g.iterrows():
        for zbot in (80.0, 120.0):
            t = times(model, r.phase, r.receiver_depth_km, r.source_depth_km, r.distance_km, zbot)
            rows.append(dict(phase=r.phase, source_depth_km=r.source_depth_km, distance_km=r.distance_km,
                             zbot=zbot, mine=r.mine, exact_ref=r.time_s, ref_wave=r.wave, taup_turning=t["turning"],
                             turning_Xmax=t["turning_Xmax"], graze=t["graze"], graze_z_true=t["graze_z_true"]))
    D = pd.DataFrame(rows)
    D["first_tau_p"] = D[["taup_turning", "graze"]].min(axis=1)
    D["mine_minus_first"] = D.mine - D.first_tau_p
    D["ref_minus_first"] = D.exact_ref - D.first_tau_p
    D["mine_minus_turning"] = D.mine - D.taup_turning
    D["run"] = RUN
    D.to_csv(out / "v1_diagnosis_taup.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 250)
    print(D[D.zbot == 80][["phase", "source_depth_km", "distance_km", "mine", "exact_ref", "ref_wave", "taup_turning",
                           "turning_Xmax", "graze", "graze_z_true", "mine_minus_turning", "ref_minus_first"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
