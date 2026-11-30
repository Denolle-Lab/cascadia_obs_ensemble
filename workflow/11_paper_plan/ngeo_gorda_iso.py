"""Gate test "Gorda depths": wrapper around Q2's isotherm machinery (q2_analysis.py, unchanged), RULES sections 9, 13.1.

- setup(): appends HSC_800_young/old, GDH1_800_young/old to q2a.ISO_EXTRA (no random draws in the isotherm loop) and
  registers run-time configurations "ngeo_ref" (control-L2 path: depth := ref_depth, sig_z := ref_ez) and q95 variants.
- gate(): the signed gate statistic of RULES 9.4 (b draws, P_far+, q2.5, med); evaluate()'s P_far is never used.
- category(): RULES 9.5.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import ngeo_gorda_common as C
import q2_analysis as q2a

Q = C.Q
EXTRA_800 = ["HSC_800_young", "HSC_800_old", "GDH1_800_young", "GDH1_800_old"]
DEC_KEYS = ["HSC_800", "GDH1_800"]
REPORT_KEYS = DEC_KEYS + EXTRA_800 + ["HSC_350", "GDH1_350", "HSC_600", "GDH1_600"]


def setup():
    for k in EXTRA_800:
        if k not in q2a.ISO_EXTRA:
            q2a.ISO_EXTRA.append(k)
    q2a.CONFIGS.setdefault("ngeo_ref", dict(lange="ref"))
    q2a.CONFIGS.setdefault("ngeo_ref_q95", dict(lange="ref", q=95))
    q2a.CONFIGS.setdefault("ngeo_q95", dict(q=95))


def set_ndraw(K):
    Q.NDRAW = int(K)


def run(name, E_all, seed):
    """q2a.run_config with an explicit seed; returns U, D, preds, E (events after predictors)."""
    cfg, E, U, D, Dsf, preds, meta = q2a.run_config(name, E_all, {}, seed=seed)
    return dict(U=U, D=D, Dsf=Dsf, preds=preds, E=E)


def seg_mask(U, s):
    if "grouping" not in U:
        return np.zeros(len(U), bool)
    return (U.grouping.eq("seg") & U.key.eq(s)).values


def size(R, s):
    m = seg_mask(R["U"], s)
    return int(m.sum()), int(R["U"].n[m].sum()) if m.any() else 0


def bdraws(R, s, key):
    m = seg_mask(R["U"], s)
    if not m.any() or key not in R["preds"]:
        return np.full(R["D"].shape[1], np.nan)
    Dg, Zd = R["D"][m], R["preds"][key][m]
    res = np.where(np.isfinite(Zd), Dg - Zd, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmedian(res, axis=0)


def gate(R, s, key):
    """RULES 9.4: P_far+ = #(b > 3)/K (non-finite counts as not > 3); q2.5 and med with non-finite set to -inf."""
    b = bdraws(R, s, key)
    Kd = len(b)
    fin = np.isfinite(b)
    bb = np.where(fin, b, -np.inf)
    m = seg_mask(R["U"], s)
    U = R["U"][m]
    zc = U[key].values if key in U else np.full(len(U), np.nan)
    if not len(U):
        zc = np.array([])
    ok = np.isfinite(zc)
    central = float(np.median(U.D.values[ok] - zc[ok])) if len(ok) and ok.any() else np.nan
    return dict(key=key, K=Kd, n_nonfinite=int((~fin).sum()), P_far_plus=float(np.sum(fin & (b > C.DELTA)) / Kd),
                q2_5=float(np.percentile(bb, 2.5, method="inverted_cdf")),
                med=float(np.percentile(bb, 50, method="inverted_cdf")),
                q97_5=float(np.percentile(bb, 97.5, method="inverted_cdf")),
                share_le3=float(np.mean(~(fin & (b > C.DELTA)))), share_le0=float(np.mean(~(fin & (b > 0)))),
                bias_central=central)


def category(R, s, min_events=40):
    """RULES 9.5 on HSC_800 and GDH1_800; returns (category, sublabel, stats by key, near_threshold)."""
    nu, ne = size(R, s)
    st = {k: gate(R, s, k) for k in REPORT_KEYS}
    if nu < 1 or ne < min_events:
        return "NOT COMPUTABLE", f"{nu} units, {ne} events (minimum 1 unit and {min_events} events)", st, False
    below = all(st[k]["P_far_plus"] >= 0.95 and st[k]["q2_5"] > 0 for k in DEC_KEYS)
    within = [k for k in DEC_KEYS if st[k]["med"] <= C.DELTA]
    near = any(abs(st[k]["P_far_plus"] - 0.95) <= 0.02 or abs(st[k]["share_le3"] - 0.5) <= 0.02
               or abs(st[k]["share_le0"] - 0.025) <= 0.01 for k in DEC_KEYS)
    if below:
        return "BELOW", "", st, near
    if within:
        k = within[0]
        mod = k.split("_")[0]
        sub = "within 350-800 C" if st[f"{mod}_350"]["med"] >= -C.DELTA else "shallower than 350 C"
        return "WITHIN", f"{sub} ({k} med {st[k]['med']:.1f} km)", st, near
    return "MARGINAL", "", st, near


def old_side_below(R, s):
    st = {k: gate(R, s, k) for k in ("HSC_800_old", "GDH1_800_old")}
    return all(v["P_far_plus"] >= 0.95 and v["q2_5"] > 0 for v in st.values())


# ------------------------------------------------------------------ builders
def main_events():
    c, meta = C.ours()
    return c, Q.select(c, ("A", "B"), 3.0)


def transform_a(R, off_point, off_draws):
    """RULES 9.1 (a): D_a[u,k] = D[u,k] - off_s,k for the seg units of segment s; central D - off_s (point).
    off_point: {seg: float}; off_draws: {seg: array K}. Units of other segments/groupings unchanged."""
    U = R["U"].copy()
    D = R["D"].copy()
    for s, op in off_point.items():
        m = seg_mask(U, s)
        if not m.any():
            continue
        U.loc[m, "D"] = U.loc[m, "D"] - op
        D[m] = D[m] - np.asarray(off_draws[s], float)[None, :]
    return dict(U=U, D=D, Dsf=None, preds=R["preds"], E=R["E"])


def ref_table(c_rows, ref_depth, ref_ez=0.0):
    """(b): v6.1 rows (catalog order kept) with ref_depth / ref_ez columns (inner merge on ID)."""
    t = pd.DataFrame({"ID": np.asarray(c_rows.ID.values), "ref_depth": np.asarray(ref_depth, float),
                      "ref_ez": ref_ez})
    return c_rows.drop(columns=[x for x in ("ref_depth", "ref_ez") if x in c_rows]).merge(t, on="ID", how="inner")


def pseudo_catalog(n, depth_bsl, d_obs):
    """(c-pop): independent events by own epicentre as a Q2 event table (negative IDs, sig_z 0)."""
    seg, dotf, reg = C.segments_epicentre(n.lon.values, n.lat.values)
    srf = C.surface_km(n.lon.values, n.lat.values)
    E = pd.DataFrame({"ID": n.nid.values, "lon": n.lon.values, "lat": n.lat.values, "time": n.te.values,
                      "depth": np.asarray(depth_bsl, float), "sig_z": 0.0, "surface_km": srf, "region": reg,
                      "seg": seg, "d_otf": dotf, "dist_min": np.asarray(d_obs, float), "in_tomo": False})
    return E


def groups_rows(R, segs=C.SEGS):
    G, PR = q2a.evaluate(R["U"], R["D"], R["preds"])
    return G[G.group.isin([f"seg:{s}" for s in segs])]
