"""S2 (depth-fix, RULES_S1 DEV-007): near-OBS S-P depths at Blanco for the scoring of row C-250 vs V.

DRAFT/TEST RUN: the region config cascadia.yaml is not signed off (signed_off: null). PRIVATE: the S-P times are
differences of v6.3 picks (a collaborator's unpublished work); per-event output goes to the private folder only.
Code only: no path, pick or count is written in this file; every path is an argument.

RULES_S1 section 3: the observed S-P time at the nearest OBS with P and S within 5 km (I1 table), inverted for the
source depth below that OBS in the Kuna column (verdict) and Ren's VELEST column (reported), with an exact layered
code (VN1a-A va04_sp_exact, imported unchanged), the sensor at its metadata depth (I1 stations_metadata_depth.csv) and
the epicentral distance from the v6.3 epicentre. Roots over 0-30 km below the OBS on a 0.01 km grid; 2 or more roots
= ambiguous. Event depth km bsl = root + sensor depth (km bsl).

Step 0 (before any inversion): va04's first-arrival time is checked against an independent exact time written here
(direct wave by the Legendre maximum T(d) = max_p [p d + tau(p)] on a dense p grid with golden-section refinement;
head waves by the intercept-time formula), at depths off every interface of both columns (P-DF3 warning).

Usage: python -I s2_sp_depths.py <run S1 dir> <private out dir> --va04 <va04_sp_exact.py> --inputs <I1 blanco dir>
       [--nproc 4]
"""
import argparse
import importlib.util
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

VA04 = None          # set from --va04
VA04_SHA256 = "1a9fa7fa1386bbdc3c157fd314ec60e5750b5f1ce1b06162c8749a72a3fe0a19"
SP_KM = 5.0
H_MAX = 30.0
H_STEP = 0.01
RE_KM = 6371.0
COLUMNS = ("kuna", "ren")


def load_va04():
    import hashlib
    h = hashlib.sha256(VA04.read_bytes()).hexdigest()
    if h != VA04_SHA256:
        raise SystemExit(f"va04_sp_exact.py sha256 {h} differs from {VA04_SHA256}: stop")
    spec = importlib.util.spec_from_file_location("va04_sp_exact", VA04)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- independent exact layered times (own code)
def _portions(tops, h):
    """Thickness of each layer above the source (receiver at depth 0)."""
    out = []
    for i, top in enumerate(tops):
        bot = tops[i + 1] if i + 1 < len(tops) else math.inf
        out.append(max(0.0, min(bot, h) - top))
    return out


def indep_direct(tops, v, h, d, n_grid=200001):
    th = _portions(tops, h)
    used = [(t, vv) for t, vv in zip(th, v) if t > 0]
    if not used:
        return d / v[0]
    vmax = max(vv for _, vv in used)
    pmax = 1.0 / vmax

    def F(p):
        return p * d + sum(t * math.sqrt(max(0.0, 1.0 / vv ** 2 - p ** 2)) for t, vv in used)

    ps = np.linspace(0.0, pmax, n_grid)
    tau = np.zeros_like(ps)
    for t, vv in used:
        tau += t * np.sqrt(np.clip(1.0 / vv ** 2 - ps ** 2, 0.0, None))
    k = int(np.argmax(ps * d + tau))
    a, b = ps[max(k - 1, 0)], ps[min(k + 1, n_grid - 1)]
    g = (math.sqrt(5) - 1) / 2
    for _ in range(200):
        c1, c2 = b - g * (b - a), a + g * (b - a)
        if F(c1) < F(c2):
            a = c1
        else:
            b = c2
    return F(0.5 * (a + b))


def indep_head(tops, v, h, d):
    best = math.inf
    src_layer = max(i for i, top in enumerate(tops) if top <= h)
    for k in range(len(tops)):
        if tops[k] <= h:
            continue
        vk = v[k]
        if max(v[:k]) >= vk:
            continue
        t_int, x_crit = d / vk, 0.0
        for i in range(k):
            bot = tops[i + 1]
            up = max(0.0, min(bot, h) - tops[i])                  # receiver-source leg
            down = max(0.0, min(bot, tops[k]) - max(tops[i], h))   # source-refractor leg, travelled twice
            L = up + 2.0 * down
            if L <= 0:
                continue
            s = math.sqrt(1.0 / v[i] ** 2 - 1.0 / vk ** 2)
            t_int += L * s
            x_crit += L * (1.0 / vk) / s
        if d >= x_crit:
            best = min(best, t_int)
    _ = src_layer
    return best


def indep_first(tops, v, h, d):
    return min(indep_direct(tops, v, h, d), indep_head(tops, v, h, d))


def forward_check(va, out_csv):
    rows = []
    for col in COLUMNS:
        tops, vp, vs = va.layers(col)
        va.selftest(tops, vp)
        tops_l, vp_l, vs_l = list(map(float, tops)), list(map(float, vp)), list(map(float, vs))
        for h in (0.8, 2.2, 5.5, 12.0, 26.0):
            if np.any(np.abs(tops - h) < 0.05):
                raise SystemExit(f"check depth {h} on an interface of {col}")
            for d in (0.5, 3.0, 4.9):
                tp_a, ts_a = va.first_arrival(tops, vp, h, d), va.first_arrival(tops, vs, h, d)
                tp_b, ts_b = indep_first(tops_l, vp_l, h, d), indep_first(tops_l, vs_l, h, d)
                rows.append(dict(column=col, h_km_below_obs=h, d_km=d, tP_va04=tp_a, tP_indep=tp_b, tS_va04=ts_a,
                                 tS_indep=ts_b, dSP_ms=1000 * ((ts_a - tp_a) - (ts_b - tp_b)),
                                 max_abs_dt_ms=1000 * max(abs(tp_a - tp_b), abs(ts_a - ts_b))))
    f = pd.DataFrame(rows)
    f["pass_1ms"] = f.max_abs_dt_ms < 1.0
    f.to_csv(out_csv, index=False, float_format="%.6f")
    return f


# ---------------------------------------------------------------- S-P inversion
def hav_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * RE_KM * np.arcsin(np.sqrt(a))


def _one(args):
    va04, col, d, tsp = args
    global VA04
    VA04 = Path(va04)
    va = load_va04()
    tops, vp, vs = va.layers(col)
    hs = np.round(np.arange(0.0, H_MAX + H_STEP / 2, H_STEP), 3)
    f = va.tsp_curve(tops, vp, vs, d, hs)
    rt = va.roots(hs, f, tsp)
    return rt, float(f.min()), float(f.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_s1")
    ap.add_argument("out_private")
    ap.add_argument("--va04", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--nproc", type=int, default=4)
    a = ap.parse_args()
    global VA04
    VA04 = Path(a.va04)
    INP = Path(a.inputs)
    run, out = Path(a.run_s1), Path(a.out_private)
    va = load_va04()
    fc = forward_check(va, run / "results" / "s2_sp_forward_check.csv")
    print(f"forward check: {int(fc.pass_1ms.sum())} of {len(fc)} within 1 ms; max {fc.max_abs_dt_ms.max():.4f} ms", flush=True)
    if not fc.pass_1ms.all():
        raise SystemExit("va04 forward check failed: stop")

    ev = pd.read_csv(INP / "dataset_500_le250km_PRIVATE_events.csv")
    sp = pd.read_csv(INP / "sp_nearest_obs_PRIVATE.csv")
    m = pd.read_csv(INP / "references_matched_PRIVATE.csv", low_memory=False)
    st = pd.read_csv(INP / "stations_metadata_depth.csv").set_index("sta")
    sp = sp[sp.nearest_obs_PS.notna()].copy()
    sp["d_v63_km"] = hav_km(sp.v63_lat.values, sp.v63_lon.values, st.loc[sp.nearest_obs_PS, "lat"].values,
                            st.loc[sp.nearest_obs_PS, "lon"].values)
    sp["sta_depth_km_bsl"] = st.loc[sp.nearest_obs_PS, "z_sensor_km_bsl"].values
    sp["d_minus_i1_km"] = sp.d_v63_km - sp.nearest_obs_PS_km
    sp["chain"] = sp.ID.isin(ev.ID)
    mm = m.set_index("ID")
    sp["has_lange"] = sp.ID.map(mm.lange_z_pub).notna().values
    sp["has_ren"] = sp.ID.map(mm.ren_z_pub).notna().values
    near = sp[sp.d_v63_km <= SP_KM]
    # judges need common events; the chain events are the scored universe
    todo = near[near.chain | near.has_lange | near.has_ren].reset_index(drop=True)
    print(f"S-P rows {len(sp)}; within {SP_KM} km of the v6.3 epicentre {len(near)}; inverted {len(todo)} "
          f"(chain {int(todo.chain.sum())}); max |d - I1 d| {np.abs(sp.d_minus_i1_km).max():.2e} km", flush=True)
    jobs = [(a.va04, col, float(r.d_v63_km), float(r.sp_time_nearest_obs_PS_s)) for r in todo.itertuples() for col in COLUMNS]
    with ProcessPoolExecutor(max_workers=a.nproc) as ex:
        res = list(ex.map(_one, jobs, chunksize=4))
    rows = []
    for i, r in enumerate(todo.itertuples()):
        row = dict(ID=r.ID, obs=r.nearest_obs_PS, d_v63_km=r.d_v63_km, tSP_s=r.sp_time_nearest_obs_PS_s,
                   sta_depth_km_bsl=r.sta_depth_km_bsl, chain=r.chain, has_lange=r.has_lange, has_ren=r.has_ren,
                   bb200_vertical_dead=r.bb200_vertical_dead)
        for j, col in enumerate(COLUMNS):
            rt, fmin, fmax = res[2 * i + j]
            row[f"{col}_n_roots"] = len(rt)
            row[f"{col}_roots_km_below_obs"] = ";".join(f"{x:.3f}" for x in rt)
            row[f"{col}_z_bsl_shallow"] = (rt[0] + r.sta_depth_km_bsl) if rt else np.nan
            row[f"{col}_z_bsl_deep"] = (rt[-1] + r.sta_depth_km_bsl) if rt else np.nan
            row[f"{col}_z_bsl_unamb"] = (rt[0] + r.sta_depth_km_bsl) if len(rt) == 1 else np.nan
            row[f"{col}_tsp_curve_min_s"], row[f"{col}_tsp_curve_max_s"] = fmin, fmax
        rows.append(row)
    E = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    E.to_csv(out / "sp_depths_v63epi_PRIVATE.csv", index=False)
    cnt = []
    for lab, g in (("chain", E[E.chain]), ("inverted", E)):
        for col in COLUMNS:
            n = g[f"{col}_n_roots"]
            cnt.append(dict(set=lab, column=col, events=len(g), roots_0=int((n == 0).sum()), roots_1=int((n == 1).sum()),
                            roots_2plus=int((n >= 2).sum()), obs=int(g.obs.nunique())))
    pd.DataFrame(cnt).to_csv(run / "results" / "s2_sp_root_counts.csv", index=False)
    print(pd.DataFrame(cnt).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
