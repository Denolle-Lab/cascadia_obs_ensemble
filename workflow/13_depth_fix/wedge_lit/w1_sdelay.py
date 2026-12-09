"""W1 (PRIVATE: station terms derive from an unpublished association). Vertical one-way P and S times below each
shelf/slope OBS: (a) start model v0.5.2 as the locator's 1 km field holds it, (b) the nearest applicable published
column (W/wedge_literature.csv), and the observed production v6.3 station terms (f03_terms_by_class.csv).

(a) v0.5.2: staged NonLinLoc field v0.5.2_nll/model.<P|S>.mod.buf (cell-centred, Earth-flattened SLOW_LEN, 1 km, lattice
    971 x 1434 x 86 from x0 -513, y0 -709, z0 -5 km; md5 in reference.json), column = cell holding the station
    (floor), times integrated in flattened depth as Grid2Time does (g1_runner.CellColumn.t), from the station depth
    (time-grid header) down. Variant A: cells as built (a cell straddling the seafloor can be water); variant B: fluid
    cells (Vp < 1.6 km/s) at or below the station replaced by the first rock cell below (the station's own column).
(b) published column, depth below the seafloor (flat earth, 1 m midpoint integration):
    top: nearest logged drill hole within 30 km (same margin), from the log top to the log bottom: harmonic-mean Vp
         (sonic) and Vs (dipole VS1+VS2); above the log top, and at stations with no hole within 30 km down to 0.3 km:
         Vp = 1.7 + 0.6 z (Horning+ 2016) and Vs = Vp / gamma_Zhu(z) (Zhu+ 2020 eq. 3);
    below: Vp of the Stone+ 2018 zone model (Shelf if the station is shallower than 0.5 km, else Trench; NWashington
         zones for VI_Nootka and Washington, Oregon zones for Oregon and N_California), layer tops read as depth below
         the seafloor; Vs central = Vp / gamma_Zhu(z) to 3.5 km bsf, Vp / 1.9 (Chen & McGuire 2016 wedge value) below;
         Vs fast = Vp / 1.9 everywhere below the top part; Vs stone = Vp / 1.78 (Stone's assumed ratio).
    alternative P columns: SeaJade start model (VI_Nootka; OSF C1 grid NODES at -1.64, 0, 1, ... km bsl, interpolated
         linearly between nodes, then bsl -> bsf by the station depth; revision after verify_A, the EL-100 version read
         the nodes as step layers) and Tréhu 2018 OR3 (Oregon shelf stations shallower than 0.5 km; a layered model in
         Fig. S5, kept as steps; bsl -> bsf).
(a') v0.5.2 as the locator reads it: T(x_sta, y_sta, z_sta + h) by trilinear interpolation in the station's own time grid
    /wd4/mdenolle_v63_v052/run/time_v6_v0.5.2/cascadia3d.<P|S>.<STA>.time.buf (station position from the grid header,
    z flattened); columns *_tgrid. This is the time NLLoc reads for a source h km straight below the station.
Stone domain flag: Stone 2018 largely left Nootka/Vancouver Island north of 48.5 N and the Mendocino region south of
41 N out of verification and location (pdf p. 3, printed p. 643, Sec. 2); a zone model used at a station there is
borrowed outside the domain it was applied in (column stone_domain_flag).
Depth targets: 2 km and 5 km below the seafloor, and the wedge base = McCrory et al. (2012) slab top from the v0.5.2
plate file (plate_top_slab_km, km bsl) minus the station depth, where it lies 0.5-25 km below the seafloor.
Outputs: W/s_delay_by_station.csv, W/s_delay_by_station.png, W/derived/s_delay_summary.csv.
"""
import math

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Proj

W = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/W"
F03 = "/wd1/mdenolle_data/paper_plan/cascade_driven/rebuild_mins1/gate/v6.3/followup_nootka_1208/f03_terms_by_class.csv"
STORE = "/wd1/mdenolle_data/tomo_v1/rebuild_mins1/start_model_v0.5.2/models/cascadia_obs_tomo"
NX, NY, NZ, X0, Y0, Z0 = 971, 1434, 86, -513.0, -709.0, -5.0
RE = 6371.0
FRONT = pd.read_csv("/wd1/mdenolle_data/catalog_v6/v6.2_staging/model_inputs/deformation_front.csv")
TGRID = "/wd4/mdenolle_v63_v052/run/time_v6_v0.5.2"


def t_grid(ph, sta, h):
    """time NLLoc reads for a source h km (true depth) straight below the station, trilinear in its own time grid"""
    a = open(f"{TGRID}/cascadia3d.{ph}.{sta}.time.hdr").read().splitlines()
    g, st = a[0].split(), a[1].split()
    nx, ny, nz = int(g[0]), int(g[1]), int(g[2])
    x0, y0, z0, dx, dy, dz = (float(v) for v in g[3:9])
    xs, ys, zs = float(st[1]), float(st[2]), float(st[3])
    T = np.memmap(f"{TGRID}/cascadia3d.{ph}.{sta}.time.buf", dtype="<f4", mode="r", shape=(nx, ny, nz))
    fx, fy, fz = (xs - x0) / dx, (ys - y0) / dy, (float(eft(zs + h)) - z0) / dz
    i, j, k = int(fx), int(fy), int(fz)
    wx, wy, wz = fx - i, fy - j, fz - k
    c = np.asarray(T[i:i + 2, j:j + 2, k:k + 2], float)
    cx = c[0] * (1 - wx) + c[1] * wx
    cy = cx[0] * (1 - wy) + cx[1] * wy
    return float(cy[0] * (1 - wz) + cy[1] * wz)


def eft(z):
    return RE * np.log(RE / (RE - np.asarray(z, float)))


def field_time(s, ztop, h):
    """vertical time from ztop to ztop + h (km bsl, true depth) through one cell column (slowness' per km)"""
    edges = Z0 + np.arange(NZ + 1)
    za, zb = eft(ztop), eft(ztop + h)
    ov = np.clip(np.minimum(edges[1:], zb) - np.maximum(edges[:-1], za), 0, None)
    return float(np.sum(ov * s))


def gamma_zhu(z):
    return 6.672 * np.exp(-7.299 * z) + 2.728 * np.exp(-0.09 * z)


def step(tops, vals):
    tops, vals = np.asarray(tops, float), np.asarray(vals, float)
    return lambda z: vals[np.clip(np.searchsorted(tops, z, side="right") - 1, 0, len(vals) - 1)]


def ftime(f, h, a=0.0, dz=0.001):
    if h <= a:
        return 0.0
    z = np.arange(a + dz / 2, h, dz)
    return float(np.sum(dz / f(z)))


# ------------------------------------------------------------------ inputs
T = pd.read_csv(F03)
S = T[(T.cls == "shelf/slope OBS") & (T.phase == "S") & (T.n >= 20)].set_index("sta")
Pt = T[(T.cls == "shelf/slope OBS") & (T.phase == "P")].set_index("sta")
S["P_delay"], S["P_n"] = Pt.delay, Pt.n
lit = pd.read_csv(f"{W}/wedge_literature.csv", dtype=str, keep_default_na=False)
logs = pd.read_csv(f"{W}/derived/log_pooled.csv")
logs = logs[logs.zbin == "0-all"]
holes = {}
for h, g in logs.groupby("hole"):
    if set(g.kind) >= {"Vp", "Vs"}:
        vp, vs = g[g.kind == "Vp"].iloc[0], g[g.kind == "Vs"].iloc[0]
        holes[h] = dict(lat=vp.lat, lon=vp.lon, top=max(vp.z_lo, vs.z_lo) / 1000, bot=min(vp.z_hi, vs.z_hi) / 1000,
                        vp=vp.harmonic, vs=vs.harmonic)


def zone(key):
    r = lit[lit.paper_key == key]
    return r.layer_top_km.astype(float).values, r.vp_kms.astype(float).values


ZONES = {k: zone(k) for k in lit.paper_key.unique() if k.startswith("stone2018_")}
SJ = lit[lit.paper_key == "hutchinson2023_seajade_start"]
OR3 = lit[lit.paper_key == "trehu2018_OR3"]
mm = {ph: np.memmap(f"{STORE}/v0.5.2_nll/model.{ph}.mod.buf", dtype="<f4", mode="r", shape=(NX, NY, NZ)) for ph in "PS"}
pl = xr.open_dataset(f"{STORE}/v0.5.2_plate.nc")
prj = Proj(proj="lcc", lat_0=45, lon_0=-125.8, lat_1=41, lat_2=49, ellps="WGS84")


def hav(la1, lo1, la2, lo2):
    p1, p2 = math.radians(la1), math.radians(la2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def seg(lat):
    return "VI_Nootka" if lat >= 48.3 else "Washington" if lat >= 46.2 else "Oregon" if lat >= 42.0 else "N_California"


out = []
for sta, r in S.iterrows():
    i, j = int(math.floor(r.x - X0)), int(math.floor(r.y - Y0))
    dom = int(pl.domain.values[i, j])
    sf = float(pl.seafloor_km.values[i, j])
    slab = float(pl.plate_top_slab_km.values[i, j])
    lon_df = float(np.interp(r.lat, FRONT.lat.values, FRONT.lon_df.values))
    dfront = (r.lon - lon_df) * 111.32 * math.cos(math.radians(r.lat))
    sg = seg(r.lat)
    setting = ("not margin: Axial caldera (ridge)" if sta.startswith("AX") else
               "not margin: land or inland-water station" if dom == 0 else
               "margin (forearc domain)" if dom == 2 else "not margin: oceanic domain (seaward of the front)")
    z = float(r.z)
    wb = slab - z if np.isfinite(slab) else np.nan
    wb = wb if 0.5 <= wb <= 25 else np.nan
    rec = dict(sta=sta, segment=sg, setting=setting, lat=round(r.lat, 4), lon=round(r.lon, 4), station_depth_km=round(z, 3),
               col_seafloor_km=round(sf, 3), dist_from_front_km=round(dfront, 1), wedge_base_bsf_km=round(wb, 2),
               S_term_s=r.delay, S_n=int(r.n), P_term_s=r.P_delay, P_n=r.P_n,
               stone_domain_flag=("outside Stone 2018 location domain (north of 48.5 N)" if r.lat > 48.5 else
                                  "outside Stone 2018 location domain (south of 41 N)" if r.lat < 41.0 else ""))
    # (a) v0.5.2
    sA = {ph: np.asarray(mm[ph][i, j, :], "f8") for ph in "PS"}
    cent = Z0 + np.arange(NZ) + 0.5
    vt = 1.0 / (sA["P"] * np.exp(cent / RE))
    sB = {ph: sA[ph].copy() for ph in "PS"}
    kst = int(np.floor(eft(z) - Z0))
    for k in range(kst, NZ):
        if vt[k] < 1.6:
            kr = next((q for q in range(k + 1, NZ) if vt[q] >= 1.6), None)
            for ph in "PS":
                sB[ph][k] = sB[ph][kr] * np.exp((cent[kr] - cent[k]) / RE)
    kb = int(np.floor(eft(z + 0.5) - Z0))
    rec["a_vp_0.5"] = round(1 / (sB["P"][kb] * np.exp(cent[kb] / RE)), 2)
    rec["a_vs_0.5"] = round(1 / (sB["S"][kb] * np.exp(cent[kb] / RE)), 2)
    # (b) published column
    near = sorted(((hav(r.lat, r.lon, h["lat"], h["lon"]), k) for k, h in holes.items()))
    dh, hk = near[0]
    use_hole = dh <= 30.0
    zn = "Shelf" if z < 0.5 else "Trench"
    zkey = f"stone2018_{'NWashington' if sg in ('VI_Nootka', 'Washington') else 'Oregon'}_{zn}"
    ztops, zvp = ZONES[zkey]
    fz = step(ztops, zvp)
    if use_hole:
        H = holes[hk]
        top_end = H["bot"]
        vp_top = lambda q, H=H: np.where(q < H["top"], 1.7 + 0.6 * q, H["vp"])
        vs_top = lambda q, H=H: np.where(q < H["top"], (1.7 + 0.6 * q) / gamma_zhu(q), H["vs"])
        top_src = f"log {hk} ({dh:.1f} km): Vp {H['vp']}, Vs {H['vs']} km/s over {H['top']:.3f}-{H['bot']:.3f} km bsf; Horning/Zhu above"
    else:
        top_end = 0.3
        vp_top = lambda q: 1.7 + 0.6 * q
        vs_top = lambda q: (1.7 + 0.6 * q) / gamma_zhu(q)
        top_src = f"no hole within 30 km (nearest {hk} {dh:.0f} km): Horning Vp + Zhu Vp/Vs to 0.3 km"
    vp_b = lambda q: np.where(q < top_end, vp_top(q), fz(q))
    vs_c = lambda q: np.where(q < top_end, vs_top(q), fz(q) / np.where(q <= 3.5, gamma_zhu(q), 1.9))
    vs_f = lambda q: np.where(q < top_end, vs_top(q), fz(q) / 1.9)
    vs_s = lambda q: np.where(q < top_end, vs_top(q), fz(q) / 1.78)
    rec["b_column"] = f"{top_src}; below: {zkey} (zone model, no point location)"
    rec["stone_zone"] = zkey
    for lab, h in (("2", 2.0), ("5", 5.0), ("wb", wb)):
        if not np.isfinite(h):
            continue
        tA = {ph: field_time(sA[ph], z, h) for ph in "PS"}
        tB = {ph: field_time(sB[ph], z, h) for ph in "PS"}
        rec[f"a_tP_{lab}"], rec[f"a_tS_{lab}"] = round(tB["P"], 3), round(tB["S"], 3)
        rec[f"a_tS_{lab}_asbuilt"] = round(tA["S"], 3)
        rec[f"b_tP_{lab}"] = round(ftime(vp_b, h), 3)
        rec[f"b_tS_{lab}"] = round(ftime(vs_c, h), 3)
        rec[f"b_tS_{lab}_fast"] = round(ftime(vs_f, h), 3)
        rec[f"b_tS_{lab}_stone178"] = round(ftime(vs_s, h), 3)
        rec[f"dP_{lab}"] = round(rec[f"b_tP_{lab}"] - rec[f"a_tP_{lab}"], 3)
        rec[f"dS_{lab}"] = round(rec[f"b_tS_{lab}"] - rec[f"a_tS_{lab}"], 3)
        rec[f"dS_{lab}_fast"] = round(rec[f"b_tS_{lab}_fast"] - rec[f"a_tS_{lab}"], 3)
        for ph in "PS":
            try:
                rec[f"a_t{ph}_{lab}_tgrid"] = round(t_grid(ph, sta, h), 3)
            except FileNotFoundError:      # no time grid for this station: reported as missing, never as a value
                rec[f"a_t{ph}_{lab}_tgrid"] = np.nan
        rec[f"dP_{lab}_tgrid"] = round(rec[f"b_tP_{lab}"] - rec[f"a_tP_{lab}_tgrid"], 3)
        rec[f"dS_{lab}_tgrid"] = round(rec[f"b_tS_{lab}"] - rec[f"a_tS_{lab}_tgrid"], 3)
        rec[f"dS_{lab}_fast_tgrid"] = round(rec[f"b_tS_{lab}_fast"] - rec[f"a_tS_{lab}_tgrid"], 3)
    # alternative P columns
    if sg == "VI_Nootka":
        nodes, vals = SJ.layer_top_km.astype(float).values, SJ.vp_kms.astype(float).values
        assert np.all(np.diff(nodes) > 0)
        f = lambda q, z=z, nodes=nodes, vals=vals: np.interp(q + z, nodes, vals)     # grid nodes, linear (bsl)
        rec["alt_P_column"] = "SeaJade start, OSF C1 nodes linear (bsl -> bsf)"
    elif sg == "Oregon" and z < 0.5:
        t = OR3.layer_top_km.astype(float).values - z
        f = step(np.r_[0.0, t[t > 0]], np.r_[OR3.vp_kms.astype(float).values[t <= 0][-1], OR3.vp_kms.astype(float).values[t > 0]])
        rec["alt_P_column"] = "Trehu 2018 OR3 (bsl -> bsf)"
    else:
        f = None
    if f is not None:      # same top part and Vp/Vs rule as the central column, alternative Vp below the top part
        vp_a = lambda q, f=f: np.where(q < top_end, vp_top(q), f(q))
        vs_a = lambda q, f=f: np.where(q < top_end, vs_top(q), f(q) / np.where(q <= 3.5, gamma_zhu(q), 1.9))
        for lab, h in (("2", 2.0), ("5", 5.0), ("wb", wb)):
            if np.isfinite(h):
                rec[f"alt_dP_{lab}"] = round(ftime(vp_a, h) - rec[f"a_tP_{lab}"], 3)
                rec[f"alt_dS_{lab}"] = round(ftime(vs_a, h) - rec[f"a_tS_{lab}"], 3)
    out.append(rec)

O = pd.DataFrame(out)
O.to_csv(f"{W}/s_delay_by_station.csv", index=False)

# ------------------------------------------------------------------ summary by segment (margin stations only)
M = O[O.setting.str.startswith("margin")]
summ = []
for sg, g in list(M.groupby("segment")) + [("all margin", M)]:
    d = dict(segment=sg, n_stations=len(g), S_term_median=g.S_term_s.median(), S_term_min=g.S_term_s.min(),
             S_term_max=g.S_term_s.max(), P_term_median=g.P_term_s.median())
    for lab in ("2", "5", "wb"):
        c = g[f"dS_{lab}"].dropna()
        if len(c):
            d.update({f"dS_{lab}_median": c.median(), f"dS_{lab}_min": c.min(), f"dS_{lab}_max": c.max(),
                      f"dS_{lab}_fast_median": g[f"dS_{lab}_fast"].dropna().median(), f"n_{lab}": len(c),
                      f"dP_{lab}_median": g[f"dP_{lab}"].dropna().median(),
                      f"excess_{lab}_median": (c - g.loc[c.index, "S_term_s"]).median(),
                      f"n_dS_{lab}_gt_term_plus0.2": int(((c - g.loc[c.index, "S_term_s"]) > 0.2).sum()),
                      f"dS_{lab}_tgrid_median": g[f"dS_{lab}_tgrid"].dropna().median(),
                      f"dS_{lab}_fast_tgrid_median": g[f"dS_{lab}_fast_tgrid"].dropna().median(),
                      f"dP_{lab}_tgrid_median": g[f"dP_{lab}_tgrid"].dropna().median(),
                      f"n_dS_{lab}_tgrid_gt_term_plus0.2": int(((g[f"dS_{lab}_tgrid"] - g.S_term_s).dropna() > 0.2).sum()),
                      f"n_dS_{lab}_fast_tgrid_gt_term_plus0.2": int(((g[f"dS_{lab}_fast_tgrid"] - g.S_term_s).dropna() > 0.2).sum()),
                      f"n_dS_{lab}_fast_gt_term_plus0.2": int(((g[f"dS_{lab}_fast"] - g.S_term_s).dropna() > 0.2).sum())})
    d["n_outside_stone_domain"] = int((g.stone_domain_flag != "").sum())
    d["a_tS_2_field_min"], d["a_tS_2_field_max"] = g.a_tS_2.min(), g.a_tS_2.max()
    d["a_tS_2_tgrid_min"], d["a_tS_2_tgrid_max"] = g.a_tS_2_tgrid.min(), g.a_tS_2_tgrid.max()
    summ.append(d)
Sm = pd.DataFrame(summ).round(3)
Sm.to_csv(f"{W}/derived/s_delay_summary.csv", index=False)
pd.set_option("display.width", 250)
print(Sm.T.to_string())
print(O[O.setting.str.startswith("margin") & O.alt_P_column.notna()][["sta", "S_term_s", "dS_2", "alt_dS_2", "dS_5", "alt_dS_5", "dS_wb", "alt_dS_wb", "dP_5", "alt_dP_5", "alt_P_column"]].to_string(index=False))

# ------------------------------------------------------------------ figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
cols = {"VI_Nootka": "C0", "Washington": "C2", "Oregon": "C1", "N_California": "C3"}
for k, (lab, title) in enumerate((("2", "seafloor to 2 km bsf"), ("5", "seafloor to 5 km bsf"))):
    a = ax[k]
    for sg, g in M.groupby("segment"):
        a.errorbar(g[f"dS_{lab}"], g.S_term_s, xerr=[g[f"dS_{lab}"] - g[f"dS_{lab}_fast"], 0 * g.S_term_s], fmt="o",
                   ms=4, color=cols[sg], ecolor=cols[sg], alpha=.7, label=f"{sg} ({len(g)})")
    lim = [-0.6, max(4.5, float(M[f"dS_{lab}"].max()) + 0.3)]
    a.plot(lim, lim, "k--", lw=.8, label="1:1")
    a.axhline(0, color="0.7", lw=.6)
    a.set_xlim(lim); a.set_ylim(-0.7, 3.2)
    a.set_xlabel(f"published column minus v0.5.2, vertical S time {title} (s)\n(dot: Zhu Vp/Vs; bar to Vp/Vs 1.9)")
    a.set_ylabel("v6.3 it0 static S term (s)")
    a.set_title(f"Shelf/slope OBS on the margin, {title}")
    a.legend(fontsize=7, loc="upper left")
fig.text(0.01, 0.005, "PRIVATE (terms from an unpublished association). W1 revision 2026-12-08 (after verify_A/B); w1_sdelay.py; "
         "terms = it0 static terms (median it0 residual), 1 km field", fontsize=6)
fig.tight_layout()
fig.savefig(f"{W}/s_delay_by_station.png", dpi=150)
