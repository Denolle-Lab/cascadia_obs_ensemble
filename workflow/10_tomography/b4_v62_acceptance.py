"""Catalog v6.2 acceptance report (D-B122; brief v62 step 6). One self-contained HTML page (figures inline) and its tables.

Checks, each against the reference catalog v6.1 (params v62_accept) on the same event IDs:
  1. events above the solid surface (must be 0): the catalog's above_surface flag and depth + surface_km < 0;
  2. Axial tier A-B within 2 km of the seafloor (v6.1 72.7 %, target 85 %; D-B085);
  3. Gorda Ridge axis D90: 90th percentile of the depth below the seafloor of the 244 axis events of the ridge-styles
     set E (and its northern and southern clusters), fixed IDs;
  4. offsets from moment-tensor depths: Gorda gate MT centroids (mt_pairs.csv) and ComCat preferred depths of MT events
     (comcat_mt_matched.csv), per region;
  5. misfit: RMS per region;
  6. depth against nearest-station distance (dist_min bins), offshore and onshore;
  7. depth shifts v6.2 - v6.1 per region and per ridge-styles segment;
  8. external catalogs (same event: |dt| <= 3 s, <= 30 km), labelled independent or not (Niksejel & Zhang 2026 and
     Zhou et al. 2024 share our OBS geometry: not independent);
  plus the station-jackknife flag per region (proposed D-B139), the sensitivity test and its choice (proposed D-B137,
  D-B138), and short magnitude and clustering summaries when their files are given.

  python b4_v62_acceptance.py --catalog CSV --out HTML [--jackknife CSV] [--sens DIR] [--mags CSV] [--clusters DIR]
                              [--tables DIR] [--label v6.2] [--note TEXT]
"""
import argparse
import base64
import html
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
import sys  # noqa: E402

sys.path.insert(0, str(HERE))
from manifest import load_params, write_manifest  # noqa: E402

A = load_params()["v62_accept"]
S = load_params()["v62_sens"]
REGION_ORDER = ["Axial", "Endeavour", "Explorer", "JdF ridge/plate", "Blanco", "Gorda", "Mendocino", "Offshore forearc",
                "Puget/Georgia", "Cascades", "Other onshore"]
OFFSHORE = REGION_ORDER[:8]
NOT_EQ = ("anss_explosion", "quarry_blast_likely", "analog_test_signal", "anss_quarry_blast", "anss_other_event")


# ------------------------------------------------------------------------------------------------------------ helpers
def d90(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 90)) if len(v) else np.nan


def load(path):
    c = pd.read_csv(path, low_memory=False)
    c["bsf"] = c.depth + c.surface_km                      # km below the solid surface (seafloor offshore)
    c["is_eq"] = ~c.event_flag.fillna("").str.contains("|".join(NOT_EQ))
    c["t"] = pd.to_datetime(c.time, utc=True, format="ISO8601", errors="coerce")
    return c.set_index("ID", drop=False)


def ids(path):
    return [int(x) for x in Path(path).read_text().split()]


def fmt(x, nd=2):
    if isinstance(x, (float, np.floating)):
        return "" if not np.isfinite(x) else f"{x:.{nd}f}"
    return html.escape(str(x))


def table(df, nd=2, index=True):
    d = df.reset_index() if index else df
    h = "".join(f"<th>{html.escape(str(c))}</th>" for c in d.columns)
    rows = "".join("<tr>" + "".join(f"<td>{fmt(v, nd)}</td>" for v in r) + "</tr>" for r in d.itertuples(index=False))
    return f"<table><thead><tr>{h}</tr></thead><tbody>{rows}</tbody></table>"


def fig_html(fig, alt):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return f'<figure><img alt="{html.escape(alt)}" src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}"/>' \
           f"<figcaption>{html.escape(alt)}</figcaption></figure>"


# ------------------------------------------------------------------------------------------------------------ checks
def check_surface(n):
    flag = int(n.above_surface.map({True: 1, "True": 1}).fillna(0).sum()) if "above_surface" in n else -1
    calc = int((n.bsf < 0).sum())
    return dict(above_surface_flag=flag, depth_above_surface=calc, located=int(n.depth.notna().sum()))


def check_axial(n, r):
    ax = A["axial"]
    out = {}
    for lab, c in (("new", n), ("ref", r)):
        m = c.region.eq(ax["region"]) & c.tier.isin(ax["tiers"])
        out[lab] = dict(n=int(m.sum()), share=float((c.bsf[m] <= ax["within_km"]).mean()),
                        bsf_med=float(c.bsf[m].median()), bsf_d90=d90(c.bsf[m]))
    # the same events (tier A-B in either), so the share is not moved by tier changes
    m = (n.region.eq(ax["region"]) & n.tier.isin(ax["tiers"])) | (r.region.reindex(n.index).eq(ax["region"]) &
                                                                    r.tier.reindex(n.index).isin(ax["tiers"]))
    out["union_n"] = int(m.sum())
    out["union_share_new"] = float((n.bsf[m] <= ax["within_km"]).mean())
    out["union_share_ref"] = float((r.bsf.reindex(n.index)[m] <= ax["within_km"]).mean())
    return out


def check_gorda(n, r):
    rows = []
    for k, f in A["gorda_axis_ids"].items():
        I = ids(f)
        for lab, c in (("new", n), ("ref", r)):
            b = c.bsf.reindex(I)
            rows.append(dict(set=k, catalog=lab, n=int(b.notna().sum()), bsf_med=float(b.median()), bsf_d90=d90(b),
                             depth_med=float(c.depth.reindex(I).median())))
    return pd.DataFrame(rows).pivot(index="set", columns="catalog")


def mt_tables():
    a = pd.read_csv(S["mt_tables"]["comcat"])
    a = a[a.event_id.notna()].assign(ID=lambda d: d.event_id.astype(int))
    b = pd.read_csv(S["mt_tables"]["gorda_gate"])
    b = b[b.ID.notna() & b.kind.eq("ours-MT")].assign(ID=lambda d: d.ID.astype(int))
    return {"MT centroid (Gorda gate)": b.set_index("ID").z_mt, "ComCat depth of MT events": a.set_index("ID").depth}


def check_mt(n, r):
    rows = []
    for name, z in mt_tables().items():
        z = z[~z.index.duplicated()]
        for reg, g in n.reindex(z.index).groupby(n.region.reindex(z.index).fillna("none")):
            I = g.index
            dn, dr = n.depth.reindex(I) - z[I], r.depth.reindex(I) - z[I]
            rows.append(dict(reference=name, region=reg, n=int(dn.notna().sum()), dz_med_new=float(dn.median()),
                             absdz_med_new=float(dn.abs().median()), dz_med_ref=float(dr.median()),
                             absdz_med_ref=float(dr.abs().median())))
        dn, dr = n.depth.reindex(z.index) - z, r.depth.reindex(z.index) - z
        rows.append(dict(reference=name, region="all", n=int(dn.notna().sum()), dz_med_new=float(dn.median()),
                         absdz_med_new=float(dn.abs().median()), dz_med_ref=float(dr.median()),
                         absdz_med_ref=float(dr.abs().median())))
    return pd.DataFrame(rows).set_index(["reference", "region"])


def by_region(n, r, cols):
    rows = []
    for reg in REGION_ORDER + ["all"]:
        m = n.region.eq(reg) if reg != "all" else n.region.notna()
        I = n.index[m]
        d = dict(region=reg, n=int(m.sum()))
        for c in cols:
            d[f"{c}_new"] = float(n[c][I].median())
            d[f"{c}_ref"] = float(r[c].reindex(I).median())
        rows.append(d)
    return pd.DataFrame(rows).set_index("region")


def shifts(n, r, key):
    dz = n.depth - r.depth.reindex(n.index)
    g = pd.DataFrame(dict(dz=dz, key=key.reindex(n.index))).dropna().groupby("key").dz
    t = pd.DataFrame(dict(n=g.size(), dz_med=g.median(), dz_p10=g.quantile(0.1), dz_p90=g.quantile(0.9),
                          absdz_med=g.apply(lambda x: x.abs().median()), share_up_gt2km=g.apply(lambda x: (x < -2).mean()),
                          share_down_gt2km=g.apply(lambda x: (x > 2).mean())))
    return t


def dist_depth(n, r):
    bins = A["dist_bins_km"]
    rows = []
    for side, regs in (("offshore", OFFSHORE), ("onshore", REGION_ORDER[8:])):
        m = n.region.isin(regs) & n.tier.isin(["A", "B", "C"])
        b = pd.cut(n.dist_min[m], bins)
        for k, g in n[m].groupby(b, observed=True):
            I = g.index
            rows.append(dict(side=side, dist_min_km=str(k), n=len(I), depth_med_new=float(g.depth.median()),
                             depth_med_ref=float(r.depth.reindex(I).median()), bsf_med_new=float(g.bsf.median()),
                             bsf_med_ref=float(r.bsf.reindex(I).median()),
                             share_station_closer_than_depth_new=float((g.dist_min < g.depth).mean())))
    return pd.DataFrame(rows).set_index(["side", "dist_min_km"])


def check_negative_nodes(ssst_root, grid_manifest):
    """D-B128 (PI 2026-12-05): negative travel-time nodes in the run's grids (must be 0 everywhere).

    Raw fine grids: the build stops on any negative node (b4_time_grids asserts T >= 0; fluid-node negatives raise).
    The manifest's fluid_node_times count is reported. Corrected grids: every Loc2ssst pass g<k> of the run
    (b4_v6_reloc.lss_tile_check fails a tile on any negative node); the summary also gives the negatives that
    Loc2ssst's own grids would have had before the path scaling (neg_nodes_loc2ssst_unscaled)."""
    rows = []
    if grid_manifest and Path(grid_manifest).exists():
        m = json.loads(Path(grid_manifest).read_text())
        fl = (m.get("notes") or {}).get("fluid_node_times") or {}
        rows.append(dict(grids="raw fine grids (P and S)", n_grids=len(fl),
                         negative_nodes=int(sum(v.get("negative_set_0", 0) for v in fl.values())),
                         before_scaling=np.nan, path_scaled=np.nan, t_min=np.nan))
    for g in sorted(Path(ssst_root).glob("g[0-9]*/summary.json")) if ssst_root else []:
        d = json.loads(g.read_text())
        rows.append(dict(grids=f"{g.parent.name}: SSST CharDist {d['char_dist_km']:g} km", n_grids=d["corrected_grids"],
                         negative_nodes=int(d["negative_nodes"]),
                         before_scaling=d.get("neg_nodes_loc2ssst_unscaled", np.nan),
                         path_scaled=d.get("path_scaled_grids", np.nan), t_min=d.get("t_min")))
    return pd.DataFrame(rows).set_index("grids") if rows else None


# ------------------------------------------------------------------------------------------------------------ external
def load_ext(e):
    f, k = Path(e["file"]), e["kind"]
    if k == "anss":
        a = pd.read_csv(f, usecols=["time", "latitude", "longitude", "depth", "depthError", "type"])
        a = a[a.type.eq("earthquake")]
        return pd.DataFrame(dict(t=pd.to_datetime(a.time, utc=True), lat=a.latitude, lon=a.longitude, z=a.depth))
    if k == "gong":
        g = pd.read_csv(f)
        return pd.DataFrame(dict(t=pd.to_datetime(g.Time, utc=True, format="ISO8601"), lat=g.Lat, lon=g.Lon, z=g.Depth))
    if k == "liu":
        d = pd.read_csv(f, sep=r"\s+", skiprows=1, header=None, names=["t", "lat", "lon", "dep", "mag"])
        return pd.DataFrame(dict(t=pd.to_datetime(d.t.str.replace("/", "-"), utc=True, format="ISO8601"), lat=d.lat,
                                 lon=d.lon, z=d.dep))
    if k == "niksejel":
        d = pd.read_csv(f)
        return pd.DataFrame(dict(t=pd.to_datetime(d.iloc[:, 0].str.replace("/", "-") + "T" + d.iloc[:, 1], utc=True),
                                 lat=d.iloc[:, 2], lon=d.iloc[:, 3], z=d.iloc[:, 4].astype(float)))
    if k == "zhou":
        d = pd.read_csv(f)
        return pd.DataFrame(dict(t=pd.to_datetime(d.Date + "T" + d.time, utc=True), lat=d.latitude, lon=d.longitude,
                                 z=d["depth (km)"]))
    raise SystemExit(f"unknown external kind {k}")


def hav(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def match(ours, ext, dt, dmax):
    """Per row of ours, the index of the nearest-in-time external event within dt s and dmax km (or -1)."""
    te = ext.t.astype("int64").to_numpy() / 1e9
    o = np.argsort(te)
    te = te[o]
    to = ours.t.astype("int64").to_numpy() / 1e9
    i0, i1 = np.searchsorted(te, to - dt), np.searchsorted(te, to + dt)
    best, bdt = np.full(len(to), -1), np.full(len(to), np.inf)
    for k in range(int((i1 - i0).max()) if len(to) else 0):
        j = np.minimum(i0 + k, len(te) - 1)
        ok = (i0 + k) < i1
        jj = o[j]
        d = hav(ours.lat.values, ours.lon.values, ext.lat.values[jj], ext.lon.values[jj])
        ddt = np.abs(to - te[j])
        better = ok & (d <= dmax) & (ddt < bdt)
        best[better], bdt[better] = jj[better], ddt[better]
    return best


def check_external(n, r):
    rows = []
    ours = r[r.t.notna() & r.lat.notna()]                  # match on the reference epicentres, compare both depths
    for e in A["external"]:
        x = load_ext(e).dropna(subset=["t", "lat", "lon", "z"]).reset_index(drop=True)
        j = match(ours, x, A["match"]["dt_s"], A["match"]["dmax_km"])
        I = ours.index[j >= 0]
        z = pd.Series(x.z.values[j[j >= 0]], index=I)
        for reg, g in pd.Series(I, index=I).groupby(n.region.reindex(I).fillna("none").values):
            J = g.index
            dn, dr = n.depth.reindex(J) - z[J], r.depth.reindex(J) - z[J]
            if dn.notna().sum() < 5:
                continue
            rows.append(dict(catalog=e["name"], independent="yes" if e["independent"] else "NO", region=reg,
                             n=int(dn.notna().sum()), dz_med_new=float(dn.median()), absdz_med_new=float(dn.abs().median()),
                             dz_med_ref=float(dr.median()), absdz_med_ref=float(dr.abs().median())))
    return pd.DataFrame(rows).set_index(["catalog", "independent", "region"])


# ------------------------------------------------------------------------------------------------------------ figures
def figures(n, r, label, rl):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = []
    regs = [x for x in OFFSHORE if (n.region == x).sum() > 50]
    fig, axs = plt.subplots(2, 4, figsize=(13, 6), sharey=True)
    for ax, reg in zip(axs.flat, regs):
        m = n.region.eq(reg) & n.tier.isin(["A", "B", "C"])
        bins = np.arange(-1, 41, 1.0)
        ax.hist(r.bsf.reindex(n.index[m]).dropna(), bins, orientation="horizontal", histtype="step", color="0.5", label=rl)
        ax.hist(n.bsf[m].dropna(), bins, orientation="horizontal", histtype="step", color="C0", lw=1.6, label=label)
        ax.set_title(f"{reg} (n={int(m.sum())})", fontsize=9)
        ax.set_xlabel("events")
    for ax in axs[:, 0]:
        ax.set_ylabel("km below seafloor")
    axs[0, 0].invert_yaxis()
    axs[0, 0].legend(fontsize=8)
    out.append(fig_html(fig, f"Depth below the seafloor, tier A-C, offshore regions: {rl} (grey) and {label} (blue), same events."))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (side, regs_) in zip(axs, (("offshore", OFFSHORE), ("onshore", REGION_ORDER[8:]))):
        m = n.region.isin(regs_) & n.tier.isin(["A", "B", "C"])
        for c, lab, col in ((r.reindex(n.index[m]), rl, "0.5"), (n[m], label, "C0")):
            b = pd.cut(c.dist_min, np.arange(0, 85, 5))
            q = c.groupby(b, observed=True).bsf.quantile([0.1, 0.5, 0.9]).unstack()
            xm = [iv.mid for iv in q.index]
            ax.plot(xm, q[0.5], "-o", ms=3, color=col, label=f"{lab} median")
            ax.fill_between(xm, q[0.1], q[0.9], color=col, alpha=0.15)
        ax.set_title(f"{side}, tier A-C", fontsize=10)
        ax.set_xlabel("nearest station distance (km)")
    axs[0].set_ylabel("km below the solid surface (10-50-90 %)")
    axs[0].invert_yaxis()
    axs[0].legend(fontsize=8)
    out.append(fig_html(fig, "Depth against nearest-station distance (5 km bins): median and 10-90 % band."))
    z = mt_tables()["MT centroid (Gorda gate)"]
    z = z[~z.index.duplicated()]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(z, r.depth.reindex(z.index), "o", color="0.5", ms=4, label=rl)
    ax.plot(z, n.depth.reindex(z.index), "o", color="C0", ms=4, label=label)
    lim = [0, max(40, float(np.nanmax(n.depth.reindex(z.index))) + 2)]
    ax.plot(lim, lim, "k-", lw=0.6)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("MT centroid depth (km)")
    ax.set_ylabel("catalog depth (km bsl)")
    ax.legend(fontsize=8)
    out.append(fig_html(fig, "Catalog depth against moment-tensor centroid depth (Gorda gate table), same events."))
    return out


PROFILES = [("Gorda plate", 41.6, -126.2), ("Gorda Ridge", 42.4, -126.9), ("Blanco", 43.9, -128.4),
            ("Juan de Fuca plate", 46.3, -128.3), ("Axial", 45.95, -130.0), ("offshore forearc", 45.5, -124.9),
            ("Puget (onshore control)", 47.6, -122.3)]


def model_section(nc):
    """Vp and Vs of the product (blended) against Vp_tomography / Vs_tomography (the base model's values, unchanged
    in the product) at a few columns, and the map of the rule's P weight at 9 and 15 km."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import xarray as xr
    ds = xr.open_dataset(nc)
    rule = json.loads(ds.attrs.get("oceanic_rule", "{}"))
    out = [f"<h2>What changed in the model</h2><p>Product <code>{html.escape(str(nc))}</code> ({html.escape(ds.attrs.get('title', ''))}). "
           f"Solid lines: the blended Vp and Vs of this model; dashed: the base model's values (Vp_tomography, Vs_tomography, "
           f"unchanged in the product). Mantle {rule.get('mantle', {}).get('vp', '?')} km/s, crust "
           f"{rule.get('crust', {}).get('crust_km', '?')} km. The NonLinLoc grids apply the same rule cell by cell "
           f"(oceanic_rule.py).</p>"]
    fig, axs = plt.subplots(1, len(PROFILES), figsize=(14, 4.2), sharey=True)
    for ax, (nm, la, lo) in zip(axs, PROFILES):
        c = ds.sel(latitude=la, longitude=lo, method="nearest")
        z = ds.depth.values
        rock = c.medium.values == 0
        for v, col in (("Vp", "C0"), ("Vs", "C3")):
            ax.plot(np.where(rock, c[f"{v}_tomography"].values, np.nan), z, "--", color=col, lw=1)
            ax.plot(np.where(rock, c[v].values, np.nan), z, "-", color=col, lw=1.6, label=v)
        ax.set_title(f"{nm}\n{float(c.latitude):.2f}N {float(c.longitude):.2f}", fontsize=8.5)
        ax.set_ylim(40, -3)
        ax.set_xlim(0, 9)
        ax.set_xlabel("km/s")
    axs[0].set_ylabel("depth (km bsl)")
    axs[0].legend(fontsize=8)
    out.append(fig_html(fig, "Velocity columns: solid = this model, dashed = base model (v0.4.2)."))
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.5))
    for ax, d in zip(axs, (9.0, 15.0)):
        w = ds.oceanic_weight_p.sel(depth=d)
        dv = (ds.Vp - ds.Vp_tomography).sel(depth=d)
        im = ax.pcolormesh(ds.longitude, ds.latitude, dv.where(ds.medium.sel(depth=d) == 0), cmap="RdBu_r",
                           vmin=-1.5, vmax=1.5, shading="nearest")
        ax.contour(ds.longitude, ds.latitude, w, levels=[0.5], colors="k", linewidths=0.6)
        ax.set_title(f"Vp change at {d:g} km (contour: rule weight 0.5)", fontsize=9)
        ax.set_aspect(1 / np.cos(np.deg2rad(45)))
    fig.colorbar(im, ax=axs, shrink=0.7, label="Vp (this model) - Vp (base), km/s")
    out.append(fig_html(fig, "Where the model changed: Vp difference at 9 and 15 km below sea level, rock nodes."))
    return out


# ------------------------------------------------------------------------------------------------------------ main
CSS = """body{font-family:system-ui,sans-serif;max-width:1150px;margin:2em auto;padding:0 1em;color:#222;line-height:1.45}
table{border-collapse:collapse;font-size:12.5px;margin:.6em 0 1.2em}th,td{border:1px solid #ccc;padding:3px 7px;text-align:right}
th{background:#f2f2f2}td:first-child,th:first-child{text-align:left}h2{margin-top:1.8em;border-bottom:1px solid #ddd}
.pass{color:#1a7f37;font-weight:600}.fail{color:#cf222e;font-weight:600}.info{color:#555}figure{margin:1em 0}
figcaption{font-size:12px;color:#555}img{max-width:100%}code{background:#f5f5f5;padding:0 3px}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="v6.2")
    ap.add_argument("--jackknife")
    ap.add_argument("--sens", help="sensitivity root (sens_table.csv, decision.json)")
    ap.add_argument("--mags", help="magnitude table of the catalog (converged)")
    ap.add_argument("--clusters", help="clustering folder (regions_zbz.csv)")
    ap.add_argument("--tables", help="folder for the CSV tables (default: next to --out)")
    ap.add_argument("--note", default="", help="paragraph placed under the title (status of the run)")
    ap.add_argument("--model", help="the catalog's velocity product (netCDF with oceanic_rule): model section")
    ap.add_argument("--ssst", help="the chain's run root (g<k>/summary.json of the Loc2ssst passes): D-B128 check")
    ap.add_argument("--grid-manifest", help="manifest of the raw fine grids (b4_time_grids): D-B128 check")
    a = ap.parse_args()
    out = Path(a.out)
    td = Path(a.tables) if a.tables else out.parent / (out.stem + "_tables")
    td.mkdir(parents=True, exist_ok=True)
    n, r = load(a.catalog), load(A["ref_catalog"])
    rl, lab = A["ref_label"], a.label
    if not n.index.equals(r.index):
        print(f"WARNING: ID sets differ ({len(n)} vs {len(r)} rows)")
    seg = pd.read_parquet(A["segments"], columns=["ID", "seg"]).set_index("ID").seg
    res = {}
    S1 = check_surface(n)
    S2 = check_axial(n, r)
    G = check_gorda(n, r)
    MT = check_mt(n, r)
    RMS = by_region(n, r, ["rms", "rms_unweighted", "sig_z", "dist_min"])
    SH_R = shifts(n, r, n.region).reindex([x for x in REGION_ORDER if x in set(n.region.dropna())])
    SH_S = shifts(n, r, seg)
    DD = dist_depth(n, r)
    EXT = check_external(n, r)
    tabs = dict(gorda_axis=G, mt_offsets=MT, misfit_by_region=RMS, shift_by_region=SH_R, shift_by_segment=SH_S,
                depth_vs_nearest_station=DD, external_catalogs=EXT)
    JK = None
    if a.jackknife:
        j = pd.read_csv(a.jackknife).set_index("ID")
        reg = n.region.reindex(j.index).fillna("none")
        JK = pd.crosstab(reg, j.depth_jackknife, normalize="index").reindex([x for x in REGION_ORDER if x in set(reg)])
        JK["n"] = reg.value_counts()
        JK["absdz_jk_med_km"] = j.dz_jk_km.abs().groupby(reg).median()
        tabs["jackknife_by_region"] = JK
    for k, t in tabs.items():
        t.to_csv(td / f"{k}.csv", float_format="%.4f")
    ax = A["axial"]
    ok1 = S1["above_surface_flag"] == 0 and S1["depth_above_surface"] == 0
    ok2 = S2["new"]["share"] >= ax["target"]
    gd = G.loc["all"]
    mtc = MT.loc[("MT centroid (Gorda gate)", "all")]
    rms_all = RMS.loc["all"]
    summary = [
        ("Events above the solid surface (must be 0)",
         f"flag {S1['above_surface_flag']}, depth + surface &lt; 0: {S1['depth_above_surface']} of {S1['located']} located",
         "pass" if ok1 else "fail"),
        (f"Axial tier A-B within {ax['within_km']:g} km of the seafloor (target {ax['target']:.0%}; {rl} {ax['ref_value']:.1%})",
         f"{S2['new']['share']:.1%} of {S2['new']['n']} ({rl} on this run's reference file: {S2['ref']['share']:.1%} of {S2['ref']['n']})",
         "pass" if ok2 else "fail"),
        ("Gorda Ridge axis D90 below the seafloor (244 set-E events)",
         f"{gd[('bsf_d90', 'new')]:.1f} km ({rl} {gd[('bsf_d90', 'ref')]:.1f} km); median {gd[('bsf_med', 'new')]:.1f} km "
         f"({rl} {gd[('bsf_med', 'ref')]:.1f})", "info"),
        ("Offset from MT centroids (Gorda gate, all)",
         f"median depth - centroid {mtc.dz_med_new:+.1f} km, median |offset| {mtc.absdz_med_new:.1f} km "
         f"({rl}: {mtc.dz_med_ref:+.1f} / {mtc.absdz_med_ref:.1f} km; n = {mtc.n})", "info"),
        ("Misfit (median RMS, all events)", f"{rms_all.rms_new:.3f} s ({rl} {rms_all.rms_ref:.3f} s)",
         "pass" if rms_all.rms_new <= 1.05 * rms_all.rms_ref else "fail"),
    ]
    NEG = check_negative_nodes(a.ssst, a.grid_manifest) if (a.ssst or a.grid_manifest) else None
    if NEG is not None:
        tabs["negative_nodes"] = NEG
        NEG.to_csv(td / "negative_nodes.csv", float_format="%.4f")
        nn = int(NEG.negative_nodes.sum())
        summary.append(("Negative travel-time nodes, raw and corrected grids (D-B128; must be 0)",
                        f"{nn} in {len(NEG)} grid sets; Loc2ssst alone would have left "
                        f"{int(NEG.before_scaling.fillna(0).sum())} (path-scaled corrections, proposed)",
                        "pass" if nn == 0 else "fail"))
    if JK is not None:
        j = pd.read_csv(a.jackknife)
        vc = j.depth_jackknife.value_counts()
        summary.append(("Station jackknife (proposed D-B139)",
                        f"stable {vc.get('stable', 0)}, unstable {vc.get('unstable', 0)}, not tested {vc.get('not_tested', 0)}",
                        "info"))
    H = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Catalog {lab} acceptance</title><style>{CSS}</style></head><body>",
         f"<h1>Catalog {lab}: acceptance report</h1>",
         f"<p class='info'>Built {time.strftime('%Y-%m-%d %H:%M %Z')} by <code>b4_v62_acceptance.py</code> (branch reloc/v62). "
         f"Catalog <code>{html.escape(a.catalog)}</code>; reference {rl} <code>{html.escape(A['ref_catalog'])}</code>. "
         f"Every comparison uses the same event IDs in both catalogs. "
         + ("Decisions D-B130 to D-B139 are proposed, not adopted; " if lab == "v6.2" else "")   # D-B162: v6.3 reuses this report
         + f"nothing here is registered.</p>"]
    if a.note:
        H.append(f"<p>{a.note}</p>")
    H.append("<h2>Summary</h2><table><thead><tr><th>Check</th><th>Result</th><th></th></tr></thead><tbody>")
    for k, v, s in summary:
        H.append(f"<tr><td>{k}</td><td style='text-align:left'>{v}</td><td class='{s}'>{s}</td></tr>")
    H.append("</tbody></table>")
    H += figures(n, r, lab, rl)
    if a.model:
        H += model_section(a.model)
    if NEG is not None:
        H.append("<h2>Negative travel-time nodes (D-B128)</h2><p>The PI's rule (2026-12-05): no negative node in any grid "
                 "of the run, raw or corrected, P or S, at any SSST step, and no clamp. Raw grids: the build stops on a "
                 "negative node. Corrected grids: each Loc2ssst correction C is applied as C min(1, T/P), P the weighted "
                 "mean predicted travel time of the arrivals that measured it, and a tile fails on any negative node. "
                 "<i>before_scaling</i> counts the negative nodes Loc2ssst's own grids would have had.</p>" + table(NEG, nd=3))
    H.append(f"<h2>Axial</h2><p>Tier A-B events of region Axial. On the union of events that are tier A-B in either catalog "
             f"({S2['union_n']}): {S2['union_share_new']:.1%} within {ax['within_km']:g} km in {lab}, "
             f"{S2['union_share_ref']:.1%} in {rl}. Median depth below the seafloor {S2['new']['bsf_med']:.2f} km "
             f"({rl} {S2['ref']['bsf_med']:.2f}); 90th percentile {S2['new']['bsf_d90']:.2f} km ({rl} {S2['ref']['bsf_d90']:.2f}).</p>")
    H.append("<h2>Gorda Ridge axis</h2><p>The 244 axis events of the ridge-styles set E (tier A-B, sig_z &le; 3 km, depth "
             "quality ok, not floor-limited, not far-only, selected in v6.1) and its northern and southern clusters. "
             "km below the seafloor (bsf) and below sea level (depth).</p>" + table(G))
    H.append("<h2>Offsets from moment-tensor depths</h2><p>Catalog depth minus reference depth (km): MT centroids of the Gorda gate "
             "table, and the ComCat preferred depth of events with a ComCat moment tensor (a hypocentral depth from the land "
             "network, not a centroid). Positive = the catalog is deeper.</p>" + table(MT))
    H.append("<h2>Misfit</h2><p>Medians per region of the RMS (s), unweighted RMS, depth standard deviation sig_z (km) and "
             "nearest-station distance (km).</p>" + table(RMS, 3))
    H.append("<h2>Depth against nearest-station distance</h2><p>Tier A-C. A deep event far from every station is "
             "the geometry that trades depth for velocity.</p>" + table(DD))
    H.append(f"<h2>Depth shifts {lab} - {rl}</h2><p>Per region (km; negative = shallower in {lab}).</p>" + table(SH_R) +
             "<p>Per ridge-styles segment (seg of cat_seg.parquet).</p>" + table(SH_S))
    H.append("<h2>External catalogs</h2><p>Same event: origin times within 3 s and epicentres within 30 km of the "
             f"{rl} epicentre; depth of each catalog minus the external depth (km). <b>Independent</b> means not built on our "
             "OBS station geometry. Niksejel &amp; Zhang (2026) located offshore Cascadia events with the same Cascadia "
             "Initiative OBS (7D) that our catalog uses, and Zhou et al. (2024) used the 2012-2013 Blanco OBS (X9) that "
             "we also use: agreement with them is not an independent test. The Lange et al. (2026) Blanco pairs and the "
             f"Hirao et al. (2025) Mount St Helens pairs are in the chain's literature table (paired_{lab}.md).</p>")
    H.append("<ul>" + "".join(f"<li><b>{html.escape(e['name'])}</b> ({'independent' if e['independent'] else 'NOT independent'}): "
                              f"{html.escape(e['basis'])}</li>" for e in A["external"]) + "</ul>" + table(EXT))
    if JK is not None:
        H.append("<h2>Station jackknife (proposed D-B139)</h2><p>Each event relocated once without its nearest station in "
                 "the final SSST grids. stable: |dz| &le; max(2 km, 2 sig_z). Share per region.</p>" + table(JK, 3))
    if a.sens:
        sd = Path(a.sens) / "score"
        dec = json.loads((sd / "decision.json").read_text())
        st = pd.read_csv(sd / "sens_table.csv")
        st = st[st.pass_.eq("ssst16")]
        piv = st.pivot(index="set", columns="arm", values="absdz_mt_centroid_med")
        H.append("<h2>Sensitivity test (proposed D-B137, D-B138)</h2>"
                 f"<p>Choice: <b>{html.escape(str(dec.get('choice')))}</b>. {html.escape(str(dec.get('why', '')))}</p>"
                 "<p>Median |depth - MT centroid| (km) per test set and arm, final SSST pass:</p>" + table(piv) +
                 "<p>Median RMS (s):</p>" + table(st.pivot(index="set", columns="arm", values="rms_med"), 3) +
                 "<p>Median depth below the seafloor (km):</p>" + table(st.pivot(index="set", columns="arm", values="bsf_med")))
    if a.mags and Path(a.mags).exists():
        m = pd.read_csv(a.mags, low_memory=False)
        H.append(f"<h2>Magnitudes</h2><p>{html.escape(a.mags)}: {len(m)} rows; "
                 f"magnitude_source {n.magnitude_source.fillna('').value_counts().to_dict() if 'magnitude_source' in n else ''}. "
                 f"Median M change {lab} - {rl} on the same events: {float((n.M - r.M.reindex(n.index)).median()):+.3f}.</p>")
    if a.clusters and Path(a.clusters, "regions_zbz.csv").exists():
        cz = pd.read_csv(Path(a.clusters, "regions_zbz.csv")).set_index("region")
        H.append("<h2>Clustering (nearest-neighbour, v6.1 thresholds)</h2>" + table(cz))
    H.append("</body></html>")
    out.write_text("\n".join(H))
    write_manifest("b4_v62_acceptance", td, inputs=[a.catalog, A["ref_catalog"]] + ([a.jackknife] if a.jackknife else []),
                   outputs=[out] + sorted(td.glob("*.csv")),
                   params=dict(v62_accept=A, label=lab), counts=dict(surface=S1, axial=S2))
    print(json.dumps(dict(out=str(out), surface=S1, axial=S2), default=str))


if __name__ == "__main__":
    main()
