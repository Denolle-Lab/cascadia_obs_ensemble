"""Checks and figures of the offshore start model v0.5.0 (D-B159) and its rebuilds (v0.5.1 on v0.4.4, D-B162; v0.5.2
with the corrected forearc-wedge rule, D-B165); called by `b5_start_model.py qc`. The product's label, base model and
output file tag (v050, v051, v052) come from the product's attributes (version, base_version, base_netcdf).

Columns are evaluated at fine depth steps (0.1 km) with the product's own rule (oceanic_rule.Rule.blend on the
interpolated Vp_tomography / Vs_tomography and resolution of the base model), i.e. the values the travel-time fields
carry, not the 2-3 km product nodes. The D-B073 shallow-crust S cap (Vs <= Vp / 2.1 within 2.5 km of the seafloor
offshore) is applied as the builder does: on the model's share only for column A and v0.5.0 (shallow_cap weighted),
in full for v0.4.2.

Outputs (<out>): columns_v050.png (Vp and Vp/Vs against the published local models, 8 regions), columns_v050.csv,
vertical_times_v050.csv (one-way vertical P and S time from the seafloor to 10 km below it, per site and model),
maps_v050.png (Moho depth below the seafloor and the change of vertical P and S time against v0.4.2 and column A),
node_grid_check_v050.csv and node_grid_v050.png (vertical-time error of the 2-3 km product nodes as tomoDD reads them,
against the exact column: pilot D-B158 finding 5), qc_v050.json (counts, sha256 of the inputs).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import oceanic_rule as OR
from manifest import load_params, write_manifest

P = load_params()
S = P["start_model_v050"]
X = P["tomodd"]["models"]
HERE = Path(__file__).resolve().parent
LIT = HERE / "start_model" / "literature"

SITES = {"Axial": (45.95, -130.00), "Endeavour": (47.95, -129.10), "Blanco west": (44.05, -129.40),
         "Blanco ridge (east)": (43.30, -127.20), "Gorda Ridge": (42.00, -127.10), "Gorda plate": (41.00, -125.80),
         "Mendocino TF": (40.35, -125.60), "Explorer": (49.60, -128.60), "Nootka (seaward)": (49.30, -127.70),
         "JdF plate": (46.50, -128.00), "Forearc OR shelf": (44.60, -124.60)}
PANELS = [("Axial", ["wilcock2016_axial_HI"]),
          ("Endeavour", ["weekly2013_endeavour", "wilcock2002_endeavour"]),
          ("Blanco west", ["liu2025", "ren2023", "christeson2010_BL309"]),
          ("Blanco ridge (east)", ["liu2025", "ren2023", "christeson2010_BL302"]),
          ("Nootka (seaward)", ["hutchinson2023_seajade_start", "au1984_EX3", "au1984_EX2"]),
          ("Explorer", ["hutchinson2023_seajade_start", "au1984_EX3"]),
          ("Gorda plate", ["Stone2018_PNSN_JdF", "Dicke1998_GIL7", "NCSN_MEN_Castillo1993"]),
          ("JdF plate", ["morton2023_JdF", "Stone2018_Oregon_Trench"])]
ZMAX_BSF = 25.0
DZ = 0.1


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#9c9c9c", "axes.linewidth": 0.6,
                         "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlesize": 9.5,
                         "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 200,
                         "savefig.bbox": "tight", "figure.facecolor": "white"})


class Model:
    """A product (v0.4.2 or a rule product) evaluated on columns at fine depth."""

    def __init__(self, path, label):
        import b4_time_grids as TG
        self.ds = xr.open_dataset(path).load()
        self.label = label
        self.rule = OR.Rule.from_dataset(self.ds, store=Path(path).parent)
        self.proj = TG.proj()
        a = self.ds.attrs
        self.cap = (float(a["shallow_crust_vpvs"]), float(a["shallow_crust_thickness_km"]))
        self.weighted = bool(self.rule and (self.rule.prm.get("column") or {}).get("shallow_cap") == "weighted")

    def columns(self, lat, lon, z_bsf):
        """Vp, Vs (n_columns, n_depths) at depths z_bsf below each column's seafloor; seafloor from the plate file when
        the product has a rule, else from surface_elevation (the same D-B068 surface at the lattice)."""
        lat, lon = np.atleast_1d(lat), np.atleast_1d(lon)
        ds = self.ds
        sf_node = -ds.surface_elevation.interp(latitude=xr.DataArray(lat, dims="c"),
                                               longitude=xr.DataArray(lon, dims="c")).values
        sf = sf_node
        if self.rule is not None:
            xk, yk = (v / 1e3 for v in self.proj(lon, lat))
            col = self.rule.columns(xk, yk)
        zt = sf[:, None] + np.asarray(z_bsf)[None, :]                       # km bsl
        pts = dict(latitude=xr.DataArray(np.repeat(lat, zt.shape[1]).reshape(zt.shape), dims=("c", "z")),
                   longitude=xr.DataArray(np.repeat(lon, zt.shape[1]).reshape(zt.shape), dims=("c", "z")),
                   depth=xr.DataArray(zt, dims=("c", "z")))
        vpm = ds.Vp_tomography.interp(**pts).values
        vsm = ds.Vs_tomography.interp(**pts).values
        if self.rule is None:
            vp, vs, ws = vpm, vsm, np.zeros_like(vpm)
        else:
            rp = (ds.resolution_p > 0).astype("f8").interp(**pts).values
            rs = (ds.resolution_s > 0).astype("f8").interp(**pts).values
            c2 = {k: np.asarray(v)[:, None] for k, v in col.items()}
            vp, _ = self.rule.blend(vpm, "P", zt, sf[:, None], c2, rp)
            vs, ws = self.rule.blend(vsm, "S", zt, sf[:, None], c2, rs)
        off = ds.offshore.interp(latitude=xr.DataArray(lat, dims="c"), longitude=xr.DataArray(lon, dims="c"),
                                 method="nearest").values[:, None] == 1
        g, h = self.cap
        capped = np.minimum(vs, vp / g)
        if self.weighted:
            capped = ws * vs + (1.0 - ws) * capped
        vs = np.where(off & (np.asarray(z_bsf)[None, :] <= h), capped, vs)
        return vp, vs, sf

    def moho_bsf(self, lat, lon):
        if self.rule is None or "moho_depth" not in self.ds:
            return np.full(np.size(lat), np.nan)
        m = self.ds.moho_depth.sel(latitude=xr.DataArray(np.atleast_1d(lat), dims="c"),
                                   longitude=xr.DataArray(np.atleast_1d(lon), dims="c"), method="nearest").values
        s = -self.ds.surface_elevation.sel(latitude=xr.DataArray(np.atleast_1d(lat), dims="c"),
                                           longitude=xr.DataArray(np.atleast_1d(lon), dims="c"), method="nearest").values
        return m - s


def vertical_time(v, dz=DZ, zmax=10.0):
    n = int(round(zmax / dz))
    return np.sum(dz / v[..., :n], axis=-1)


def published():
    d = pd.concat([pd.read_csv(f) for f in sorted(LIT.glob("*_models.csv"))], ignore_index=True)
    d["vp"] = pd.to_numeric(d.vp_kms, errors="coerce")
    d["vs"] = pd.to_numeric(d.vs_kms, errors="coerce")
    d["vpvs_n"] = pd.to_numeric(d.vpvs, errors="coerce").fillna(d.vp / d.vs)
    d["z"] = pd.to_numeric(d.layer_top_km, errors="coerce")
    return d


def pub_column(p, sf):
    """layered published column at depth below the seafloor: (z_tops_bsf, vp, vpvs, datum); one block only."""
    datum = str(p.datum.iloc[0])
    z = p.z.values - (0.0 if datum.startswith("bsf") else sf)
    keep = np.r_[True, np.diff(p.z.values) > 0]                         # first block (some keys hold two)
    stop = np.argmin(keep) if not keep.all() else len(keep)
    return z[:stop], p.vp.values[:stop], p.vpvs_n.values[:stop], datum


def run(a):
    import matplotlib.pyplot as plt
    _style()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # the product's own label and base model (D-B165 fix: the v0.5.1 qc labelled the product v0.5.0 and compared it
    # with v0.4.2; a product built by b4_v62_model.py build records base_version and base_netcdf)
    with xr.open_dataset(a.product) as _p:
        pver = str(_p.attrs.get("version", "v0.5.0"))
        bver, bnc = _p.attrs.get("base_version"), _p.attrs.get("base_netcdf")
    base = Path(bnc) if bnc else Path(X["store"]) / X["name"] / "v0.4.2.nc"
    blab = f"v{bver}" if bver else "v0.4.2"
    plab = f"{pver} start model"
    tag = pver.replace(".", "")                                        # v0.5.0 -> v050 (the file names to v0.5.1)
    colA = Path(S["base_plate"]).parent / "v0.4.3Anom.nc"
    if not colA.exists():
        colA = Path("/wd4/mdenolle_v62/sens/models/cascadia_obs_tomo/v0.4.3Anom.nc")
    models = [Model(base, blab), Model(colA, "column A (v0.4.3 A)"), Model(a.product, plab)]
    z = np.arange(DZ / 2, ZMAX_BSF, DZ)
    la = np.array([v[0] for v in SITES.values()])
    lo = np.array([v[1] for v in SITES.values()])
    cols, times = [], []
    for m in models:
        vp, vs, sf = m.columns(la, lo, z)
        mo = m.moho_bsf(la, lo)
        for i, site in enumerate(SITES):
            cols.append(pd.DataFrame(dict(site=site, model=m.label, seafloor_bsl=round(float(sf[i]), 3), depth_bsf=z,
                                          vp=vp[i], vs=vs[i])))
            times.append(dict(site=site, model=m.label, seafloor_bsl=round(float(sf[i]), 3),
                              tP_0_10=round(float(vertical_time(vp[i])), 3), tS_0_10=round(float(vertical_time(vs[i])), 3),
                              tP_0_20=round(float(vertical_time(vp[i], zmax=20.0)), 3),
                              tS_0_20=round(float(vertical_time(vs[i], zmax=20.0)), 3),
                              moho_bsf=round(float(mo[i]), 2)))
    pub = published()
    for site, keys in PANELS:
        sf = [t for t in times if t["site"] == site][0]["seafloor_bsl"]
        for key in keys:
            p = pub[pub.paper_key == key]
            if p.empty or p.vs.isna().all() and p.vpvs_n.isna().all():
                if p.empty:
                    continue
            zt, vp, g, datum = pub_column(p, sf)
            zz = np.clip(zt, 0, None)
            k = np.clip(np.searchsorted(zz, z, side="right") - 1, 0, len(zz) - 1)
            vpz = vp[k]
            ok = np.isfinite(g).all()
            times.append(dict(site=site, model=f"published {key} ({datum[:4]})", seafloor_bsl=sf,
                              tP_0_10=round(float(vertical_time(vpz)), 3),
                              tS_0_10=round(float(vertical_time(vpz / g[k])), 3) if ok else np.nan,
                              tP_0_20=round(float(vertical_time(vpz, zmax=20.0)), 3) if zz[-1] >= 15 else np.nan,
                              tS_0_20=round(float(vertical_time(vpz / g[k], zmax=20.0)), 3) if ok and zz[-1] >= 15 else np.nan,
                              moho_bsf=round(float(zz[np.argmax(vp >= S["moho_vp"])]), 2) if (vp >= S["moho_vp"]).any() else np.nan))
    C = pd.concat(cols, ignore_index=True)
    C.round(4).to_csv(out / f"columns_{tag}.csv", index=False)
    T = pd.DataFrame(times)
    T.to_csv(out / f"vertical_times_{tag}.csv", index=False)

    # ---- figure 1: columns against the published models
    OURS = {blab: dict(color="#191919", lw=1.6), "column A (v0.4.3 A)": dict(color="#9c9c9c", lw=1.3, ls="--"),
            plab: dict(color="#1b64be", lw=2.4)}
    PUBC = [dict(color="#f47230", lw=1.4), dict(color="#00b894", lw=1.4), dict(color="#f47230", lw=1.2, ls=":")]
    fig, axs = plt.subplots(2, len(PANELS), figsize=(17, 8.6), sharey=True)
    for c, (site, keys) in enumerate(PANELS):
        g = C[C.site == site]
        sf = g.seafloor_bsl.iloc[0]
        for row, q in enumerate(("vp", "vpvs")):
            ax = axs[row, c]
            for lab, sty in OURS.items():
                h = g[g.model == lab]
                ax.plot(h.vp if q == "vp" else h.vp / h.vs, h.depth_bsf, label=lab if c == 0 else None, **sty)
            n = 0
            for key in keys:
                p = pub[pub.paper_key == key]
                if p.empty:
                    continue
                zt, vp, gg, datum = pub_column(p, sf)
                v = vp if q == "vp" else gg
                if not np.isfinite(v).all() or len(v) < 2:
                    n += 1
                    continue
                zz = np.clip(zt, 0, None)
                ze = np.r_[np.repeat(zz, 2)[1:], zz[-1] + 3.0]
                ve = np.repeat(v, 2)
                ax.plot(ve, ze, label=f"{key} ({datum[:4]})", **PUBC[n % 3])
                n += 1
            ax.set_ylim(ZMAX_BSF, 0)
            ax.set_xlim((1.5, 8.6) if q == "vp" else (1.5, 3.3))
            if row == 0:
                ax.set_title(f"{site}\nseafloor {sf:.1f} km", fontsize=9)
            if c == 0:
                ax.set_ylabel("Depth below seafloor (km)")
            ax.set_xlabel("Vp (km/s)" if q == "vp" else "Vp/Vs", fontsize=8)
            if row == 0:
                hh, ll = ax.get_legend_handles_labels()
                sel = [(x, y) for x, y in zip(hh, ll) if y and y not in OURS]
                if sel:
                    ax.legend(*zip(*sel), fontsize=5.8, loc="lower left")
    hh, ll = axs[0, 0].get_legend_handles_labels()
    keep = [(h, lab) for h, lab in zip(hh, ll) if lab in OURS]
    fig.legend(*zip(*keep), loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, -0.01, "Columns as the travel-time fields carry them (0.1 km steps, the product's rule on its base model). "
             "Published models: layer values from start_model/literature, converted to depth below the site's seafloor "
             "(bsl and elev datums shifted by it); each drawn to 3 km below its deepest layer top.", fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / f"columns_{tag}.png")
    plt.close(fig)

    # ---- figure 2: maps (Moho bsf, change of vertical P and S time 0-10 km bsf)
    ds = models[2].ds
    lat, lon = ds.latitude.values, ds.longitude.values
    LO, LA = np.meshgrid(lon, lat)
    offm = (ds.offshore.values == 1)
    sel = offm.ravel()
    zg = np.arange(DZ / 2, 10.0, DZ)
    tt = {}
    for m in models:
        vp, vs, _ = m.columns(LA.ravel()[sel], LO.ravel()[sel], zg)
        tt[m.label] = (vertical_time(vp), vertical_time(vs))
    def grid(v):
        o = np.full(LA.size, np.nan)
        o[sel] = v
        return o.reshape(LA.shape)
    mo = ds.moho_depth.values + ds.surface_elevation.values
    moA = models[1].ds.moho_depth.values + models[1].ds.surface_elevation.values
    panels = [(f"Moho below seafloor, {pver} (km)", np.where(offm, mo, np.nan), "viridis_r", (4, 14)),
              (f"Moho change {pver} - column A (km)", np.where(offm, mo - moA, np.nan), "RdBu_r", (-5, 5)),
              (f"P time 0-10 km bsf: {pver} - {blab} (s)", grid(tt[plab][0] - tt[blab][0]), "RdBu_r", (-0.6, 0.6)),
              (f"S time 0-10 km bsf: {pver} - {blab} (s)", grid(tt[plab][1] - tt[blab][1]), "RdBu_r", (-1.5, 1.5)),
              (f"P time: {pver} - column A (s)", grid(tt[plab][0] - tt["column A (v0.4.3 A)"][0]), "RdBu_r", (-0.3, 0.3)),
              (f"S time: {pver} - column A (s)", grid(tt[plab][1] - tt["column A (v0.4.3 A)"][1]), "RdBu_r", (-0.6, 0.6))]
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 11))
    for ax, (ttl, v, cm, (lo_, hi_)) in zip(axs.ravel(), panels):
        cmap = plt.get_cmap(cm).copy()
        cmap.set_bad("#f4f4f4")
        im = ax.pcolormesh(lon, lat, np.ma.masked_invalid(v), cmap=cmap, vmin=lo_, vmax=hi_, shading="nearest")
        for name, (la_, lo2) in SITES.items():
            ax.plot(lo2, la_, "k+", ms=5, mew=0.8)
        ax.set_title(ttl, fontsize=9)
        ax.set_xlim(-131.75, -123.5)
        ax.set_ylim(39.5, 50.6)
        ax.set_aspect(1 / np.cos(np.radians(45)))
        fig.colorbar(im, ax=ax, shrink=0.7, extend="both")
    fig.text(0.01, 0.005, "Offshore nodes only (product grid 0.1 x 0.125 deg). Positive time change = slower = events move up "
             "when the observed times are fixed. + = sites of the column figure.", fontsize=8, color="#666666")
    fig.tight_layout()
    fig.savefig(out / f"maps_{tag}.png")
    plt.close(fig)

    # ---- node-grid check (pilot D-B158 finding 5): tomoDD interpolates the product nodes linearly in depth, with the
    # first rock node copied upward (rock continuation). Vertical time seafloor -> 10 km bsf on those nodes against the
    # exact column (the travel-time fields carry the exact column; tomoDD MOD files carry nodes).
    dep = ds.depth.values
    ng = {}
    for m in models[1:]:
        d2 = m.ds
        med = d2.medium.values == 0
        sfn = -d2.surface_elevation.values
        for ph, var in (("P", "Vp"), ("S", "Vs")):
            v = np.where(med, d2[var].values, np.nan)                    # rock nodes only
            first = np.argmax(med, axis=0)                               # first rock node (top down)
            vt = np.take_along_axis(v, first[None], 0)[0]
            v = np.where(np.arange(len(dep))[:, None, None] < first[None], vt[None], v)
            zq = sfn[None] + zg[:, None, None]                           # fine depths below each column's seafloor
            vi = np.empty(zq.shape)
            for i in range(zq.shape[1]):
                for j in range(zq.shape[2]):
                    vi[:, i, j] = np.interp(zq[:, i, j], dep, v[:, i, j])
            t_nodes = np.sum(DZ / vi, axis=0)
            t_fine = grid(tt[m.label][0 if ph == "P" else 1])
            ng[(m.label, ph)] = np.where(offm, t_nodes - t_fine, np.nan)
    rows = []
    for (lab, ph), e in ng.items():
        e2 = e[np.isfinite(e)]
        rows.append(dict(model=lab, phase=ph, median_s=np.median(e2), p90_s=np.percentile(e2, 90),
                         max_s=e2.max(), share_gt_1s=(e2 > 1).mean(), n_columns=e2.size))
        for site, (la_, lo2) in SITES.items():
            i, j = np.abs(lat - la_).argmin(), np.abs(lon - lo2).argmin()
            rows.append(dict(model=lab, phase=ph, site=site, error_s=e[i, j]))
    NG = pd.DataFrame(rows)
    NG.round(3).to_csv(out / f"node_grid_check_{tag}.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 6.4))
    for ax, lab in zip(axs, [m.label for m in models[1:]]):
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#f4f4f4")
        im = ax.pcolormesh(lon, lat, np.ma.masked_invalid(ng[(lab, "S")]), cmap=cmap, vmin=-3, vmax=3, shading="nearest")
        ax.set_title(f"S time error on the 2 km nodes (s)\n{lab}", fontsize=9)
        ax.set_xlim(-131.75, -123.5)
        ax.set_ylim(39.5, 50.6)
        ax.set_aspect(1 / np.cos(np.radians(45)))
        fig.colorbar(im, ax=ax, shrink=0.7, extend="both")
    fig.text(0.01, 0.0, "Vertical S time seafloor -> 10 km below it, on the product nodes (linear in depth, first rock node "
             "copied upward, as tomoDD) minus the exact column. Positive = nodes too slow.", fontsize=7.5, color="#666666")
    fig.tight_layout()
    fig.savefig(out / f"node_grid_{tag}.png")
    plt.close(fig)
    print(NG[NG.site.isna()].round(2).to_string(index=False))

    q = {"product": str(a.product), "product_label": pver, "product_sha256": OR.sha256(a.product),
         "base": str(base), "base_label": blab, "base_sha256": OR.sha256(base),
         "columnA": str(colA), "columnA_sha256": OR.sha256(colA),
         "vertical_times": T[T.model.str.startswith(("v0.", "column"))].pivot(index="site", columns="model", values="tP_0_10").round(3).to_dict()}
    (out / f"qc_{tag}.json").write_text(json.dumps(q, indent=1))
    write_manifest(f"b5_start_model_qc_{pver}", out, inputs=[a.product, base, colA],
                   outputs=[out / f"{f}_{tag}.{e}" for f, e in (("columns", "png"), ("columns", "csv"),
                                                                 ("vertical_times", "csv"), ("maps", "png"),
                                                                 ("qc", "json"), ("node_grid_check", "csv"),
                                                                 ("node_grid", "png"))],
                   params={"sites": SITES, "panels": PANELS})
    pd.set_option("display.width", 200)
    print(T.pivot_table(index="site", columns="model", values=["tP_0_10"], aggfunc="first").round(2).to_string())
