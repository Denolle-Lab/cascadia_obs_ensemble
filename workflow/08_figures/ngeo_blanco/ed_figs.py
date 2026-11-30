"""Extended Data figures of the Blanco package (183 mm wide), the ones that share no module:

  ed2   class maps of every check and variant, with the basin extents (label-free, pre-registration)
  ed3   station coverage, completeness and location accuracy (label-free inventories)
  ed5   every class variant, necessary check and counted control, labelled, options a (binding) and b (reported)
  ed6   power: the pre-registered label-free model, its ceiling, and the post-hoc empirical power on the real field
  ed10  secondary analyses: family types, per-zone means, b value and productivity, crust and mantle, strands,
        magnitude-shuffle check by class and the Mendocino bins
Every number comes from the gate tables (gate_outputs in the config); nothing of the test is recomputed. Intervals
added here are Wilson 95 % intervals of reported counts (family types), and are labelled as such.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import ngeo_style as N
import data as D
from ngeo_style import S, FS, INK, INK2

SR = (-14.0, 366.0)
POSTHOC = "#7a4f9a"
MAPS = [("primary", "pre-registered class map"),
        ("ebdR", "East Blanco Depression releasing"), ("ebdN", "East Blanco Depression non-releasing"),
        ("V2", "all five depressions releasing"), ("V3", "strand step gaps ± 5 km, no basin rule"),
        ("V4", "published extents (B&N 2008)"), ("surebd", "Surveyor and East Blanco only"),
        ("steplim", "zones limited to the strand gaps"), ("edgex", "bins near a zone edge dropped"),
        ("buffer0", "zone buffer 0 km"), ("buffer5", "zone buffer 5 km"),
        ("nortis", "ridge-transform ends dropped"), ("lozo_GD", "Gorda Depression left out"),
        ("lozo_CAS", "Cascadia Depression left out"), ("lozo_SUR", "Surveyor Depression left out")]
VARIANT_NAME = {"ebdR": "East Blanco Depression releasing", "ebdN": "East Blanco Depression non-releasing",
                "V2": "East and West Blanco depressions releasing (all five)",
                "V3": "strand step gaps ± 5 km, no basin rule", "V4": "published extents (B&N 2008)",
                "surebd": "Surveyor and East Blanco only (Gorda, Cascadia excluded)"}
CLUSTER_NAME = {"d3": "3-D distances, all depths", "d3q": "3-D distances, well-constrained depths",
                "df1.3": "fractal dimension 1.3", "df2.0": "fractal dimension 2.0",
                "df_est": "fractal dimension from the data", "eta0_shuf5": "stricter link threshold",
                "mc+0.3": "completeness magnitude + 0.3", "mc_best": "best-fit completeness magnitude",
                "mc_year": "completeness magnitude per year", "noM_floor": "events without magnitude at Mc",
                "storedM": "stored catalog magnitudes", "tierABC": "lowest location tier removed"}


def control_names(cfg, ctl):
    """Plain-language name of each necessary check and counted control (from its label and, for the left-out
    families, the family's start month and zone)."""
    fam = D.blanco_families(cfg).set_index("family_id")
    zp = D.zones_primary(cfg)

    def zone_of(s):
        for b, (lo, hi, lab) in zp.items():
            if lo <= s <= hi:
                return N.ZONE_NAME[b]
        return "Blanco Ridge" if 89.8 <= s <= 185.5 else f"s = {s:.0f} km"
    fixed = {"N1": "2012-2013 deployment only", "N2": "reclustered at one completeness magnitude (2.15)",
             "N3": "Gorda Depression left out", "N4": "Cascadia Depression left out",
             "N5": "Surveyor Depression left out", "N11": "zones limited to the strand gaps",
             "N12": "bins near a zone edge dropped", "C1": "only M ≥ 2.15 counted",
             "C2": "only M above the local completeness counted", "C3": "2013-2015 deployment only",
             "C4": "all years 2010-2016", "C17": "10-km bins", "C18": "zone buffer 0 km", "C19": "zone buffer 5 km",
             "C20": "eligibility at 50 earthquakes", "C21": "earthquakes pooled instead of bins",
             "C22": "within 7.5 km of the trace", "C23": "ridge-transform ends dropped",
             "C24": "previous catalog version with its own clustering", "C25": "best-located earthquakes only"}
    out = {}
    rank = 0
    for r in ctl.itertuples():
        if r.control in fixed:
            out[r.control] = fixed[r.control]
        elif str(r.label).startswith("clustering variant"):
            v = str(r.label).replace("clustering variant ", "")
            out[r.control] = "clustering: " + CLUSTER_NAME.get(v, v)
        elif pd.notna(getattr(r, "family_id", np.nan)):
            rank += 1
            f = fam.loc[int(r.family_id)]
            out[r.control] = (f"{['largest', '2nd', '3rd', '4th', '5th'][rank - 1]} family left out "
                              f"({int(r.family_events)} events; {f.start:%b %Y}, {zone_of(float(f.s_med))})")
        else:
            out[r.control] = str(r.label)
    return out


# ------------------------------------------------------------------ ED2: class maps
def ed2(cfg):
    W = N.COL2
    xl = 4.6
    wS = W - xl - 0.35
    hp, hm = 2.6, 0.26
    H = round(0.4 + hp + 1.0 + len(MAPS) * (hm + 0.06) + 0.95, 2)
    fig = N.fig_cm(W, H)
    zp = D.zones_primary(cfg)
    ex = D.extents(cfg)
    ax = N.axes_cm(fig, xl, H - 0.4 - hp, wS, hp)
    gp = pd.read_csv(cfg.path("gmrt_profile"))
    ax.plot(gp.s, gp.z_band_med3km / 1000, color=INK, lw=0.8, zorder=4)
    for b, r in ex.iterrows():
        lab = zp[b][2]
        col = N.CLS_COL[lab] if lab != "X" else "#8f8f8f"
        ax.axvspan(r.s_lo, r.s_hi, color=col, alpha=0.15, lw=0)
        half = r.z_deepest_m + 0.5 * (min(r.z_sill_east_m, r.z_sill_west_m) - r.z_deepest_m)
        ax.plot([r.s_lo, r.s_hi], [half / 1000] * 2, color=col, lw=0.8)
        ax.plot([r.s_deepest], [r.z_deepest_m / 1000], marker="v", ms=3.5, color=col, ls="")
        S.text_halo(ax, r.s_deepest, r.z_deepest_m / 1000 - 0.12, f"{b}\n{r.length_km:.0f} km, {r.relief_m:.0f} m",
                    ha="center", va="top", color=col if lab != "X" else INK2, fs=FS["small"] - 0.5)
    pub = pd.read_csv(cfg.path("published_extents"))
    pub = pub[pub.s_hi.notna()]
    for i, r in enumerate(pub.itertuples()):
        y = -2.30 - 0.14 * i
        ax.plot([r.s_lo, r.s_hi], [y, y], color=INK2, lw=1.0, solid_capstyle="butt")
        ax.text(0.5 * (r.s_lo + r.s_hi), y + 0.04, r.feature.split("(")[0].strip() + " (B&N 2008)", ha="center",
                va="bottom", fontsize=FS["small"] - 0.5, color=INK2)
    st = D.strands(cfg)
    for r in st.itertuples():
        ax.plot([r.s_lo, r.s_hi], [-5.75, -5.75], color="#6a6a6a", lw=1.6, solid_capstyle="butt")
        ax.text(0.5 * (r.s_lo + r.s_hi), -5.82, r.Name.replace("Blanco ", "strand "), ha="center", va="top",
                fontsize=FS["small"] - 0.5, color=INK2)
    ax.set_xlim(SR[1], SR[0])
    ax.set_ylim(-6.2, -1.95)
    ax.set_ylabel("elevation (km)")
    S.clean(ax, grid_axis="y")
    ax.tick_params(labelbottom=False)
    N.letter(ax, "a", dx=-3.6, dy=0.05)
    cm_ = D.class_maps(cfg)
    y0 = H - 0.4 - hp - 1.0
    axes = []
    for i, (mp, lab) in enumerate(MAPS):
        a = N.axes_cm(fig, xl, y0 - (i + 1) * (hm + 0.06), wS, hm, sharex=ax)
        for r in cm_.itertuples():
            c = getattr(r, mp)
            fc = N.CLS_COL.get(c, "white")
            a.add_patch(S.plt.Rectangle((r.bin_lo, 0), r.bin_hi - r.bin_lo, 1, facecolor=fc,
                                        edgecolor="white" if c in N.CLS_COL else "#c8c8c8", lw=0.3,
                                        hatch="////" if c == "-" else None))
        a.set_ylim(0, 1)
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        a.tick_params(labelbottom=False, bottom=False)
        a.text(-0.01, 0.5, lab, transform=a.transAxes, ha="right", va="center", fontsize=FS["small"],
               fontweight="bold" if mp == "primary" else "normal")
        axes.append(a)
    axes[-1].tick_params(labelbottom=True, bottom=True)
    axes[-1].set_xlabel("distance along the transform from the Gorda Ridge, s (km)")
    N.letter(axes[0], "b", dx=-3.6, dy=0.25)
    hd = N.cls_handles(ms=4.0) + [Line2D([], [], ls="", marker="s", ms=5, mfc="white", mec="#c8c8c8",
                                         label="bin dropped")]
    fig.legend(handles=hd, loc="upper right", bbox_to_anchor=(1.0, (y0 + 0.75) / H), ncol=4, frameon=False,
               fontsize=FS["small"])
    name = "ed2_class_maps"
    size = N.save(fig, cfg["out"], name)
    cap = ("Pre-registered basin extents and the class maps of every check and variant. "
           "a, Deepest seafloor within 6 km of the trace (GMRT, 3-km running median) with each basin's extent at half "
           "relief (shading), half-relief level (line) and deepest point (triangle; label: length and relief), the "
           "extents published by Braunmiller & Nábělek (2008; B&N) converted to along-strike distance (grey bars) and "
           "the MAPRIDGES transform strands A-E (bottom). "
           "b, Class of every 5-km bin under the pre-registered map (bold) and under the maps of the class variants, "
           "the necessary checks and the counted controls (orange: releasing; blue: non-releasing; grey: excluded; "
           "hatched: bin dropped). All maps were fixed from bathymetry, the adopted trace, MAPRIDGES and published "
           "longitudes before any swarm label was read.")
    return dict(name=name, size_mm=size, caption=cap, status="complete", kind="ed", number="2",
                title="Class maps of every check and variant",
                inputs=["gmrt_profile", "basin_extents", "published_extents", "strands", "class_maps"])


# ------------------------------------------------------------------ ED3: coverage
def ed3(cfg):
    W = N.COL2
    H = 9.1
    fig = N.fig_cm(W, H)
    sc = pd.read_csv(cfg.path("station_cov_bins"))
    per = list(dict.fromkeys(sc.period))
    plab = {p: (p.split(" ", 2)[2] if len(p.split(" ")) > 2 else p) for p in per}
    plab = {p: ("before the OBS, " if "pre" in p else "2012-2013 OBS, " if "X9" in p else "2013-2015 OBS, "
                if "Z5" in p else "after the OBS, ") + p.split()[-1] for p in per}
    piv = sc.pivot(index="period", columns="s_centre", values="n_sta_25km").reindex(per)
    xl, wS = 4.3, W - 4.3 - 1.3
    axa = N.axes_cm(fig, xl, H - 0.45 - 2.0, wS, 2.0)
    sv = piv.columns.to_numpy(float)
    cmap = S.scm.scm_cmap("lipari", reverse=True, lo=0.08, hi=0.97)
    im = axa.pcolormesh(np.r_[sv - 5, sv[-1] + 5], np.arange(len(per) + 1), piv.to_numpy(float), cmap=cmap,
                        vmin=0, vmax=max(4, np.nanmax(piv.to_numpy())), shading="flat")
    for i in range(len(per)):
        for j, s in enumerate(sv):
            if piv.iloc[i, j] == 0:
                axa.text(s, i + 0.5, "0", ha="center", va="center", fontsize=FS["small"] - 1, color="#6a6a6a")
    axa.set_yticks(np.arange(len(per)) + 0.5)
    axa.set_yticklabels([plab[p] for p in per], fontsize=FS["small"])
    axa.set_ylim(len(per), 0)
    axa.set_xlim(SR[1], SR[0])
    axa.set_xlabel("distance along the transform, s (km)")
    cax = N.axes_cm(fig, xl + wS + 0.25, H - 0.45 - 2.0, 0.12, 2.0)
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.4)
    cb.set_label("stations within 25 km", fontsize=FS["small"])
    cax.tick_params(labelsize=FS["small"], length=1.5)
    N.letter(axa, "a", dx=-3.8, dy=0.05)
    q = pd.read_csv(cfg.path("station_cov_quarterly"))
    q["t"] = pd.to_datetime(q.quarter)
    axb = N.axes_cm(fig, 1.2, 0.95, 5.2, 4.6)
    for k, c, lab in (("n25", "#2a2a2a", "≤ 25 km"), ("n50", "#1f5f99", "≤ 50 km"), ("n75", "#8fb0cc", "≤ 75 km")):
        axb.step(q.t, q[k], where="post", color=c, lw=0.9, label=lab)
    axb.axvspan(pd.Timestamp(D.T_OBS[0]), pd.Timestamp(D.T_OBS[1]), color="#f0e2d6", lw=0, zorder=0)
    axb.axvline(pd.Timestamp(D.T_X9[1]), color=INK2, lw=0.5, ls=(0, (2, 1.5)))
    yt = axb.get_ylim()[1] * 1.12
    axb.set_ylim(axb.get_ylim()[0], yt)
    S.text_halo(axb, pd.Timestamp("2013-10-01"), 0.985 * yt, "2012-13 ", ha="right", va="top", color=INK2)
    S.text_halo(axb, pd.Timestamp("2013-12-01"), 0.985 * yt, " 2013-15", ha="left", va="top", color=INK2)
    axb.legend(title="stations within", loc="upper left", fontsize=FS["small"], title_fontsize=FS["small"],
               bbox_to_anchor=(0.0, 0.88))
    axb.set_ylabel("stations")
    axb.set_xlabel("year")
    import matplotlib.dates as mdates
    axb.xaxis.set_major_locator(mdates.YearLocator(2))
    axb.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    S.clean(axb, grid_axis="y")
    N.letter(axb, "b", dx=-0.95, dy=0.1)
    mc = pd.read_csv(cfg.path("mc_along"))
    axc = N.axes_cm(fig, 7.5, 0.95, 5.2, 4.6)
    cols = [c for c in mc.columns if c.startswith("mc_")]
    pal = {"mc_all": INK, "mc_2010": "#9a9a9a", "mc_2011-2012": "#8fb0cc", "mc_2013-2015": "#1f5f99",
           "mc_2016": "#c9a27a"}
    for c in cols:
        axc.plot(mc.s_centre, mc[c], marker="o", ms=2.2, lw=0.8 if c == "mc_all" else 0.6,
                 color=pal.get(c, "#777"), label=c.replace("mc_", "").replace("all", "2010-2016"))
    axc.set_xlim(SR[1], SR[0])
    axc.set_xlabel("distance along the transform, s (km)")
    axc.set_ylabel("completeness magnitude, 10-km bins")
    axc.set_ylim(1.0, 2.95)
    axc.legend(fontsize=FS["small"], ncol=3, loc="upper left", columnspacing=0.8)
    S.clean(axc, grid_axis="y")
    N.letter(axc, "c", dx=-0.95, dy=0.1)
    pr = pd.read_csv(cfg.path("loccheck_pairs"))
    lc = pd.read_csv(cfg.path("loccheck")).set_index("subset").loc["all common"]
    axd = N.axes_cm(fig, 13.75, 0.95, W - 13.75 - 0.3, 4.6)
    axd.hist(pr.ds.clip(-10, 10), bins=np.arange(-10, 10.01, 0.5), color="#8fb0cc", lw=0)
    for v in (-2.5, 2.5):
        axd.axvline(v, color=INK2, lw=0.6, ls=(0, (3, 2)))
    axd.set_xlabel("s, this study − Zhou et al. (2024) (km)")
    axd.set_ylabel("earthquakes")
    S.text_halo(axd, 0.02, 0.97, f"{int(lc.n):,} earthquakes\nmedian {lc.ds_median:+.2f} km\n16-84 %:\n"
                f"{lc.ds_p16:.2f} to {lc.ds_p84:+.2f} km\nsame class\n{100 * lc.same_class:.1f} %",
                transform=axd.transAxes, ha="left", va="top", zorder=6)
    S.clean(axd, grid_axis="y")
    N.letter(axd, "d", dx=-0.95, dy=0.1)
    name = "ed3_coverage"
    size = N.save(fig, cfg["out"], name)
    cap = ("Station coverage, completeness and location accuracy along the Blanco transform. "
           "a, Ocean-bottom and land stations within 25 km of each 10-km bin of the trace in four periods; the test "
           "uses the 2012-2013 and 2013-2015 OBS deployments. b, Stations within 25, 50 and 75 km of the trace per "
           "quarter; shading: 1 September 2012 to 30 September 2015; dashed: the change of OBS deployment in "
           "October 2013. c, Completeness magnitude along the trace, 10-km bins, by period. "
           f"d, Along-strike difference between our locations and those of Zhou et al. (2024) for {int(lc.n):,} "
           f"earthquakes in both catalogs (2012-2013; median {lc.ds_median:+.2f} km, 16-84 % range {lc.ds_p16:.2f} to "
           f"{lc.ds_p84:+.2f} km; {100 * lc.same_class:.1f} % fall in the same geometry class); dashed: the ±2.5 km "
           "zone buffer. Label-free inventories fixed with the pre-registration.")
    return dict(name=name, size_mm=size, caption=cap, status="complete", kind="ed", number="3",
                title="Coverage, completeness and location", inputs=["station_cov_bins", "station_cov_quarterly",
                                                                    "mc_along", "loccheck", "loccheck_pairs"])


# ------------------------------------------------------------------ ED5: variants, checks and controls
def ed5(cfg):
    ca, cb, var, res, ver = (D.gate(cfg, k) for k in ("controls_a", "controls_b", "variants", "result",
                                                        "verification"))
    W = N.COL2
    if ca is None or res is None or var is None:
        fig = N.fig_cm(W, 8.0)
        ax = N.axes_cm(fig, 7.6, 0.95, W - 8.0, 6.6)
        N.placeholder(ax, "controls and variants", D.gate_path(cfg, "controls_a"))
        name = "ed5_checks_variants"
        size = N.save(fig, cfg["out"], name)
        return dict(name=name, size_mm=size, caption="Checks, controls and variants. Awaiting outputs.",
                    status="awaiting gate result", kind="ed", number="5", title="Checks, controls and variants",
                    inputs=["controls_a", "controls_b", "variants", "result"])
    names = control_names(cfg, ca)
    A, B = res["option_a"], res["option_b"]
    ca = ca.copy()
    ca["grp"] = np.where(ca.necessary.astype(bool), 1, 2)
    ca["num"] = ca.control.str.extract(r"(\d+)").astype(int)
    ca = ca.sort_values(["grp", "num"]).reset_index(drop=True)
    bmap = cb.set_index("control") if cb is not None else None
    v = var.sort_values("delta", ascending=False).reset_index(drop=True)
    nrow = len(v) + len(ca) + 3
    rh = 0.40
    H = round(0.5 + nrow * rh + 1.2, 2)
    fig = N.fig_cm(W, H)
    xa = 8.4
    ax = N.axes_cm(fig, xa, 0.95, W - xa - 2.2, nrow * rh)
    y = 0
    ticks, labels, heads = [], [], []
    heads.append((y, "class variants: how the depressions are classed (reported)"))
    y += 1
    for r in v.itertuples():
        ax.plot([r.delta], [y], marker="s", ms=4.0, mfc=INK if r.delta > 0 else "white", mec=INK, mew=0.7, ls="",
                zorder=4)
        ax.text(1.01, y, f"p = {r.p_one:.2f}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=FS["small"], color=INK)
        ticks.append(y)
        labels.append(f"{VARIANT_NAME.get(r.map, r.map)} ({r.R_eligible} / {r.N_eligible} bins)")
        y += 1
    for grp, title in ((1, "necessary checks: each had to give Δ > 0 for a PASS"),
                       (2, "counted controls: at least 20 of 25 had to give Δ > 0")):
        heads.append((y, title))
        y += 1
        for r in ca[ca.grp == grp].itertuples():
            ax.plot([r.delta], [y], marker="o", ms=3.6, mfc=INK if r.delta > 0 else "white", mec=INK, mew=0.6,
                    ls="", zorder=4)
            if bmap is not None and r.control in bmap.index and np.isfinite(bmap.loc[r.control, "delta"]):
                ax.plot([bmap.loc[r.control, "delta"]], [y], marker="D", ms=2.8, mfc="#8fb0cc", mec="none", ls="",
                        zorder=3)
            ticks.append(y)
            labels.append(names[r.control])
            y += 1
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=FS["small"])
    for yy, t in heads:
        ax.annotate(t, xy=(0.35 / W, yy), xycoords=("figure fraction", "data"), ha="left", va="center",
                    fontsize=FS["small"], fontweight="bold", annotation_clip=False)
        ax.axhline(yy + 0.5, color=S.GRID, lw=0.4, zorder=0)
    ax.set_ylim(y - 0.4, -0.6)
    ax.axvline(0, color=INK2, lw=0.5)
    ax.axvline(A["delta"], color=INK, lw=0.9)
    ax.axvline(10, color=INK2, lw=0.6, ls=(0, (3, 2)))
    if ver:
        ax.axvline(ver["null"]["p95"], color="#1f5f99", lw=0.6, ls=(0, (1.2, 1.2)))
    ax.set_xlabel("Δ = mean swarm share, releasing − non-releasing (pp)")
    ax.set_xlim(-17, 21)
    S.clean(ax, grid_axis="x")
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_ticks_position("bottom")
    hd = [Line2D([], [], ls="", marker="o", ms=3.6, mfc=INK, mec=INK, label="binding choice (EBD excluded), Δ > 0"),
          Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec=INK, label="binding choice, Δ ≤ 0"),
          Line2D([], [], ls="", marker="D", ms=2.8, mfc="#8fb0cc", mec="none", label="reported choice (EBD releasing)"),
          Line2D([], [], color=INK, lw=0.9, label=f"observed Δ ({A['delta']:.1f} pp)"),
          Line2D([], [], color=INK2, lw=0.6, ls=(0, (3, 2)), label="PASS threshold (10 pp)")]
    if ver:
        hd.append(Line2D([], [], color="#1f5f99", lw=0.6, ls=(0, (1.2, 1.2)),
                         label=f"null 95th percentile ({ver['null']['p95']:.1f} pp)"))
    fig.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, 1.0 - 0.05 / H), ncol=3, frameon=False,
               fontsize=FS["small"], columnspacing=1.2)
    status = "complete" if D.gate_status(cfg, D.gate_path(cfg, "controls_a")).startswith("committed") else \
        "awaiting gate result"
    nec = ca[ca.grp == 1]
    vv = var.set_index("map")
    cap = ("The sign of Δ depends on how the western depressions are classed; no check, control or variant reaches a "
           "PASS. "
           "Squares: class variants with their one-sided circular-shift p and the eligible releasing / non-releasing "
           f"bins: East Blanco Depression releasing {vv.loc['ebdR', 'delta']:+.1f} pp (p = {vv.loc['ebdR', 'p_one']:.2f}); "
           f"East and West Blanco depressions releasing {vv.loc['V2', 'delta']:+.1f} pp (p = {vv.loc['V2', 'p_one']:.2f}); "
           f"East Blanco non-releasing {vv.loc['ebdN', 'delta']:+.1f} pp; Surveyor and East Blanco only "
           f"{vv.loc['surebd', 'delta']:+.1f} pp; strand step gaps {vv.loc['V3', 'delta']:+.1f} pp; published extents "
           f"{vv.loc['V4', 'delta']:+.1f} pp. "
           f"Circles: the necessary checks ({int((nec.delta > 0).sum())} of {len(nec)} with Δ > 0) and the counted "
           f"controls ({A['sign_n']} of {A['sign_of']}) under the binding choice, which excludes the East Blanco "
           "Depression from both classes; filled when Δ > 0. Diamonds: the same under the reported choice, which "
           f"counts it as releasing ({B['sign_n']} of {B['sign_of']} controls with Δ > 0). Of the three releasing "
           "zones, only leaving out the Gorda Depression turns Δ positive "
           f"({float(nec.set_index('control').loc['N3', 'delta']):+.1f} pp). "
           f"Verdicts: binding {A['verdict']}; reported {B['verdict']}.")
    name = "ed5_checks_variants"
    size = N.save(fig, cfg["out"], name)
    return dict(name=name, size_mm=size, caption=cap, status=status, kind="ed", number="5",
                title="Class variants, checks and controls", panels=dict(names=names),
                inputs=["controls_a", "controls_b", "variants", "result", "verification"])


# ------------------------------------------------------------------ ED6: power
def ed6(cfg):
    pw, info, ver, vp = (D.gate(cfg, k) for k in ("power", "power_info", "verification", "verification_power"))
    res = D.gate(cfg, "result")
    W, H = N.COL2, 6.4
    fig = N.fig_cm(W, H)
    w = 4.75
    axa = N.axes_cm(fig, 1.2, 1.0, w, 4.6)
    axb = N.axes_cm(fig, 1.2 + w + 1.35, 1.0, w, 4.6)
    axc = N.axes_cm(fig, 1.2 + 2 * (w + 1.35), 1.0, W - (1.2 + 2 * (w + 1.35)) - 0.3, 4.6)
    if pw is None or info is None:
        for a in (axa, axb, axc):
            N.placeholder(a, "power", D.gate_path(cfg, "power"))
        cap, status = "Power of the primary test. Awaiting power.csv.", "awaiting gate result"
    else:
        sig = sorted(pw.sigma.unique())
        cols = dict(zip(sig, ["#2a2a2a", "#1f5f99", "#8fb0cc"]))
        for s_ in sig:
            g = pw[pw.sigma == s_]
            axa.plot(g.delta_pp + (s_ - 0.5) * 0.6, g.power, marker="o", ms=3, color=cols[s_], lw=0.9,
                     label=f"σ = {s_:g}")
            axb.errorbar(g.delta_pp + (s_ - 0.5) * 0.8, g.mean_delta_sim, yerr=g.sd_delta_sim, fmt="o", ms=3,
                         color=cols[s_], lw=0.7, capsize=0, label=f"σ = {s_:g}")
        axa.axhline(0.8, color=INK2, lw=0.6, ls=(0, (3, 2)))
        S.text_halo(axa, 0.2, 0.82, "0.80: needed for a FAIL", ha="left", va="bottom", color=INK2)
        axa.set_ylim(-0.03, 1.0)
        if ver:
            S.text_halo(axa, 0.97, 0.12, f"largest power in any row: {ver['power_model']['power_max_any_row']:g}",
                        transform=axa.transAxes, ha="right", va="bottom", color=INK)
        axa.set_xlabel("target effect (pp)")
        axa.set_ylabel("power (p ≤ 0.05 and Δ > 0)")
        axa.legend(title="random effect\nalong strike (logit SD)", fontsize=FS["small"], title_fontsize=FS["small"],
                   loc="upper left", bbox_to_anchor=(0.0, 0.72))
        S.clean(axa, grid_axis="y")
        axb.plot([0, 20], [0, 20], color=INK2, lw=0.5, ls=(0, (3, 2)))
        S.text_halo(axb, 15.5, 16.8, "target", ha="right", va="bottom", color=INK2, rotation=35)
        axb.axhline(info["max_attainable_delta_pp"], color=S.ACCENT, lw=0.7)
        S.text_halo(axb, 0.3, info["max_attainable_delta_pp"] + 0.6,
                    f"ceiling {info['max_attainable_delta_pp']:.1f} pp", ha="left", va="bottom", color=S.ACCENT)
        axb.axhline(0, color=INK2, lw=0.5)
        axb.set_xlabel("target effect (pp)")
        axb.set_ylabel("Δ in the simulations (pp, mean ± 1 SD)")
        S.clean(axb, grid_axis="y")
        if vp is not None:
            axc.plot(vp.added_pp, vp.power_p05, marker="o", ms=3.4, color=POSTHOC, lw=1.0)
            for r in vp.itertuples():
                S.text_halo(axc, r.added_pp, r.power_p05 + 0.04, f"{r.power_p05:.2f}", ha="center", va="bottom",
                            color=POSTHOC)
            axc.axhline(0.8, color=INK2, lw=0.6, ls=(0, (3, 2)))
            axc.axvline(10, color=INK2, lw=0.6, ls=(0, (3, 2)))
            axc.set_ylim(-0.03, 1.0)
            axc.set_xlabel("effect added to releasing bins (pp)")
            axc.set_ylabel("share of placements with p ≤ 0.05")
            S.text_halo(axc, 0.02, 0.97, "post hoc: real along-strike\nfield, class vector placed\nat "
                        f"{int(vp.placements.iloc[0])} circular shifts", transform=axc.transAxes, ha="left", va="top",
                        color=POSTHOC)
            S.clean(axc, grid_axis="y")
        else:
            N.placeholder(axc, "post-hoc empirical power", D.gate_path(cfg, "verification_power"))
        status = "complete"
        pc = ver["pass_ceiling"] if ver else None
        vpd = vp.set_index("added_pp") if vp is not None else None
        cap = ("Under the pre-registered power model neither a PASS nor a FAIL was reachable; on the real along-strike "
               "field the power at a 10-pp effect is low. "
               "a, Pre-registered, label-free simulation (committed before any swarm label was read): share of 1,000 "
               "simulated catalogs with Δ > 0 and circular-shift p ≤ 0.05 against the target difference in swarm "
               "share, for three strengths of an along-strike random effect. "
               "b, Mean and standard deviation of Δ in the same simulations. The simulated Δ cannot exceed "
               f"{info['max_attainable_delta_pp']:.1f} pp (red line): every swarm earthquake belongs to a family of "
               "five or more, and releasing bins hold on average only "
               f"{100 * info['capable_frac_mean_eligible_R']:.1f} % of their earthquakes in such families, so even "
               f"if every such family in a releasing bin were a swarm, a 10-pp contrast needed the non-releasing mean at "
               f"or below {pc['N_mean_needed_for_delta_star']:.1f} % against a Blanco base rate of {info['s0_pct']:g} %. "
               f"The model's power at 10 pp is therefore {info['POW_min_over_sigma_at_10pp']:g}, and a FAIL (which needs "
               "power ≥ 0.80) was not reachable either. At zero effect the model's Δ has a standard deviation of "
               f"{min(ver['power_model']['sd_delta_at_0']):.1f}-{max(ver['power_model']['sd_delta_at_0']):.1f} pp, "
               f"about a third of that of the circular-shift null on the real field ({ver['null']['sd']:.1f} pp), "
               f"which is why the observed Δ of {res['option_a']['delta']:.1f} pp lies outside the model's range. "
               "c, Post hoc: share of the circular-shift placements of the class vector on the real swarm-share field "
               "that reach p ≤ 0.05 when an effect is added to the releasing bins"
               + (f" ({vpd.loc[0, 'power_p05']:.2f} at 0 pp, {vpd.loc[10, 'power_p05']:.2f} at 10 pp, "
                  f"{vpd.loc[30, 'power_p05']:.2f} at 30 pp)." if vpd is not None else "."))
    N.letter(axa, "a", dx=-0.95, dy=0.1)
    N.letter(axb, "b", dx=-0.95, dy=0.1)
    N.letter(axc, "c", dx=-0.95, dy=0.1)
    name = "ed6_power"
    size = N.save(fig, cfg["out"], name)
    return dict(name=name, size_mm=size, caption=cap, status=status,
                gate_status=D.gate_status(cfg, D.gate_path(cfg, "power")), kind="ed", number="6",
                title="Power: pre-registered model and post-hoc field",
                inputs=["power", "power_info", "verification", "verification_power"])


# ------------------------------------------------------------------ ED10: secondary analyses
def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ed10(cfg):
    res, ver, e1, s8 = (D.gate(cfg, k) for k in ("result", "verification", "e1_strands", "s8_mfz"))
    W, H = N.COL2, 10.6
    fig = N.fig_cm(W, H)
    pos = [(1.3, 6.0, 4.1), (6.85, 6.0, 5.7), (13.95, 6.0, W - 13.95 - 0.3), (1.3, 0.95, 4.1), (6.85, 0.95, 5.7),
           (15.3, 0.95, W - 15.3 - 0.3)]
    axs = [N.axes_cm(fig, x, y, w, 3.4) for x, y, w in pos]
    if res is None:
        for a in axs:
            N.placeholder(a, "secondary analyses", D.gate_path(cfg, "result"))
        cap, status = "Secondary analyses. Awaiting result.json.", "awaiting gate result"
    else:
        sec = res["secondary"]
        A = res["option_a"]
        # a: family types
        a = axs[0]
        d = sec["S3"]
        for j, c in enumerate(("R", "N")):
            n = d[f"n_fam_{c}"]
            k = int(round(d[f"frac_{c}"] * n))
            lo, hi = wilson(k, n)
            a.errorbar([j], [100 * d[f"frac_{c}"]], yerr=[[100 * (d[f"frac_{c}"] - lo)], [100 * (hi - d[f"frac_{c}"])]],
                       fmt=N.CLS_MK[c], ms=5, color=N.CLS_COL[c], mec="white", mew=0.4, lw=0.9, capsize=0)
            a.text(j, 100 * hi + 3, f"{k} of {n}", ha="center", va="bottom", fontsize=FS["small"])
        a.set_xticks([0, 1])
        a.set_xticklabels(["releasing", "non-\nreleasing"])
        a.set_xlim(-0.6, 1.6)
        a.set_ylim(0, 100)
        a.set_ylabel("swarm families among families\nof ≥ 5 earthquakes (%)")
        a.set_title(f"family type by class (p = {d['p_one']:.2f})", fontsize=FS["base"])
        S.clean(a, grid_axis="y")
        # b: per-zone means
        a = axs[1]
        d5 = sec["S5"]
        pz = A["per_zone"]
        zones = ["GD", "CAS", "SUR", "EBD"]
        lab_ = ["Gorda\nDepr.", "Cascadia\nDepr.", "Surveyor\nDepr.", "East\nBlanco", "Blanco\nRidge", "other non-\nreleasing"]
        val = [pz[z]["mean_M1"] for z in zones] + [d5["BR_mean_M1"], d5["other_N_mean_M1"]]
        cls = ["R", "R", "R", "X", "N", "N"]
        nb = [pz[z]["eligible_bins"] for z in zones] + [d5["BR_bins"], d5["other_N_bins"]]
        for i, (v, c, k) in enumerate(zip(val, cls, nb)):
            a.plot([i], [v], marker=N.CLS_MK[c], ms=5.5, color=N.CLS_COL[c], mec="white", mew=0.4, ls="")
            a.text(i, v + 2.2, f"{k} bins", ha="center", va="bottom", fontsize=FS["small"] - 0.5, color=INK2)
        a.axhline(A["mean_M1_N"], color=N.CLS_COL["N"], lw=0.7, ls=(0, (4, 2)))
        a.set_xticks(range(len(lab_)))
        a.set_xticklabels(lab_, fontsize=FS["small"] - 0.5)
        a.set_xlim(-0.6, len(lab_) - 0.4)
        a.set_ylim(-2, 38)
        a.set_ylabel("mean swarm share of\neligible bins (%)")
        a.set_title("per zone (dashed: non-releasing mean)", fontsize=FS["base"])
        S.clean(a, grid_axis="y")
        # c: b value and productivity
        a = axs[2]
        d6 = sec["S6"]
        for j, c in enumerate(("R", "N")):
            a.plot([j], [d6[f"b_{c}"]], marker=N.CLS_MK[c], ms=5.5, color=N.CLS_COL[c], mec="white", mew=0.4, ls="")
            a.text(j + 0.12, d6[f"b_{c}"], f"{d6[f'b_{c}']:.2f}", ha="left", va="center", fontsize=FS["small"])
        a.set_xticks([0, 1])
        a.set_xticklabels(["releasing", "non-\nreleasing"])
        a.set_xlim(-0.5, 2.4)
        a.set_ylim(1.05, 1.45)
        a.set_ylabel("b value")
        a.text(0.03, 0.97, f"b difference {d6['b_R'] - d6['b_N']:+.2f}\n95 %: {d6['b_diff_lo']:+.2f} to "
               f"{d6['b_diff_hi']:+.2f}, p = {d6['p_b']:.2f}\n({d6['n_R']:,} and {d6['n_N']:,} earthquakes)",
               transform=a.transAxes, ha="left", va="top", fontsize=FS["small"])
        a.text(0.97, 0.05, f"aftershock productivity\n(offspring per parent):\nreleasing {d6['prod_R']:.2f} "
               f"({d6['parents_R']} parents)\nnon-releasing {d6['prod_N']:.2f} ({d6['parents_N']})\np = {d6['p_prod']:.2f};"
               " no interval\nin the test output", transform=a.transAxes, ha="right", va="bottom",
               fontsize=FS["small"], color=INK2)
        a.set_title("b value and productivity", fontsize=FS["base"])
        S.clean(a, grid_axis="y")
        # d: crust and mantle
        a = axs[3]
        d7 = sec["S7"]
        for i, cut in enumerate(("5", "6", "7")):
            for j, layer in enumerate(("crust", "mantle")):
                r = d7[f"{layer}_{cut}"]
                a.plot([i + (j - 0.5) * 0.3], [r["delta"]], marker="o" if layer == "crust" else "^", ms=4.5,
                       color="#a5763b" if layer == "crust" else "#2a2a2a", ls="",
                       label=layer if i == 0 else None)
                a.text(i + (j - 0.5) * 0.3, r["delta"] + (0.7 if r["delta"] >= 0 else -0.7),
                       f"{r['R_eligible']}/{r['N_eligible']}", ha="center", va="bottom" if r["delta"] >= 0 else "top",
                       fontsize=FS["small"] - 1.0, color=INK2)
        a.axhline(0, color=INK2, lw=0.5)
        a.set_xticks([0, 1, 2])
        a.set_xticklabels(["5 km", "6 km", "7 km"])
        a.set_xlim(-0.6, 2.6)
        a.set_ylim(-9, 8)
        a.set_xlabel("crust-mantle boundary below the seafloor")
        a.set_ylabel("Δ per layer (pp)")
        a.set_title("crust and mantle (2012-2013, good depths)", fontsize=FS["base"])
        a.legend(fontsize=FS["small"], loc="upper right", handletextpad=0.2)
        S.clean(a, grid_axis="y")
        # e: strands
        a = axs[4]
        E1v = ver["E1"] if ver else None
        if e1 is not None:
            a.scatter(e1.opening, e1.M1, s=12 + 0.015 * e1.n, c=INK, edgecolors="white", linewidths=0.4)
            off = {"Blanco A": (0.004, "left"), "Blanco B": (-0.004, "right")}
            for r in e1.itertuples():
                dx, ha_ = off.get(r.Name, (0.0, "center"))
                S.text_halo(a, r.opening + dx, r.M1 + 1.8, r.Name.replace("Blanco ", "strand "), ha=ha_, va="bottom")
            a.axvline(0, color=INK2, lw=0.5)
            a.set_xlabel("opening component of the strand (unit vector)")
            a.set_ylabel("strand swarm share (%)")
            a.set_ylim(-2, 44)
            a.set_xlim(-0.08, 0.075)
            ttl = f"strands: ρ = {sec['E1']['rho']:.2f}, 5 strands"
            if E1v:
                ttl += f", exact p = {E1v['p_one']:.2f}"
            a.set_title(ttl, fontsize=FS["base"])
            S.clean(a, grid_axis="y")
        else:
            N.placeholder(a, "strands", D.gate_path(cfg, "e1_strands"))
        # f: magnitude-shuffle check by class and Mendocino bins
        a = axs[5]
        s2 = A["S2"]
        rows = [("R", "releasing"), ("N", "non-releasing")]
        for i, (c, lab) in enumerate(rows):
            a.plot([s2[f"{c}_p05"], s2[f"{c}_p95"]], [i, i], color="#d4d4d4", lw=4.0, solid_capstyle="butt", zorder=2)
            a.plot([s2[f"{c}_mean"]] * 2, [i - 0.25, i + 0.25], color="#8a8a8a", lw=0.8, zorder=3)
            a.plot([s2[f"{c}_obs"]], [i], marker=N.CLS_MK[c], ms=5.0, mfc=N.CLS_COL[c], mec="white", mew=0.5,
                   ls="", zorder=5)
        labels = [r[1] for r in rows]
        if s8 is not None and len(s8):
            i = len(rows)
            a.scatter(s8.M1, np.full(len(s8), i) + np.linspace(-0.2, 0.2, len(s8)), s=10, marker="o", c="#4a4a4a",
                      edgecolors="white", linewidths=0.35, zorder=5)
            labels.append(f"Mendocino,\n10-km bins")
        a.set_yticks(range(len(labels)))
        a.set_yticklabels(labels, fontsize=FS["small"])
        a.set_ylim(len(labels) - 0.4, -0.6)
        a.set_xlim(-1, 30)
        a.set_xlabel("swarm share (%)")
        a.set_title("magnitudes shuffled", fontsize=FS["base"])
        S.clean(a, grid_axis="x")
        a.tick_params(axis="y", length=0)
        status = "complete" if D.gate_status(cfg, D.gate_path(cfg, "result")).startswith("committed") else \
            "awaiting gate result"
        s3, s5 = sec["S3"], sec["S5"]
        e_txt = ("e, Swarm share of the five MAPRIDGES strands against their opening component (exploratory; exact "
                 f"one-sided permutation p = {E1v['p_one']:.2f} over {E1v['n_perm']} orderings, and opening is "
                 "collinear with position along strike). ") if E1v else "e, Strands (exploratory). "
        bh_name = {"S2": "magnitudes shuffled", "S3": "family type", "S4": "decay with distance from releasing zones",
                   "S6_b": "b value", "S6_prod": "productivity"}
        cap = ("Secondary analyses of the Blanco test; none enters the verdict and none supports a geometry effect. "
               f"a, Swarm families among the families of five or more earthquakes, by the class of the bin holding most "
               f"of their members (releasing {int(round(s3['frac_R'] * s3['n_fam_R']))} of {s3['n_fam_R']}, "
               f"non-releasing {int(round(s3['frac_N'] * s3['n_fam_N']))} of {s3['n_fam_N']}; one-sided permutation "
               f"p = {s3['p_one']:.2f}); bars: Wilson 95 % intervals of these counts. "
               "b, Mean swarm share of the eligible bins of each zone, of the Blanco Ridge "
               f"({s5['BR_mean_M1']:.1f} %, {s5['BR_bins']} bins) and of the other non-releasing bins "
               f"({s5['other_N_mean_M1']:.1f} %, {s5['other_N_bins']} bins). "
               f"c, b value by class with the 95 % interval of the difference, and aftershock productivity (offspring "
               "per parent; the test output has no interval for it). "
               "d, Δ for crustal and mantle earthquakes of the 2012-2013 deployment with well-constrained depths, at "
               "three depths of the crust-mantle boundary; numbers: eligible releasing / non-releasing bins; no "
               "interval in the test output. " + e_txt +
               "f, Class-mean swarm share of the eligible releasing and non-releasing bins against the 5-95 % range "
               "(grey) and mean (tick) of 200 catalogs with magnitudes permuted "
               f"(releasing {s2['R_obs']:.1f} % against {s2['R_p05']:.1f}-{s2['R_p95']:.1f} %; non-releasing "
               f"{s2['N_obs']:.1f} % against {s2['N_p05']:.1f}-{s2['N_p95']:.1f} %), and the swarm share of the "
               "Mendocino transform's 10-km bins with at least 30 earthquakes in the same OBS window (no null). "
               "Benjamini-Hochberg q values: " + "; ".join(f"{bh_name.get(k, k)} {v['q']:.2f}"
                                                            for k, v in sec["BH"].items()) + ".")
    for a, l in zip(axs, "abcdef"):
        N.letter(a, l, dx=-1.05, dy=0.32)
    name = "ed10_secondaries"
    size = N.save(fig, cfg["out"], name)
    return dict(name=name, size_mm=size, caption=cap, status=status, kind="ed", number="10",
                title="Secondary analyses", inputs=["result", "verification", "e1_strands", "s8_mfz"])


def make(cfg):
    N.use()
    return [ed2(cfg), ed3(cfg), ed5(cfg), ed6(cfg), ed10(cfg)]
