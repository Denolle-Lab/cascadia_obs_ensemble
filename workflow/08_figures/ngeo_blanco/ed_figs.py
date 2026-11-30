"""Extended Data figures of the Blanco storyline (183 mm wide).

  ed1  class maps and basin extents (label-free, pre-registration): bathymetric profile with half-relief extents,
       B&N (2008) published extents and MAPRIDGES strands; every class map of the primary, controls and variants
  ed2  coverage, completeness and location: stations near the trace per period and per quarter, Mc along the trace,
       along-strike location difference to Zhou et al. (2024)
  ed3  power of the primary test (power.csv, label-free, committed before any label was read)
  ed4  every necessary check, counted control and class variant, options (a) binding and (b) reported (gate outputs)
  ed5  secondary analyses S1, S3, S5, S6, S7 and E1 (gate outputs)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import ngeo_style as N
import data as D
from ngeo_style import S, FS, INK, INK2

SR = (-14.0, 366.0)
MAPS = [("primary", "primary (binding)"), ("ebdR", "EBD = R (option b base, draft primary)"), ("ebdN", "EBD = N (V1)"),
        ("V2", "all five depressions R (V2)"), ("V3", "MAPRIDGES right-step gaps ± 5 km (V3)"),
        ("V4", "published extents, B&N 2008 (V4)"), ("steplim", "step-limited zones (N11)"),
        ("edgex", "edge bins dropped (N12)"), ("buffer0", "zone buffer 0 km (C18)"), ("buffer5", "zone buffer 5 km (C19)"),
        ("nortis", "ridge-transform ends dropped (C23)"), ("lozo_GD", "leave out GD (N3)"),
        ("lozo_CAS", "leave out CAS (N4)"), ("lozo_SUR", "leave out SUR (N5)"), ("surebd", "SUR + EBD vs N (wording rule)")]


def ed1(cfg):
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
        col = N.CLS_COL[lab] if lab != "N" else "#4f7894"
        ax.axvspan(r.s_lo, r.s_hi, color=col, alpha=0.15, lw=0)
        half = r.z_deepest_m + 0.5 * (min(r.z_sill_east_m, r.z_sill_west_m) - r.z_deepest_m)
        ax.plot([r.s_lo, r.s_hi], [half / 1000] * 2, color=col, lw=0.8)
        ax.plot([r.s_deepest], [r.z_deepest_m / 1000], marker="v", ms=3.5, color=col, ls="")
        S.text_halo(ax, r.s_deepest, r.z_deepest_m / 1000 - 0.12, f"{b}\n{r.length_km:.0f} km, {r.relief_m:.0f} m",
                    ha="center", va="top", color=col, fs=FS["small"] - 0.5)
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
    ax.set_ylabel("depth (km)")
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
    name = "ed1_class_maps"
    size = N.save(fig, cfg["out"], name)
    cap = ("Pre-registered basin extents and class maps of the Blanco gate. "
           "a, Deepest bathymetry within the band along the v2 trace (GMRT, 3-km running median) with each basin's "
           "extent at half relief (shading), half-relief level (line) and deepest point (triangle; label: length and "
           "relief), the extents published by Braunmiller & Nábělek (2008) converted to s (grey bars) and the "
           "MAPRIDGES v2602 transform strands A-E (bottom). "
           f"b, Class of every 5-km bin under the primary map and under each map used by the necessary checks, the "
           f"counted controls and the reported variants (R releasing, N non-releasing, X excluded; hatched: bin "
           f"dropped). All maps were fixed from bathymetry, the v2 trace, MAPRIDGES and published longitudes before "
           f"any swarm label was read (RULES.md sections 4.3-4.4, gate commit {cfg['gate_rules_commit']}).")
    return dict(name=name, size_mm=size, caption=cap, status="complete", kind="ed", number="1",
                title="Basin extents and class maps", inputs=["gmrt_profile", "basin_extents", "published_extents",
                                                             "strands", "class_maps"])


def ed2(cfg):
    W = N.COL2
    H = 9.1
    fig = N.fig_cm(W, H)
    # a: stations within 25 km per 10 km bin and period
    sc = pd.read_csv(cfg.path("station_cov_bins"))
    per = list(dict.fromkeys(sc.period))
    piv = sc.pivot(index="period", columns="s_centre", values="n_sta_25km").reindex(per)
    xl, wS = 3.9, W - 3.9 - 1.3
    axa = N.axes_cm(fig, xl, H - 0.45 - 2.0, wS, 2.0)
    sv = piv.columns.to_numpy(float)
    cmap = S.scm.scm_cmap("lipari", reverse=True, lo=0.08, hi=0.97)
    im = axa.pcolormesh(np.r_[sv - 5, sv[-1] + 5], np.arange(len(per) + 1), piv.to_numpy(float), cmap=cmap,
                        vmin=0, vmax=max(4, np.nanmax(piv.to_numpy())), shading="flat")
    for i in range(len(per)):
        for j, s in enumerate(sv):
            v = piv.iloc[i, j]
            if v == 0:
                axa.text(s, i + 0.5, "0", ha="center", va="center", fontsize=FS["small"] - 1, color="#8a8a8a")
    axa.set_yticks(np.arange(len(per)) + 0.5)
    axa.set_yticklabels([p.split(" ", 1)[1] for p in per], fontsize=FS["small"])
    axa.set_ylim(len(per), 0)
    axa.set_xlim(SR[1], SR[0])
    axa.set_xlabel("s (km)")
    cax = N.axes_cm(fig, xl + wS + 0.25, H - 0.45 - 2.0, 0.12, 2.0)
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.4)
    cb.set_label("stations within 25 km", fontsize=FS["small"])
    cax.tick_params(labelsize=FS["small"], length=1.5)
    N.letter(axa, "a", dx=-3.4, dy=0.05)
    # b: quarterly station counts
    q = pd.read_csv(cfg.path("station_cov_quarterly"))
    q["t"] = pd.to_datetime(q.quarter)
    axb = N.axes_cm(fig, 1.2, 0.95, 5.2, 4.6)
    for k, c, lab in (("n25", "#3a3a3a", "≤ 25 km"), ("n50", "#4f7894", "≤ 50 km"), ("n75", "#9fb8cc", "≤ 75 km")):
        axb.step(q.t, q[k], where="post", color=c, lw=0.9, label=lab)
    axb.axvspan(pd.Timestamp(D.T_OBS[0]), pd.Timestamp(D.T_OBS[1]), color="#f0e2d6", lw=0, zorder=0)
    axb.axvline(pd.Timestamp(D.T_X9[1]), color=INK2, lw=0.5, ls=(0, (2, 1.5)))
    S.text_halo(axb, pd.Timestamp("2012-10-15"), 0.97 * axb.get_ylim()[1], "X9", ha="left", va="top", color=INK2)
    S.text_halo(axb, pd.Timestamp("2013-12-01"), 0.97 * axb.get_ylim()[1], "Z5", ha="left", va="top", color=INK2)
    axb.legend(title="stations of\nthe trace", loc="upper left", fontsize=FS["small"], title_fontsize=FS["small"],
               bbox_to_anchor=(0.0, 0.9))
    axb.set_ylabel("stations")
    axb.set_xlabel("year")
    import matplotlib.dates as mdates
    axb.xaxis.set_major_locator(mdates.YearLocator(2))
    axb.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    S.clean(axb, grid_axis="y")
    N.letter(axb, "b", dx=-0.95, dy=0.1)
    # c: Mc along the trace
    mc = pd.read_csv(cfg.path("mc_along"))
    axc = N.axes_cm(fig, 7.5, 0.95, 5.2, 4.6)
    cols = [c for c in mc.columns if c.startswith("mc_")]
    pal = {"mc_all": INK, "mc_2010": "#9a9a9a", "mc_2011-2012": "#9fb8cc", "mc_2013-2015": "#4f7894",
           "mc_2016": "#c9a27a"}
    for c in cols:
        axc.plot(mc.s_centre, mc[c], marker="o", ms=2.2, lw=0.8 if c == "mc_all" else 0.6,
                 color=pal.get(c, "#777"), label=c.replace("mc_", "").replace("all", "2010-2016"))
    axc.set_xlim(SR[1], SR[0])
    axc.set_xlabel("s (km)")
    axc.set_ylabel("Mc, 10-km bins")
    axc.set_ylim(1.0, 2.95)
    axc.legend(fontsize=FS["small"], ncol=3, loc="upper left", columnspacing=0.8)
    S.clean(axc, grid_axis="y")
    N.letter(axc, "c", dx=-0.95, dy=0.1)
    # d: location check against Zhou et al. (2024)
    pr = pd.read_csv(cfg.path("loccheck_pairs"))
    lc = pd.read_csv(cfg.path("loccheck")).set_index("subset").loc["all common"]
    axd = N.axes_cm(fig, 13.75, 0.95, W - 13.75 - 0.3, 4.6)
    axd.hist(pr.ds.clip(-10, 10), bins=np.arange(-10, 10.01, 0.5), color="#9fb8cc", lw=0)
    for v in (-2.5, 2.5):
        axd.axvline(v, color=INK2, lw=0.6, ls=(0, (3, 2)))
    axd.set_xlabel("s(v6.1) − s(Zhou 2024) (km)")
    axd.set_ylabel("events")
    S.text_halo(axd, 0.02, 0.97, f"{int(lc.n):,} events\nmedian {lc.ds_median:+.2f} km\n16-84 %:\n"
                f"{lc.ds_p16:.2f} to {lc.ds_p84:+.2f} km\nsame class\n{100 * lc.same_class:.1f} %",
                transform=axd.transAxes, ha="left", va="top", zorder=6)
    S.clean(axd, grid_axis="y")
    N.letter(axd, "d", dx=-0.95, dy=0.1)
    name = "ed2_coverage"
    size = N.save(fig, cfg["out"], name)
    cap = ("Station coverage, completeness and location accuracy along the Blanco transform. "
           "a, Ocean-bottom and land stations within 25 km of each 10-km bin of the trace in four periods (the "
           "primary set uses the X9 and Z5 periods). b, Stations within 25, 50 and 75 km of the trace per quarter; "
           "shading: the primary window 2012-09-01 to 2015-09-30; dashed: the change from X9 to Z5. "
           "c, Magnitude of completeness of the v6.1 Mc map along the trace, 10-km bins, by period. "
           f"d, Along-strike difference between our locations and those of Zhou et al. (2024) for {int(lc.n):,} events "
           f"in both catalogs (2012-2013; matched within 3 s and 50 km; median {lc.ds_median:+.2f} km, 16-84 % range "
           f"{lc.ds_p16:.2f} to {lc.ds_p84:+.2f} km); dashed: the ±2.5 km zone buffer. Label-free inventories of the "
           "pre-registration.")
    return dict(name=name, size_mm=size, caption=cap, status="complete", kind="ed", number="2",
                title="Coverage, completeness and location", inputs=["station_cov_bins", "station_cov_quarterly",
                                                                    "mc_along", "loccheck", "loccheck_pairs"])


def ed3(cfg):
    pw = D.gate(cfg, "power")
    info = D.gate(cfg, "power_info")
    W, H = N.COL2, 6.2
    fig = N.fig_cm(W, H)
    axa = N.axes_cm(fig, 1.2, 1.0, 7.4, 4.6)
    axb = N.axes_cm(fig, 10.2, 1.0, 7.75, 4.6)
    if pw is None:
        N.placeholder(axa, "power", D.gate_path(cfg, "power"))
        N.placeholder(axb, "power", D.gate_path(cfg, "power"))
        cap = "Power of the primary test. Awaiting power.csv."
        status = "awaiting gate result"
    else:
        sig = sorted(pw.sigma.unique())
        cols = dict(zip(sig, ["#3a3a3a", "#4f7894", "#9fb8cc"]))
        for s_ in sig:
            g = pw[pw.sigma == s_]
            axa.plot(g.delta_pp, g.power, marker="o", ms=3, color=cols[s_], lw=0.9, label=f"σ = {s_:g}")
            axb.errorbar(g.delta_pp + (s_ - 0.5) * 0.8, g.mean_delta_sim, yerr=g.sd_delta_sim, fmt="o", ms=3,
                         color=cols[s_], lw=0.7, capsize=0, label=f"σ = {s_:g}")
        axa.axhline(0.8, color=INK2, lw=0.6, ls=(0, (3, 2)))
        S.text_halo(axa, 0.5, 0.82, "0.80 (FAIL reachable)", ha="left", va="bottom", color=INK2)
        axa.set_ylim(-0.03, 1.0)
        axa.set_xlabel("simulated effect δ (pp)")
        axa.set_ylabel("power (p ≤ 0.05 and Δ > 0)")
        axa.legend(title="along-strike random effect (logit SD)", fontsize=FS["small"], title_fontsize=FS["small"],
                   loc="upper left", bbox_to_anchor=(0.0, 0.75))
        S.clean(axa, grid_axis="y")
        axb.plot([0, 20], [0, 20], color=INK2, lw=0.5, ls=(0, (3, 2)))
        if info:
            axb.axhline(info["max_attainable_delta_pp"], color=S.ACCENT, lw=0.7)
            S.text_halo(axb, 6.3, info["max_attainable_delta_pp"] + 0.4,
                        f"largest attainable\nδ: {info['max_attainable_delta_pp']:.1f} pp", ha="left", va="bottom",
                        color=S.ACCENT)
        axb.axhline(0, color=INK2, lw=0.5)
        axb.set_xlabel("simulated effect δ (pp)")
        axb.set_ylabel("Δ in the simulations (pp, mean ± 1 SD)")
        S.clean(axb, grid_axis="y")
        status = "complete"
        cap = ("Power of the primary test (label-free simulation, RULES.md section 7, committed before any swarm label "
               "was read). a, Share of 1,000 simulated catalogs with Δ > 0 and circular-shift p ≤ 0.05 against the "
               "simulated difference in swarm share between R and N, for three strengths of an along-strike random "
               "effect (AR(1), 15 km correlation length). b, Mean and standard deviation of Δ in the simulations; "
               "line: the largest effect the families of the primary set can carry "
               f"({info['max_attainable_delta_pp']:.1f} pp, swarm-capable families in R bins all set to swarms; "
               f"base rate {info['s0_pct']:g} %). Minimum power at 10 pp: {info['POW_min_over_sigma_at_10pp']:g}; "
               "FAIL is therefore not reachable and the gate is PASS against not PASS.")
    N.letter(axa, "a", dx=-0.95, dy=0.1)
    N.letter(axb, "b", dx=-0.95, dy=0.1)
    name = "ed3_power"
    size = N.save(fig, cfg["out"], name)
    return dict(name=name, size_mm=size, caption=cap, status=status, gate_status=D.gate_status(cfg, D.gate_path(cfg, "power")),
                kind="ed", number="3", title="Power of the primary test", inputs=["power", "power_info"])


def ed4(cfg):
    ca, cb, var, res = (D.gate(cfg, k) for k in ("controls_a", "controls_b", "variants", "result"))
    W = N.COL2
    n = len(ca) if ca is not None else 37
    H = round(min(N.MAX_H - 0.5, 1.3 + 0.255 * (n + (len(var) if var is not None else 6) + 2)), 2)
    fig = N.fig_cm(W, H)
    ax = N.axes_cm(fig, 7.6, 0.95, W - 7.6 - 0.4, H - 1.4)
    if ca is None or res is None:
        N.placeholder(ax, "controls and variants", D.gate_path(cfg, "controls_a"))
        status, cap = "awaiting gate result", "Necessary checks, counted controls and class variants. Awaiting outputs."
    else:
        order = ca.copy()
        order["grp"] = np.where(order.necessary.astype(bool), 0, 1)
        order["num"] = order.control.str.extract(r"(\d+)").astype(int)
        order = order.sort_values(["grp", "num"]).reset_index(drop=True)
        rows = list(order.itertuples())
        y = 0
        ticks, labels = [], []
        bmap = cb.set_index("control") if cb is not None else None
        for grp, title in ((0, "necessary checks (each must give Δ > 0)"), (1, "counted controls (≥ 20 of 25 with Δ > 0)")):
            labels.append(title)
            ticks.append(y)
            y += 1
            for r in [r for r in rows if r.grp == grp]:
                ax.plot([r.delta], [y], marker="o", ms=3.6, mfc=INK if r.delta > 0 else "white", mec=INK, mew=0.6,
                        ls="", zorder=4)
                if bmap is not None and r.control in bmap.index:
                    ax.plot([bmap.loc[r.control, "delta"]], [y], marker="D", ms=2.8, mfc="#9fb8cc", mec="none", ls="",
                            zorder=3)
                ticks.append(y)
                labels.append(f"{r.control}  {r.label}")
                y += 1
        if var is not None:
            labels.append("class variants (reported)")
            ticks.append(y)
            y += 1
            for r in var.itertuples():
                ax.plot([r.delta], [y], marker="s", ms=3.4, mfc=INK if r.delta > 0 else "white", mec=INK, mew=0.6,
                        ls="", zorder=4)
                ticks.append(y)
                labels.append(f"{r.map}  ({r.R_eligible} R / {r.N_eligible} N bins, p = {r.p_one:.2f})")
                y += 1
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels, fontsize=FS["small"] - 0.5)
        for tl in ax.get_yticklabels():
            if tl.get_text().startswith(("necessary", "counted", "class variants")):
                tl.set_fontweight("bold")
        ax.set_ylim(y - 0.4, -0.6)
        A = res["option_a"]
        ax.axvline(0, color=INK2, lw=0.5)
        ax.axvline(A["delta"], color=INK, lw=0.9)
        ax.axvline(10, color=INK2, lw=0.6, ls=(0, (3, 2)))
        ax.set_xlabel("Δ = mean M1(R) − mean M1(N) (pp)")
        ax.set_xlim(-17, 24)
        S.clean(ax, grid_axis="x")
        ax.tick_params(axis="y", length=0)
        hd = [Line2D([], [], ls="", marker="o", ms=3.6, mfc=INK, mec=INK, label="option a (binding), Δ > 0"),
              Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec=INK, label="option a, Δ ≤ 0"),
              Line2D([], [], ls="", marker="D", ms=2.8, mfc="#9fb8cc", mec="none", label="option b (EBD = R, reported)"),
              Line2D([], [], color=INK, lw=0.9, label="observed Δ, primary")]
        ax.legend(handles=hd, loc="lower right", fontsize=FS["small"], frameon=True, framealpha=0.92, edgecolor="none")
        B = res["option_b"]
        status = "complete" if D.gate_status(cfg, D.gate_path(cfg, "controls_a")).startswith("committed") else \
            "awaiting gate result"
        nec = order[order.grp == 0]
        cap = ("Necessary checks, counted controls and class variants of the Blanco gate. Δ for each check "
               f"(option a, binding: circles; filled when Δ > 0) and, where defined, for option b (EBD releasing; "
               f"diamonds). Necessary checks with Δ > 0: {int((nec.delta > 0).sum())} of {len(nec)}; counted controls: "
               f"{A['sign_n']} of {A['sign_of']}. Squares: class variants with their circular-shift p. Vertical line: "
               f"observed Δ of the primary ({A['delta']:.1f} pp); dashed: the PASS threshold (10 pp). Verdicts: option a "
               f"{A['verdict']}; option b {B['verdict']}.")
    name = "ed4_controls"
    size = N.save(fig, cfg["out"], name)
    return dict(name=name, size_mm=size, caption=cap, status=status, kind="ed", number="4",
                title="Checks, controls and variants", inputs=["controls_a", "controls_b", "variants", "result"])


def ed5(cfg):
    res = D.gate(cfg, "result")
    e1 = D.gate(cfg, "e1_strands")
    W, H = N.COL2, 10.4
    fig = N.fig_cm(W, H)
    w = 4.9
    pos = [(1.25, 5.85), (7.3, 5.85), (13.15, 5.85), (1.25, 0.95), (7.3, 0.95), (13.15, 0.95)]
    axs = [N.axes_cm(fig, x, y, w if i % 3 != 2 else W - x - 0.3, 3.35) for i, (x, y) in enumerate(pos)]
    if res is None:
        for a in axs:
            N.placeholder(a, "secondary analyses", D.gate_path(cfg, "result"))
        cap, status = "Secondary analyses of the Blanco gate. Awaiting result.json.", "awaiting gate result"
    else:
        sec = res["secondary"]
        A = res["option_a"]
        # a: S1 normal-faulting share
        a = axs[0]
        for i, (k, lab) in enumerate((("S1_all", "all tensors"), ("S1_pre2010", "before 2010"))):
            d = sec[k]
            for j, c in enumerate(("R", "N")):
                v = d[f"share_{c}"] * 100
                a.bar(i * 2.6 + j, v, color=N.CLS_COL[c], width=0.85)
                a.text(i * 2.6 + j, v + 2, f"{d[f'{c}_normal']}/{d[f'{c}_total']}", ha="center", va="bottom",
                       fontsize=FS["small"])
            a.text(i * 2.6 + 0.5, -8, f"{lab}\np = {d['p_fisher_two']:.3f}", ha="center", va="top",
                   fontsize=FS["small"])
        a.set_xticks([])
        a.set_ylim(0, 100)
        a.set_ylabel("normal faulting (% of tensors)")
        a.set_title("S1 ComCat mechanisms by class", fontsize=FS["base"])
        S.clean(a, grid_axis="y")
        # b: S3 family fractions
        a = axs[1]
        d = sec["S3"]
        for j, c in enumerate(("R", "N")):
            v = d[f"frac_{c}"] * 100
            a.bar(j, v, color=N.CLS_COL[c], width=0.7)
            a.text(j, v + 2, f"{d[f'n_fam_{c}']} families", ha="center", va="bottom", fontsize=FS["small"])
        a.set_xticks([0, 1])
        a.set_xticklabels(["R", "N"])
        a.set_ylim(0, 100)
        a.set_ylabel("swarm families (%)")
        a.set_title(f"S3 family types (p = {d['p_one']:.2f})", fontsize=FS["base"])
        S.clean(a, grid_axis="y")
        # c: S5 Blanco Ridge, per-zone means
        a = axs[2]
        d = sec["S5"]
        pz = A["per_zone"]
        lab_ = ["GD", "CAS", "SUR", "EBD", "Blanco\nRidge", "other\nN"]
        val = [pz[z]["mean_M1"] for z in ("GD", "CAS", "SUR", "EBD")] + [d["BR_mean_M1"], d["other_N_mean_M1"]]
        col = [N.CLS_COL["R"]] * 3 + [N.CLS_COL["X"]] + [N.CLS_COL["N"]] * 2
        nb = [pz[z]["eligible_bins"] for z in ("GD", "CAS", "SUR", "EBD")] + [d["BR_bins"], d["other_N_bins"]]
        for i, (v, c, k) in enumerate(zip(val, col, nb)):
            a.bar(i, v if v is not None else 0, color=c, width=0.75)
            a.text(i, (v or 0) + 1.5, f"{k}", ha="center", va="bottom", fontsize=FS["small"] - 0.5, color=INK2)
        a.set_xticks(range(len(lab_)))
        a.set_xticklabels(lab_, fontsize=FS["small"])
        a.set_ylim(0, 36)
        a.set_ylabel("mean M1 of eligible bins (%)")
        a.set_title("per zone (number: eligible bins)", fontsize=FS["base"])
        S.clean(a, grid_axis="y")
        # d: S6 b and productivity (two small axes in the panel area)
        a = axs[3]
        d = sec["S6"]
        a.axis("off")
        a.set_title("S6 b and productivity", fontsize=FS["base"])
        x0, y0 = pos[3]
        a1 = N.axes_cm(fig, x0, y0, 1.8, 3.35)
        a2 = N.axes_cm(fig, x0 + 3.1, y0, 1.8, 3.35)
        for j, c in enumerate(("R", "N")):
            a1.bar(j, d[f"b_{c}"], color=N.CLS_COL[c], width=0.7)
            a2.bar(j, d[f"prod_{c}"], color=N.CLS_COL[c], width=0.7)
        for aa, lab, pp in ((a1, "b value", d["p_b"]), (a2, "offspring per parent", d["p_prod"])):
            aa.set_xticks([0, 1])
            aa.set_xticklabels(["R", "N"])
            aa.set_ylabel(lab)
            aa.set_xlabel(f"p = {pp:.2f}")
            S.clean(aa, grid_axis="y")
        # e: S7 depth layers
        a = axs[4]
        d = sec["S7"]
        for i, cut in enumerate(("5", "6", "7")):
            for j, layer in enumerate(("crust", "mantle")):
                v = d[f"{layer}_{cut}"]["delta"]
                a.bar(i * 2.6 + j, v, color="#c9a27a" if layer == "crust" else "#6a6a6a", width=0.85,
                      label=layer if i == 0 else None)
        a.axhline(0, color=INK2, lw=0.5)
        a.set_xticks([0.5, 3.1, 5.7])
        a.set_xticklabels(["5 km", "6 km", "7 km"])
        a.set_xlabel("crust-mantle cut below the seafloor")
        a.set_ylabel("Δ per layer (pp)")
        a.set_title("S7 depth (X9 window, depth_good)", fontsize=FS["base"])
        a.legend(fontsize=FS["small"], loc="upper right")
        S.clean(a, grid_axis="y")
        # f: E1 strand obliquity
        a = axs[5]
        if e1 is not None:
            a.scatter(e1.opening, e1.M1, s=20 + 0.02 * e1.n, c=INK, edgecolors="white", linewidths=0.4)
            for r in e1.itertuples():
                S.text_halo(a, r.opening, r.M1 + 1.5, r.Name.replace("Blanco ", ""), ha="center", va="bottom")
            a.axvline(0, color=INK2, lw=0.5)
            a.set_xlabel("strand opening component (unit vector)")
            a.set_ylabel("strand swarm share (%)")
            a.set_ylim(-2, 42)
            a.set_title(f"E1 strands (ρ = {sec['E1']['rho']:.2f}, 5 points)", fontsize=FS["base"])
            S.clean(a, grid_axis="y")
        else:
            N.placeholder(a, "E1 strands", D.gate_path(cfg, "e1_strands"))
        status = "complete" if D.gate_status(cfg, D.gate_path(cfg, "result")).startswith("committed") else \
            "awaiting gate result"
        s1, s3, s6 = sec["S1_all"], sec["S3"], sec["S6"]
        cap = ("Secondary analyses of the Blanco gate (none changes the verdict). "
               f"a, S1: share of ComCat moment tensors with normal faulting in R and N zones (all: {s1['R_normal']}/"
               f"{s1['R_total']} against {s1['N_normal']}/{s1['N_total']}, Fisher p = {s1['p_fisher_two']:.3f}). "
               f"b, S3: swarm share among swarm and mainshock-aftershock families of at least 5 events by majority bin "
               f"(R {100 * s3['frac_R']:.0f} %, N {100 * s3['frac_N']:.0f} %). "
               "c, Mean swarm share of the eligible bins per zone and on the Blanco Ridge (S5). "
               f"d, S6: b value (R {s6['b_R']:.2f}, N {s6['b_N']:.2f}) and aftershock productivity (R {s6['prod_R']:.2f}, "
               f"N {s6['prod_N']:.2f}). e, S7: Δ for crustal and mantle events at three crust-mantle cuts. "
               "f, E1 (exploratory): swarm share of the MAPRIDGES strands against their opening component. "
               "Benjamini-Hochberg q over S2, S3, S4 and S6: " +
               ", ".join(f"{k} {v['q']:.2f}" for k, v in sec["BH"].items()) + ".")
    for a, l in zip(axs, "abcdef"):
        N.letter(a, l, dx=-0.95, dy=0.32)
    name = "ed5_secondaries"
    size = N.save(fig, cfg["out"], name)
    return dict(name=name, size_mm=size, caption=cap, status=status, kind="ed", number="5",
                title="Secondary analyses", inputs=["result", "e1_strands"])


def make(cfg):
    N.use()
    return [ed1(cfg), ed2(cfg), ed3(cfg), ed4(cfg), ed5(cfg)]
