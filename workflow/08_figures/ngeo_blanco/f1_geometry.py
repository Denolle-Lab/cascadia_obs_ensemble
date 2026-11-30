"""Fig. 1 (Nature Geoscience, 183 mm): Blanco transform geometry and the pre-registered geometry classes.

  a  location: offshore Cascadia plate boundaries (v2), the Blanco and Mendocino transforms, Pacific-Juan de Fuca
     motion (NNR-MORVEL56), outline of panel c
  b  class rule: coding of the five named depressions by the counted sources (RULES.md 4.2, gate commit) and the
     resulting class
  c  strip map in the Blanco frame (s along the transform, u across, west on the left): GMRT relief, v2 trace with its
     two step-overs (breaks_adopted.csv), MAPRIDGES v2602 strands, primary-set epicentres (no labels), ComCat moment
     tensors M >= 5.5 coloured by Frohlich class, X9 and Z5 ocean-bottom stations
  d  primary class map: 5 km bins R / N / X with the basin zones (extent +- 2.5 km)
  e  deepest bathymetry within the band along the trace, basin extents at half relief
  f  ComCat moment tensors within 25 km of the trace: magnitude against s, Frohlich class
  g  primary-set earthquakes per 5 km bin (label-free counts), eligibility threshold of 30

Every panel is outcome-independent (geometry, bathymetry, counts, mechanisms); nothing reads a swarm label.
"""
from __future__ import annotations

import subprocess

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

import ngeo_style as N
import data as D
from ngeo_style import S, FS, INK, INK2

SR = (-14.0, 366.0)          # s range of the strip (km); west (large s) on the left
UR = (-45.0, 40.0)
NAMES = {"GD": "Gorda\nDepression", "CAS": "Cascadia\nDepression", "SUR": "Surveyor\nDepression",
         "EBD": "East Blanco\nDepression", "WBD": "West Blanco\nDepression"}
ABBR = {"GD": "GD", "CAS": "CAS", "SUR": "SUR", "EBD": "EBD", "WBD": "WBD"}


def coding_table(cfg):
    """Rows (basin, source, code) of the coding table in RULES.md at the gate commit."""
    txt = subprocess.run(["git", "-C", str(D.ROOT), "show",
                          f"{cfg['gate_rules_commit']}:data/paper_plan/ngeo_gates/blanco_bends/RULES.md"],
                         capture_output=True, text=True).stdout
    if not txt:
        txt = (D.Path(cfg["gate_small"]) / "RULES.md").read_text()
    rows = []
    for ln in txt.splitlines():
        p = [x.strip() for x in ln.split("|")]
        if len(p) >= 8 and p[1] in ("GD", "CAS", "SUR", "EBD", "WBD") and "20" in p[2]:
            code = p[6]
            kind = ("listed" if "not counted" in code else "yes" if code.startswith("YES") else
                    "no" if code.startswith("NO") else "other")
            val = "yes" if code.startswith("YES") else "no"
            rows.append(dict(basin=p[1], source=p[2], code=code, kind=kind, val=val))
    return pd.DataFrame(rows)


def bathy(cfg, sec, srange, urange, step, name):
    tiles = sorted(D.Path(cfg["gmrt_tiles"]).glob("gmrt_*_med.nc"))
    mosaic = S.Relief(cfg["relief_cache"])
    return N.su_grid(sec, srange, urange, step, tiles, mosaic, cache=D.Path(cfg["cache"]) / f"{name}.npz")


def make(cfg):
    N.use()
    out = cfg["out"]
    W = N.COL2
    xl, xr = 1.25, 0.45                      # left and right margins (cm) of the along-strike stack
    wS = W - xl - xr
    hS = wS * (UR[1] - UR[0]) / (SR[1] - SR[0])
    hA = 5.0
    hcls, hprof, hmech, hcnt = 0.42, 2.0, 1.55, 1.45
    gap = 0.22
    H = round(0.35 + hA + 0.55 + hS + 0.40 + hcls + gap + hprof + gap + hmech + gap + hcnt + 0.85, 2)
    fig = N.fig_cm(W, H)
    facts = {}

    # ---------------- a: location map
    reg = [-131.6, -123.7, 40.0, 45.7]
    wA = 4.55
    hA_map = S.map_height(reg, wA)
    yA = H - 0.35 - hA_map
    axA = N.axes_cm(fig, 0.95, yA, wA, hA_map)
    m = S.MapAx(axA, reg, ticks=(2.0, 2.0), labels="WS")
    rel = S.Relief(cfg["relief_cache"])
    rel.draw(m, px=700)
    coast = S.gmt_lines(cfg["relief_cache"], "coast_h", "-Dh -W")
    S.draw_coast(m, coast)
    pb = S.pb2002_lines(cfg.path("pb2002"), axes=cfg.path("plate_axes"))
    S.draw_plates(m, pb, scale=0.8)
    trB = D.trace_lonlat(cfg, "BL")
    S.cased(axA, trB[:, 0], S.merc(trB[:, 1]), color=N.CLS_COL["R"], lw=1.6, zorder=8)
    # outline of panel c
    ss = np.r_[np.linspace(SR[0], SR[1], 40), np.full(10, SR[1]), np.linspace(SR[1], SR[0], 40), np.full(10, SR[0])]
    uu = np.r_[np.full(40, UR[0]), np.linspace(UR[0], UR[1], 10), np.full(40, UR[1]), np.linspace(UR[1], UR[0], 10)]
    lo, la = D.BL.lonlat(ss, uu)
    axA.add_patch(Polygon(np.c_[lo, S.merc(la)], closed=True, fill=False, ec=INK, lw=0.6, ls=(0, (2, 1.2)), zorder=9))
    S.text_halo(axA, -128.75, S.merc(44.78), "c", fs=FS["small"], fontweight="bold", ha="center", va="bottom", zorder=12)
    for txt, lon, lat, kw in (("Blanco\ntransform", -128.2, 43.10, dict(ha="center", va="top")),
                               ("Mendocino\ntransform", -126.6, 40.62, dict(ha="center", va="bottom")),
                               ("Pacific\nplate", -130.3, 41.4, dict(ha="center", va="center", color=INK2)),
                               ("Juan de Fuca\nplate", -127.4, 45.05, dict(ha="center", va="center", color=INK2)),
                               ("Gorda", -126.0, 42.0, dict(ha="center", va="center", color=INK2)),
                               ("North\nAmerica", -124.35, 44.6, dict(ha="center", va="center", color=INK2))):
        S.text_halo(axA, lon, S.merc(lat), txt, zorder=12, **kw)
    rate, az = S.draw_plate_motion(m, "PA", "JF", 42.35, -129.6, km_per_mm=1.6, label=False)
    S.text_halo(axA, -129.6, S.merc(42.2), f"PA-JF {rate:.0f} mm yr$^{{-1}}$", ha="center", va="top", zorder=26)
    m.scalebar(-131.35, 40.22, 100)
    m.north(-124.25, 40.35)
    N.letter(axA, "a", dx=-0.85, dy=0.08)
    facts["a"] = dict(pa_jf_rate_mm_yr=round(rate, 1), pa_jf_az=round(az, 1))

    # ---------------- b: class rule (coding table)
    ct = coding_table(cfg)
    basins = ["WBD", "EBD", "SUR", "CAS", "GD"]                       # west to east, as in panel c
    sources = ["E&W 1992", "B&N 2008", "Ren 2023", "Journeau 2026"]
    src_lab = ["E&W\n1992", "B&N\n2008", "Ren\n2023", "Jou.\n2026"]
    zp = D.zones_primary(cfg)
    xb, wb = 8.75, 3.35
    axB = N.axes_cm(fig, xb, H - 0.35 - 3.05 - 0.55, wb, 3.05)
    axB.set_xlim(-0.55, len(sources) + 0.85)
    axB.set_ylim(len(basins) - 0.5, -0.5)
    for i, b in enumerate(basins):
        for j, s_ in enumerate(sources):
            r = ct[(ct.basin == b) & (ct.source == s_)]
            if not len(r):
                continue
            r = r.iloc[0]
            if r.kind == "listed":
                axB.plot(j, i, marker="o", ms=5.0, mfc="white" if r.val == "no" else "#cfcfcf", mec="#9a9a9a",
                         mew=0.6, ls="")
            else:
                axB.plot(j, i, marker="o", ms=5.6, mfc=INK if r.val == "yes" else "white", mec=INK, mew=0.7, ls="")
        lab = zp[b][2]
        axB.plot(len(sources) + 0.45, i, marker=N.CLS_MK[lab], ms=6.0, mfc=N.CLS_COL[lab], mec="white", mew=0.5,
                 ls="", clip_on=False)
    axB.set_yticks(range(len(basins)))
    axB.set_yticklabels([f"{NAMES[b].replace(chr(10), ' ')} ({b})" for b in basins], fontsize=FS["small"])
    axB.set_xticks(list(range(len(sources))) + [len(sources) + 0.45])
    axB.set_xticklabels(src_lab + ["class"], fontsize=FS["small"])
    axB.xaxis.tick_top()
    axB.tick_params(axis="both", length=0, pad=2)
    for sp in axB.spines.values():
        sp.set_visible(False)
    axB.axvline(len(sources) - 0.5, color=S.GRID, lw=0.5)
    axB.axvline(len(sources) - 1.5, color=S.GRID, lw=0.5, ls=":")
    fig.text(6.35 / W, (H - 0.35 - 3.05 - 0.55 - 0.25) / H,
             "filled: the source calls it a pull-apart basin or spreading centre\n"
             "(morphology or mechanisms); open: it does not; grey: listed, not\n"
             "counted. R needs every counted source.",
             fontsize=FS["small"], color=INK2, va="top", ha="left")
    N.letter(axB, "b", dx=-3.55, dy=0.62)
    facts["b"] = {b: dict(yes=int(((ct.basin == b) & (ct.kind == "yes")).sum()),
                          counted=int(((ct.basin == b) & (ct.kind.isin(["yes", "no"]))).sum()), cls=zp[b][2])
                  for b in basins}

    # legend block
    xL = 13.35
    yL = H - 0.55
    hd = []
    hd += [Line2D([], [], color=INK, lw=1.0, label="plate boundary v2 (Blanco trace)"),
           Line2D([], [], color=INK, lw=0.8, ls=(0, (1.5, 1.2)), label="step-over connector"),
           Line2D([], [], color="#a8a8a8", lw=0.8, ls=(0, (3, 1.5)), label="MAPRIDGES v2602 strand"),
           Line2D([], [], ls="", marker="o", ms=2.2, mfc="#ffe9a6", mec="none", label="earthquake 2012-09 to 2015-09")]
    for k in ("X9", "Z5"):
        st = N.NET_STYLE[k]
        hd.append(Line2D([], [], ls="", marker=st["marker"], ms=4.0, mfc=st["mfc"], mec=st["mec"], mew=0.5,
                         label=st["label"]))
    leg1 = fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(xL / W, yL / H), frameon=False,
                      fontsize=FS["small"], handlelength=1.8, labelspacing=0.35)
    leg1.get_frame().set_linewidth(0)
    yL2 = yL - 2.45
    fig.text(xL / W, yL2 / H, "geometry class (b, d)", fontsize=FS["small"], fontweight="bold", va="top")
    leg2 = fig.legend(handles=N.cls_handles(), loc="upper left", bbox_to_anchor=(xL / W, (yL2 - 0.12) / H),
                      frameon=False, fontsize=FS["small"], ncol=1, labelspacing=0.3)
    yL3 = yL2 - 1.25
    fig.text((xL + 0.0) / W, yL3 / H, "Frohlich class (c, f)", fontsize=FS["small"], fontweight="bold", va="top")
    fig.legend(handles=N.fro_handles(), loc="upper left", bbox_to_anchor=(xL / W, (yL3 - 0.12) / H),
               frameon=False, fontsize=FS["small"], ncol=2, columnspacing=0.8, labelspacing=0.3)

    # ---------------- c: strip map
    yC = H - 0.35 - hA - 0.55 - hS
    axC = N.axes_cm(fig, xl, yC, wS, hS)
    sm = N.StripMap(axC, D.BL, SR, UR, invert=True)
    s_, u_, z_ = bathy(cfg, D.BL, SR, UR, 0.25, "bathy_bl_su_0p25")
    cmap = S.scm.scm_cmap("oslo", lo=0.30, hi=0.97)
    zmin, zmax = -4900.0, -1700.0
    sm.relief(s_, u_, z_, cmap, zmin, zmax, ve=5.0, strength=0.5)
    # strands
    st_ = D.strands(cfg)
    for r in st_.itertuples():
        axC.plot([r.s1, r.s2], [r.u1, r.u2], color="#f2f2f2", lw=0.8, ls=(0, (3, 1.5)), zorder=5)
    # trace
    for name, s0, u0 in D.trace_su(cfg, "BL"):
        if "step" in name:
            axC.plot(s0, u0, color=INK, lw=0.9, ls=(0, (1.5, 1.2)), zorder=7)
        else:
            S.cased(axC, s0, u0, color=INK, lw=1.0, zorder=7)
    # events (primary set, no labels)
    ev = D.events_e0(cfg, primary=True).sort_values("M")
    axC.scatter(ev.s, ev.u, s=S.msize(ev.M, 0.55), c="#ffe9a6", edgecolors="none", alpha=0.55, zorder=6,
                rasterized=True)
    # stations
    stn = D.stations_near(cfg)
    for k in ("X9", "Z5"):
        g = stn[(stn.network == k) & stn.u.between(*UR) & stn.s.between(*SR)]
        st = N.NET_STYLE[k]
        axC.plot(g.s, g.u, ls="", marker=st["marker"], ms=3.6, mfc=st["mfc"], mec=st["mec"], mew=0.5, zorder=10)
    # mechanisms, M >= 5.5 (ComCat epicentres)
    mt = D.mechanisms(cfg, "BL")
    mtb = pd.read_csv(cfg.path("comcat_blanco")).set_index("id")
    big = mt[mt.mag >= 5.5].sort_values("mag")
    nbb = 0
    for r in big.itertuples():
        fro = mtb.loc[r.id, "frohlich"] if r.id in mtb.index else r.frohlich
        if UR[0] < r.u < UR[1]:
            if sm.beachball([r.mrr, r.mtt, r.mpp, r.mrt, r.mrp, r.mtp], r.lon, r.lat, r.s, r.u, 6.2,
                            N.FRO_COL[fro], zorder=11, lw=0.3) is not None:
                nbb += 1
    # step-overs
    bk = D.breaks(cfg, "BL")
    pts = np.vstack([np.c_[s0, u0] for n, s0, u0 in D.trace_su(cfg, "BL") if "step" not in n])
    for r in bk.itertuples():
        near = pts[np.abs(pts[:, 0] - r.s_break) <= 4.0]
        umin = float(near[:, 1].min()) if len(near) else 0.0
        S.text_halo(axC, r.s_break, umin - 4.0, f"{r.offset_km:.1f} km\nstep-over", ha="center", va="top",
                    zorder=14, fs=FS["small"])
    for txt, s0, u0, kw in (("Gorda\nRidge", -6.0, -20.0, dict(ha="center", va="center")),
                            ("Juan de Fuca\nRidge (Cleft)", 362.0, 30.0, dict(ha="left", va="center")),
                            ("Blanco Ridge", 137.0, 8.5, dict(ha="center", va="center")),
                            ("Pacific plate", 105.0, -38.0, dict(ha="center", va="center", color=INK2)),
                            ("Juan de Fuca plate", 85.0, 33.0, dict(ha="center", va="center", color=INK2))):
        S.text_halo(axC, s0, u0, txt, zorder=14, **kw)
    sm.scalebar(352.0, -42.0, 50)
    lon_n, lat_n = D.BL.lonlat(np.array([18.0]), np.array([22.0]))
    sm.north(18.0, 22.0, (float(lon_n[0]), float(lat_n[0])), size_cm=0.5)
    axC.set_ylabel("across strike, u (km)")
    axC.tick_params(labelbottom=False)
    axC.yaxis.set_major_locator(S.plt.MultipleLocator(20))
    axC.xaxis.set_major_locator(S.plt.MultipleLocator(50))
    # depth colour bar (inside, lower right)
    cax = N.axes_cm(fig, xl + wS - 3.0, yC + 0.22, 2.4, 0.09)
    import matplotlib as mpl
    cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=mpl.colors.Normalize(zmin / 1000, zmax / 1000),
                                   orientation="horizontal", ticks=[-4.5, -3.5, -2.5])
    cb.outline.set_linewidth(0.4)
    cax.tick_params(length=1.8, pad=1, labelsize=FS["small"])
    cax.xaxis.set_ticks_position("top")
    S.text_halo(cax, -0.05, 0.5, "depth (km)", transform=cax.transAxes, ha="right", va="center")
    N.letter(axC, "c", dx=-1.0, dy=0.06)
    facts["c"] = dict(events=int(len(ev)), stations_X9=int(((stn.network == "X9") & stn.u.between(*UR)).sum()),
                      stations_Z5=int(((stn.network == "Z5") & stn.u.between(*UR)).sum()), beachballs=nbb,
                      stepovers={f"{r.s_break:g}": round(r.offset_km, 1) for r in bk.itertuples()})

    # ---------------- d: class map (5 km bins)
    yD = yC - 0.40 - hcls
    axD = N.axes_cm(fig, xl, yD, wS, hcls, sharex=axC)
    cm_ = D.class_maps(cfg)
    for r in cm_.itertuples():
        c = r.primary
        axD.add_patch(S.plt.Rectangle((r.bin_lo, 0), r.bin_hi - r.bin_lo, 1, facecolor=N.CLS_COL.get(c, "white"),
                                      edgecolor="white", lw=0.3))
    for b, (lo, hi, lab) in zp.items():
        axD.plot([lo, hi], [1.12, 1.12], color=N.CLS_COL[lab] if lab != "N" else INK2, lw=0.8, clip_on=False,
                 solid_capstyle="butt")
        S.text_halo(axD, 0.5 * (lo + hi), 1.25, ABBR[b], ha="center", va="bottom", fs=FS["small"], clip_on=False,
                    color=N.CLS_COL[lab] if lab != "N" else INK2, fontweight="bold")
    axD.set_ylim(0, 1)
    axD.set_yticks([])
    axD.tick_params(labelbottom=False, bottom=False)
    for sp in ("left", "right", "top", "bottom"):
        axD.spines[sp].set_visible(False)
    axD.text(-0.012, 0.5, "class", transform=axD.transAxes, ha="right", va="center", fontsize=FS["small"])
    N.letter(axD, "d", dx=-1.0, dy=-0.1)
    facts["d"] = cm_.primary.value_counts().to_dict()

    # ---------------- e: bathymetric profile
    yE = yD - gap - hprof
    axE = N.axes_cm(fig, xl, yE, wS, hprof, sharex=axC)
    gp = pd.read_csv(cfg.path("gmrt_profile"))
    ex = D.extents(cfg)
    for b, r in ex.iterrows():
        lab = zp[b][2]
        col = N.CLS_COL[lab] if lab != "N" else "#9fb8cc"
        axE.axvspan(r.s_lo, r.s_hi, color=col, alpha=0.16, lw=0, zorder=0)
        half = r.z_deepest_m + 0.5 * (min(r.z_sill_east_m, r.z_sill_west_m) - r.z_deepest_m)
        axE.plot([r.s_lo, r.s_hi], [half / 1000] * 2, color=col if lab != "N" else "#4f7894", lw=0.8, zorder=3)
        S.text_halo(axE, r.s_deepest, r.z_deepest_m / 1000 - 0.08, ABBR[b], ha="center", va="top", zorder=5,
                    color=N.CLS_COL[lab] if lab != "N" else INK2)
    axE.plot(gp.s, gp.z_band_med3km / 1000, color=INK, lw=0.8, zorder=4)
    for r in bk.itertuples():
        axE.axvline(r.s_break, color=INK2, lw=0.5, ls=(0, (2, 1.5)), zorder=1)
    axE.set_ylim(-5.2, -2.3)
    axE.set_ylabel("depth (km)")
    S.clean(axE, grid_axis="y")
    axE.tick_params(labelbottom=False)
    N.letter(axE, "e", dx=-1.0, dy=0.04)

    # ---------------- f: mechanisms against s
    yF = yE - gap - hmech
    axF = N.axes_cm(fig, xl, yF, wS, hmech, sharex=axC)
    mb = pd.read_csv(cfg.path("comcat_blanco"))
    for fro in N.FRO_ORDER:
        g = mb[mb.frohlich == fro]
        axF.scatter(g.s, g.mag, s=14, marker=N.FRO_MK[fro], c=N.FRO_COL[fro], edgecolors="white", linewidths=0.35,
                    zorder=4 if fro != "strike-slip" else 3)
    for b, (lo, hi, lab) in zp.items():
        if lab != "N":
            axF.axvspan(lo, hi, color=N.CLS_COL[lab], alpha=0.10, lw=0, zorder=0)
    axF.set_ylim(3.8, 6.6)
    axF.set_ylabel("magnitude")
    S.clean(axF, grid_axis="y")
    axF.tick_params(labelbottom=False)
    N.letter(axF, "f", dx=-1.0, dy=0.04)
    facts["f"] = dict(tensors=int(len(mb)), classes=mb.frohlich.value_counts().to_dict(),
                      years=f"{int(mb.year.min())}-{int(mb.year.max())}")

    # ---------------- g: counts per 5 km bin (label-free)
    yG = yF - gap - hcnt
    axG = N.axes_cm(fig, xl, yG, wS, hcnt, sharex=axC)
    cnt = pd.read_csv(cfg.path("counts_controls"))[["bin", "n_primary"]].rename(columns={"n_primary": "n"})
    cnt = cnt.merge(cm_[["bin", "bin_lo", "bin_hi", "centre", "primary"]], on="bin")
    for r in cnt.itertuples():
        c = r.primary
        axG.bar(r.centre, max(r.n, 0.8), width=(r.bin_hi - r.bin_lo) * 0.86, bottom=0.8,
                color=N.CLS_COL.get(c, "#cccccc"), lw=0, zorder=3)
    axG.set_yscale("log")
    axG.set_ylim(0.8, 2000)
    axG.axhline(30, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=4)
    S.text_halo(axG, -4.0, 30, "30", ha="left", va="center", zorder=5)
    axG.yaxis.set_major_formatter(S.plt.FuncFormatter(lambda v, p: f"{v:g}"))
    axG.set_yticks([1, 10, 100, 1000])
    axG.set_ylabel("events per\n5 km bin")
    axG.set_xlabel("distance along the transform from the Gorda Ridge, s (km)")
    S.clean(axG, grid_axis="y")
    axG.set_xlim(SR[1], SR[0])
    N.letter(axG, "g", dx=-1.0, dy=0.04)
    facts["g"] = dict(events=int(cnt.n.sum()), bins=int(len(cnt)), eligible=int((cnt.n >= 30).sum()))

    name = "fig1_blanco_geometry"
    size = N.save(fig, out, name)
    ns = {b: facts["b"][b] for b in facts["b"]}
    cap = (
        "Geometry of the Blanco transform and the pre-registered geometry classes. "
        "a, Offshore Cascadia plate boundaries (plate boundaries v2), the Blanco transform (vermillion) and the outline "
        f"of panel c; arrow: Pacific plate motion relative to the Juan de Fuca plate (NNR-MORVEL56, {facts['a']['pa_jf_rate_mm_yr']:.0f} mm yr⁻¹). "
        "b, Coding of the five named depressions in the counted sources (filled: pull-apart basin or intra-transform "
        "spreading centre on the basis of morphology or mechanisms; open: transform or neither); Journeau et al. (2026) "
        "is listed but not counted. A depression is releasing (R) when every counted source codes it so, excluded (X) "
        "when they disagree; every other stretch is non-releasing (N). "
        f"c, Strip map in the transform frame (west on the left): GMRT relief, the v2 trace with its step-overs of "
        f"{bk.offset_km.iloc[0]:.1f} km (Cascadia Depression) and {bk.offset_km.iloc[1]:.1f} km (near the Surveyor "
        f"Depression), MAPRIDGES v2602 strands (dashed), {facts['c']['events']:,} earthquakes of the primary set "
        f"(2012-09-01 to 2015-09-30, size by magnitude), X9 and Z5 ocean-bottom stations, and ComCat moment tensors "
        f"of M ≥ 5.5 at their ComCat epicentres ({nbb}), coloured by Frohlich class. "
        "d, Primary class map: 5-km bins with the basin zones (extent at half relief ± 2.5 km). "
        "e, Deepest bathymetry within the band along the trace (3-km running median); shading: basin extents at half "
        "relief; lines: half-relief levels. "
        f"f, ComCat moment tensors within 25 km of the trace ({facts['f']['tensors']}, {facts['f']['years']}) by "
        "Frohlich class. "
        f"g, Earthquakes of the primary set per 5-km bin ({facts['g']['events']:,} events); dashed: the eligibility "
        "threshold of 30 events. Classes, extents and bins were fixed before any swarm label was read (RULES.md, gate "
        f"commit {cfg['gate_rules_commit']}).")
    return [dict(name=name, size_mm=size, caption=cap, status="complete", panels=facts, kind="main", number="1",
                 title="Blanco geometry and the pre-registered classes",
                 inputs=["class_maps", "basin_extents", "gmrt_profile", "strands", "comcat_blanco", "events_geom",
                         "stations_near", "breaks", "plate_axes", "gmrt_tiles"])]
