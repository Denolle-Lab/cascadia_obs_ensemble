"""SP figure (RULES_SP section 7): figs/sp_blanco.png.

DRAFT/TEST RUN: region config not signed off (signed_off: null). PRIVATE input: the per-event table written by
sp_ref.py in the private folder (v6.3 epicentres and S-P depths from v6.3 picks); the figure stays in the private run
folder. Code only: no path, pick or count in this file; every path is an argument.

Panels: (a) map of the OBS used, their events (v6.3 epicentres) and the transform trace (PB2002 OTF steps), on the
merged solid surface; (b) along-transform section, depth below sea level: seafloor along the trace line, OBS sensors,
Lange bsl depths, S-P depths of A0, A1 and A3(2.25) (small dots: events; bars: per-OBS medians); (c) median g with
its 95 % interval (envelope of the three seeds) per arm, with the words.

Usage: python -I sp_figure.py <private events csv> <sp_measures.csv> <sp_words.csv> <stations csv> <PB2002 steps json>
       <surface module dir> <out png>
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BOX = (-130.9, -126.4, 42.75, 44.95)
KM = 111.2
COL = {"Lange": "#6b6b6b", "A0": "#111111", "A1": "#1f5fa8", "A3(2.25)": "#d9730d"}
ARM_ORDER = ["A0", "A1", "A1+u", "A1-u", "A2(2)", "A2(2.25)", "A2(2.5)", "A3(2)", "A3(2.25)", "A3(2.5)", "R1", "R2"]


def trace(pb_json):
    feats = json.load(open(pb_json))["features"]
    segs = []
    for ft in feats:
        c = np.asarray(ft["geometry"]["coordinates"], float)
        if ft["properties"]["STEPCLASS"] not in ("OTF", "OSR"):
            continue
        if ((c[:, 0] > BOX[0]) & (c[:, 0] < BOX[1]) & (c[:, 1] > BOX[2]) & (c[:, 1] < BOX[3])).all():
            segs.append((ft["properties"]["STEPCLASS"], c))
    return segs


def frame(segs):
    """Straight line through the OTF steps (principal axis), from its NW end; returns a projector."""
    p = np.vstack([c for k, c in segs if k == "OTF"])
    lat0 = np.radians(p[:, 1].mean())
    xy = np.c_[p[:, 0] * KM * np.cos(lat0), p[:, 1] * KM]
    c0 = xy.mean(0)
    u = np.linalg.svd(xy - c0)[2][0]
    if u[0] < 0:            # along = from the NW (west) end toward the SE (east)
        u = -u
    s = (xy - c0) @ u
    s0 = s.min()

    def proj(lon, lat):
        q = np.c_[np.asarray(lon) * KM * np.cos(lat0), np.asarray(lat) * KM] - c0
        return q @ u - s0, q @ np.array([-u[1], u[0]])

    def back(a):
        q = c0 + np.outer(np.asarray(a) + s0, u)
        return q[:, 0] / (KM * np.cos(lat0)), q[:, 1] / KM
    return proj, back, s.max() - s0


def main(ev_csv, meas_csv, words_csv, st_csv, pb_json, surf_dir, out_png):
    sys.path.insert(0, surf_dir)
    import b4_surface as SURF
    E = pd.read_csv(ev_csv)
    Ms = pd.read_csv(meas_csv, comment="#")
    W = pd.read_csv(words_csv, comment="#")
    st = pd.read_csv(st_csv).set_index("sta")
    segs = trace(pb_json)
    proj, back, L = frame(segs)
    obs = sorted(E.obs.unique(), key=lambda o: proj([st.loc[o, "lon"]], [st.loc[o, "lat"]])[0][0])
    cmap = plt.get_cmap("tab10")
    ocol = {o: cmap(i % 10) for i, o in enumerate(obs)}

    fig = plt.figure(figsize=(14.0, 10.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.0, 0.95], hspace=0.30, wspace=0.55)
    axm, axc, axs = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    # (a) map
    lon = np.linspace(BOX[0], BOX[1], 361)
    lat = np.linspace(BOX[2], BOX[3], 177)
    LO, LA = np.meshgrid(lon, lat)
    Z = SURF.surface_m(LO.ravel(), LA.ravel()).reshape(LO.shape) / 1000.0
    im = axm.pcolormesh(LO, LA, Z, cmap="Blues_r", vmin=-5.0, vmax=-1.5, shading="auto", rasterized=True)
    cs = axm.contour(LO, LA, Z, levels=[-4.5, -4.0, -3.5, -3.0, -2.5, -2.0], colors="w", linewidths=0.3, alpha=0.6)
    cb = fig.colorbar(im, ax=axm, shrink=0.75, pad=0.01)
    cb.set_label("seafloor elevation (km)", fontsize=8)
    _ = cs
    for k, c in segs:
        axm.plot(c[:, 0], c[:, 1], color="#c0392b" if k == "OTF" else "#8e44ad", lw=1.6, zorder=3)
    for o in obs:
        g = E[E.obs == o]
        axm.scatter(st.loc[o, "lon"], st.loc[o, "lat"], marker="v", s=80, facecolor="none", edgecolor="k", lw=1.0,
                    zorder=5)
        axm.scatter(g.v_lon, g.v_lat, s=5, color=ocol[o], lw=0, alpha=0.9, zorder=6)
        axm.annotate(o.split(".")[0], (st.loc[o, "lon"], st.loc[o, "lat"]), xytext=(4, 5), textcoords="offset points",
                     fontsize=8, weight="bold")
    axm.set_xlim(BOX[0], BOX[1])
    axm.set_ylim(BOX[2], BOX[3])
    axm.set_aspect(1.0 / np.cos(np.radians(43.8)))
    axm.set_xticks(np.arange(-130.5, -126.4, 1.0))
    axm.set_xlabel("longitude")
    axm.set_ylabel("latitude")
    axm.set_title(f"(a) OBS used (triangles) and their {len(E)} events (v6.3 epicentres, within 5 km);\n"
                  "red: Blanco transform, purple: ridge (PB2002 steps, simplified)", fontsize=9)

    # (c) median g per arm
    V = Ms[Ms.variant.str.startswith("verdict")].set_index("arm")
    NF = Ms[Ms.variant.str.startswith("without")].set_index("arm")
    arms = [a for a in ARM_ORDER if a in V.index]
    y = np.arange(len(arms))[::-1]
    a0 = float(V.loc["A0", "median_g_km"])
    axc.axvspan(-1, 1, color="#d9f2d9", zorder=0, label="|g| <= 1 km")
    axc.axvline(0, color="k", lw=0.8)
    for xv in (-abs(a0) / 2, abs(a0) / 2):
        axc.axvline(xv, color="#888", lw=0.8, ls="--")
    wd = W.set_index("arm")
    for yi, a in zip(y, arms):
        r = V.loc[a]
        role = r.role
        c = "#111" if a == "A0" else ("#1f5fa8" if role == "verdict" else "#999")
        axc.errorbar(r.median_g_km, yi, xerr=[[r.median_g_km - r.lo_min], [r.hi_max - r.median_g_km]], fmt="o",
                     color=c, ms=6, capsize=3, lw=1.4)
        if a in NF.index and np.isfinite(NF.loc[a, "median_g_km"]):
            axc.plot(NF.loc[a, "median_g_km"], yi - 0.28, marker="|", color=c, ms=7, mew=1.2)
        w = wd.loc[a, "word"] if a in wd.index else ""
        axc.text(1.02, yi, f"{w}  (n {int(r.n_events)}, {int(r.n_obs)} OBS)", transform=axc.get_yaxis_transform(),
                 va="center", fontsize=7.5, color=c)
    axc.set_yticks(y)
    short = {"raw": "raw", "delay removed": "delays out", "tP = tSP / F (Fig. 10)": "tP = tSP/F",
             "delay + reading uncertainty removed": "delays + u out", "delay - reading uncertainty removed": "delays - u out"}
    cshort = lambda c: (c.replace("Kuna, crustal Vp/Vs", "Kuna r").replace("Kuna as S3", "Kuna")
                        .replace("Ren (Lange's own column)", "Ren").replace("Kuna P column only", "Kuna P"))
    axc.set_yticklabels([f"{a}  ({cshort(V.loc[a, 'column'])}, {short.get(V.loc[a, 'time'], V.loc[a, 'time'])})"
                         for a in arms], fontsize=7.5)
    axc.set_xlabel("g = z Lange (bsl) - z S-P (km); median and 95 % interval (3 seeds)")
    axc.set_title("(c) gap per arm. Dashed: half of |A0| (narrows). Tick below: without Lange 3.0 km pairs", fontsize=9)
    axc.grid(axis="x", alpha=0.3)

    # (b) along-transform section
    s_line = np.linspace(0, L, 801)
    lo_l, la_l = back(s_line)
    sf = SURF.surface_m(lo_l, la_l) / 1000.0
    axs.plot(s_line, -sf, color="#9ecae1", lw=1.0, ls="--", label="seafloor along the straight PB2002 line")
    ev_s, ev_n = proj(E.v_lon.values, E.v_lat.values)
    sfe = -SURF.surface_m(E.v_lon.values, E.v_lat.values) / 1000.0
    axs.scatter(ev_s, sfe, s=6, color="#08519c", alpha=0.8, lw=0, label="seafloor at the v6.3 epicentres")
    for o in obs:
        so, _ = proj([st.loc[o, "lon"]], [st.loc[o, "lat"]])
        axs.scatter(so, st.loc[o, "z_sensor_km_bsl"], marker="v", s=80, color=ocol[o], edgecolor="k", lw=0.8, zorder=6)
        axs.annotate(o.split(".")[0], (so[0], st.loc[o, "z_sensor_km_bsl"]), xytext=(0, 9), textcoords="offset points",
                     ha="center", fontsize=8, weight="bold")
    series = [("Lange", "zL_bsl", -2.4, "o"), ("A0", "A0_z_bsl", -0.8, "s"), ("A1", "A1_z_bsl", 0.8, "D"),
              ("A3(2.25)", "A3(2.25)_z_bsl", 2.4, "^")]
    for lab, colz, dx, mk in series:
        if colz not in E.columns:
            continue
        z = E[colz].values
        ok = np.isfinite(z)
        axs.scatter(ev_s[ok] + dx, z[ok], s=6, color=COL[lab], alpha=0.45, lw=0, marker=mk)
        first = True
        for o in obs:
            k = ok & (E.obs.values == o)
            if lab == "Lange":     # Lange medians over the A0-unambiguous events of the OBS, as the other series
                k = k & np.isfinite(E["A0_z_bsl"].values)
            if not k.any():
                continue
            so = np.median(ev_s[k])
            axs.plot([so + dx - 1.6, so + dx + 1.6], [np.median(z[k])] * 2, color=COL[lab], lw=3.2,
                     label=(f"{lab} (dots: events; bar: per-OBS median)" if first else None), solid_capstyle="butt")
            first = False
    lines = ["unambiguous events", "OBS   set  A0  A1 A3(2.25)"]
    for o in obs:            # events with one root per arm, out of the OBS's events in the set
        k = E.obs.values == o
        n = [int(np.isfinite(E.loc[k, c]).sum()) if c in E.columns else -1
             for c in ("A0_z_bsl", "A1_z_bsl", "A3(2.25)_z_bsl")]
        lines.append(f"{o.split('.')[0]:<5}{int(k.sum()):>4}{n[0]:>4}{n[1]:>4}{n[2]:>5}")
    axs.text(0.995, 0.02, "\n".join(lines), transform=axs.transAxes, ha="right", va="bottom", fontsize=7,
             multialignment="left",
             family="monospace", bbox=dict(facecolor="white", edgecolor="#999", alpha=0.95))
    axs.set_xlim(-5, L + 5)
    axs.set_ylim(22, 0)
    axs.set_xlabel("distance along the Blanco transform from its NW end (km; straight line through the PB2002 steps); "
                   "series offset by +-0.8 / 2.4 km for legibility")
    axs.set_ylabel("depth below sea level (km)")
    axs.grid(alpha=0.3)
    axs.legend(fontsize=7.5, loc="lower left", ncol=3, framealpha=0.9)
    axs.set_title("(b) along-transform section: Lange 2026 bsl, near-OBS S-P depths of A0 (Kuna, raw), A1 (Kuna, "
                  "Lange delays removed), A3(2.25) (Vp/Vs 2.25, delays removed); unambiguous events only", fontsize=9)
    fig.suptitle("DRAFT/TEST RUN (region config not signed off). Near-OBS S-P against Lange 2026 at Blanco, RULES_SP "
                 "with DEV-SP-001. PRIVATE (v6.3 picks and epicentres).", fontsize=10, color="#a00")
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main(*sys.argv[1:8])
