"""D-B119 (3) step 3: scoping figures (allowed content only).

fig_map: epicentres by tier with the frozen geometry (fault traces, deformation front, slab contours, anomalies, zones,
stations). fig_coverage: counts per year and zone; nearest-station and nearest-S-pick distances; sig_z; v4 -> v6.1
depth shifts (location quality only; no absolute depths, no interface-relative depths).

Run: python -I alvin_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt         # noqa: E402
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

import alvin_common as A                # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7})
TIER_C = {"A": "#1b4f9c", "B": "#1b4f9c", "C": "#e08a00", "D": "#9a9a9a"}
ZONE_C = {"S": "#c0392b", "N": "#6c3483", "W": "#117a65"}


def circle(lon, lat, r_km, n=180):
    a = np.linspace(0, 2 * np.pi, n)
    return lon + r_km * np.sin(a) / (A.KM * np.cos(np.radians(lat))), lat + r_km * np.cos(a) / A.KM


def relief(region):
    import pygmt
    g = pygmt.datasets.load_earth_relief(resolution="15s", region=region, registration="pixel")
    return g.lon.values, g.lat.values, g.values


def fig_map(c, g, st):
    lon0, lon1, lat0, lat1 = -125.75, -123.8, 43.95, 45.05
    fig, ax = plt.subplots(figsize=(7.2, 4.9), dpi=170)
    try:
        x, y, z = relief([lon0, lon1, lat0, lat1])
        ls = matplotlib.colors.LightSource(azdeg=315, altdeg=45)
        sh = ls.hillshade(z, vert_exag=0.02, dx=x[1] - x[0], dy=y[1] - y[0])
        ax.imshow(np.where(z < 0, 0.55 + 0.35 * sh, 0.85 + 0.12 * sh), cmap="gray", vmin=0, vmax=1,
                  extent=[x[0], x[-1], y[0], y[-1]], origin="lower", aspect="auto", zorder=0)
        ax.contour(x, y, z, levels=[0], colors="k", linewidths=0.6, zorder=1)
        ax.contour(x, y, z, levels=[-200], colors="#5d6d7e", linewidths=0.4, linestyles=":", zorder=1)
        relief_src = "GMT earth_relief 15 s (SRTM15+)"
    except Exception as e:                                   # map still renders without relief
        relief_src = f"none ({type(e).__name__})"
    # slab contours: Slab2 (solid) and McCrory 2012 (dashed)
    s = pd.read_csv(A.SLAB2, header=None, names=["lon", "lat", "z"])
    s["lon"] = np.where(s.lon > 180, s.lon - 360, s.lon)
    s = s[s.lon.between(lon0 - 0.5, lon1 + 0.5) & s.lat.between(lat0 - 0.5, lat1 + 0.5)]
    pv = s.pivot_table(index="lat", columns="lon", values="z")
    cs = ax.contour(pv.columns.values, pv.index.values, -pv.values, levels=[10, 15, 20, 25, 30, 40], colors="#2e86c1",
                    linewidths=0.7, zorder=2)
    ax.clabel(cs, fmt="%d km", fontsize=6, inline=True)
    mfn = A.mccrory_fn()
    gx, gy = np.meshgrid(np.arange(lon0 - 0.3, lon1 + 0.3, 0.02), np.arange(lat0 - 0.3, lat1 + 0.3, 0.02))
    gz = mfn(gx.ravel(), gy.ravel()).reshape(gx.shape)
    ax.contour(gx, gy, gz, levels=[10, 15, 20, 25, 30, 40], colors="#2e86c1", linewidths=0.6, linestyles="--",
               zorder=2)
    # deformation front
    for ln in g["deformation_front_watt2026"]:
        a = np.array(ln)
        ax.plot(a[:, 0], a[:, 1], color="k", lw=1.3, zorder=3)
    sub = np.array(g["pb2002_subduction"])
    ax.plot(sub[:, 0], sub[:, 1], color="k", lw=0.8, ls=(0, (4, 3)), zorder=3)
    for f in g["faults_other_qfaults"]:
        for ln in f["lines"]:
            a = np.array(ln)
            ax.plot(a[:, 0], a[:, 1], color="#6e2c00", lw=0.4, alpha=0.7, zorder=3)
    for fid, f in g["faults"].items():
        for ln in f["lines"]:
            a = np.array(ln)
            ax.plot(a[:, 0], a[:, 1], color="#d35400" if fid == "797" else "#a04000", lw=2.2 if fid == "797" else 1.3,
                    zorder=5)
    # epicentres by tier (D first so A-B sit on top)
    for t, ms in (("D", 2.0), ("C", 3.0), ("B", 6.0), ("A", 6.0)):
        d = c[c.tier == t]
        ax.scatter(d.lon, d.lat, s=ms, c=TIER_C[t], lw=0, alpha=0.85, zorder=6,
                   label=f"v6.1 tier {t} ({len(d)})" if t != "A" or len(d) else None)
    # anomalies
    for an in g["anomalies"]:
        if an["r_km"] > 0:
            xx, yy = circle(an["lon"], an["lat"], an["r_km"])
            ax.plot(xx, yy, color="#7d3c98" if an["key"].startswith("M") else "#1e8449",
                    lw=1.6 if an["primary"] else 1.0, zorder=7)
            if an["primary"]:
                xx, yy = circle(an["lon"], an["lat"], an["r_km"] + an["unc_km"])
                ax.plot(xx, yy, color="#7d3c98", lw=0.7, ls=":", zorder=7)
            ax.text(an["lon"], an["lat"] + (an["r_km"] + 1.2) / A.KM, an["key"], ha="center", va="bottom",
                    fontsize=6.5, color="#4a235a" if an["key"].startswith("M") else "#145a32", zorder=8)
        else:
            ax.plot(an["lon"], an["lat"], marker="*", ms=9, mfc="none", mec="#4a235a", zorder=8)
            ax.text(an["lon"] + 0.02, an["lat"] - 0.03, "Moho apex", fontsize=6, color="#4a235a", zorder=8)
    e = g["g2"]
    ax.add_patch(Ellipse((e["lon"], e["lat"]), 2 * e["b_km"] / (A.KM * np.cos(np.radians(e["lat"]))),
                         2 * e["a_km"] / A.KM, fill=False, ec="#7d3c98", lw=0.8, ls="--", zorder=7))
    ax.text(e["lon"] + 0.06, e["lat"] + 0.1, "G2", fontsize=6.5, color="#4a235a")
    # zones
    for k, zz in A.ZONES.items():
        xx, yy = circle(zz["lon"], zz["lat"], zz["r_km"])
        ax.plot(xx, yy, color=ZONE_C[k], lw=1.1, ls="-.", zorder=8)
        off = {"S": (0.17, -0.13), "N": (0.17, 0.1), "W": (-0.02, 0.13)}[k]
        ax.text(zz["lon"] + off[0], zz["lat"] + off[1], k, color=ZONE_C[k], fontsize=10, weight="bold", zorder=9)
    se = g["alvin_canyon"]["se_tip"]
    xx, yy = circle(se[0], se[1], A.TIP_R_KM)
    ax.plot(xx, yy, color="#d35400", lw=0.8, ls=(0, (1, 1.5)), zorder=8)
    # stations ever operating 2010-2016 in the map
    s2 = st[(st.s1 >= A.W0) & (st.s0 < A.W1) & st.lon.between(lon0, lon1) & st.lat.between(lat0, lat1)]
    s2 = s2.drop_duplicates("station")
    ob = s2[s2.obs]
    ax.scatter(ob.lon, ob.lat, marker="v", s=22, c="w", edgecolors="k", lw=0.7, zorder=10, label="OBS (any year)")
    la = s2[~s2.obs]
    ax.scatter(la.lon, la.lat, marker="^", s=20, c="#555", edgecolors="k", lw=0.5, zorder=10, label="land station")
    for _, r in ob.iterrows():
        if r.station.startswith("J25") or r.station in ("HYS11", "HYSB1", "M08A", "FC03D"):
            ax.text(r.lon + 0.015, r.lat - 0.035, r.station, fontsize=5.5, zorder=11)
    # ComCat M>=3 (all years) and the 2004 events
    cc = pd.read_csv(A.COMCAT)
    cc = cc[(cc.mag >= 3.0) & cc.longitude.between(lon0, lon1) & cc.latitude.between(lat0, lat1)]
    ax.scatter(cc.longitude, cc.latitude, marker="*", s=40, c="#f4d03f", edgecolors="k", lw=0.5, zorder=11,
               label=f"ComCat M>=3, 1970-2026 ({len(cc)})")
    ax.text(-125.0, 44.56, "Alvin Canyon fault", fontsize=6.5, ha="center", rotation=-17, color="#873600", zorder=12)
    ax.text(-125.05, 44.70, "Daisy Bank fault", fontsize=6.5, ha="center", rotation=-17, color="#6e2c00", zorder=12)
    ax.text(-125.13, 44.545, "HYS (OOI)", fontsize=5.5, zorder=12)
    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect(1 / np.cos(np.radians(44.5)))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    h, lab = ax.get_legend_handles_labels()
    extra = [plt.Line2D([], [], color="#d35400", lw=2.2), plt.Line2D([], [], color="#a04000", lw=1.3),
             plt.Line2D([], [], color="k", lw=1.3), plt.Line2D([], [], color="k", lw=0.8, ls=(0, (4, 3))),
             plt.Line2D([], [], color="#2e86c1", lw=0.7), plt.Line2D([], [], color="#2e86c1", lw=0.6, ls="--"),
             plt.Line2D([], [], color="#7d3c98", lw=1.6), plt.Line2D([], [], color="#1e8449", lw=1.0),
             plt.Line2D([], [], color="k", lw=1.1, ls="-.")]
    elab = ["Alvin Canyon fault (Qfault 797)", "Daisy Bank / Heceta Bank (Qfault)", "deformation front (Watt 2026)",
            "PB2002 subduction trace", "Slab2 depth (km)", "McCrory 2012 depth", "magnetic anomalies (Trehu 2012)",
            "buried seamounts (Carbotte 2024)", "study zones S, N, W (r = 12 km)"]
    ax.legend(h + extra, lab + elab, loc="lower left", fontsize=5.6, framealpha=0.9, ncol=2)
    ax.set_title("v6.1 epicentres 2010-2016 by tier with the frozen external geometry")
    fig.tight_layout()
    fig.savefig(A.BIG / "fig_map.png")
    fig.savefig(A.BIG / "fig_map.jpg", pil_kwargs={"quality": 88})
    plt.close(fig)
    return relief_src


def fig_coverage(z):
    zz = z[z.zone != ""]
    fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.6), dpi=160)
    ax = axs[0, 0]
    yrs = np.arange(2010, 2017)
    w = 0.27
    for i, k in enumerate("SNW"):
        n = zz[zz.zone == k].year.value_counts().reindex(yrs, fill_value=0)
        ax.bar(yrs + (i - 1) * w, n.values, width=w, color=ZONE_C[k], label=k)
    ax.axvspan(2011.5, 2015.6, color="#d5dbdb", alpha=0.5, zorder=0, lw=0)
    ax.text(2013.5, ax.get_ylim()[1] * 0.92, "Cascadia Initiative OBS", ha="center", fontsize=6)
    ax.set_title("Events per calendar year")
    ax.legend()
    ax = axs[0, 1]
    bins = np.arange(0, 80, 4)
    for k in "SNW":
        ax.hist(zz[zz.zone == k].near_any_km, bins=bins, histtype="step", color=ZONE_C[k], lw=1.3, label=k)
    ax.set_title("Nearest operating station (km)")
    ax = axs[0, 2]
    for k in "SNW":
        ax.hist(zz[zz.zone == k].nearest_S_km.dropna(), bins=np.arange(0, 130, 5), histtype="step", color=ZONE_C[k],
                lw=1.3, label=k)
    ax.set_title("Nearest S-pick station (km)")
    ax = axs[1, 0]
    for k in "SNW":
        ax.hist(zz[zz.zone == k].sig_z.clip(upper=25), bins=np.arange(0, 26, 1), histtype="step", color=ZONE_C[k],
                lw=1.3, label=k)
    ax.axvline(2, color="k", lw=0.6, ls=":")
    ax.set_title("Depth std. error sig_z (km)")
    ax = axs[1, 1]
    for k in "SNW":
        ax.hist(zz[zz.zone == k].shift_z_km.clip(-20, 20), bins=np.arange(-20, 21, 1.5), histtype="step",
                color=ZONE_C[k], lw=1.3, label=k)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_title("Depth change v4 to v6.1 (km, + deeper)")
    ax = axs[1, 2]
    for k in "SNW":
        d = zz[zz.zone == k].M.dropna().sort_values()
        ax.step(d.values, np.arange(len(d), 0, -1), where="post", color=ZONE_C[k], lw=1.3, label=k)
    ax.set_yscale("log")
    ax.set_title("Events with magnitude >= M")
    ax.set_xlabel("M (v6.1)")
    for a in axs.flat:
        a.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(A.BIG / "fig_coverage.jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


def main():
    g = A.geometry()
    c = A.catalog_box()
    z = pd.read_csv(A.BIG / "alvin_zone_events.csv.gz")
    st = A.stations()
    src = fig_map(c, g, st)
    fig_coverage(z)
    A.log("figures written; relief:", src)


if __name__ == "__main__":
    main()
