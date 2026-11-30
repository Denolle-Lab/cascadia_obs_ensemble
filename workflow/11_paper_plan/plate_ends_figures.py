"""Plate ends scoping (D-B119 study 1): figures. Epicentres, stations, boundaries, isochrons, coverage in time and
location quality. No figure shows a depth of a northern event (depth uncertainty sig_z is shown, not depth).

Usage: python -I plate_ends_figures.py   (after plate_ends_inventory.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plate_ends_common as C     # noqa: E402
import ngeo_gorda_common as G     # noqa: E402
import q2_common as Q             # noqa: E402

P = C.P
FIG = C.OUT / "figures"
OK = {"blue": "#0072B2", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "verm": "#D55E00", "purple": "#CC79A7", "black": "#000000", "grey": "#999999"}
UNIT_COL = {"N-JP": OK["blue"], "N-EXP": OK["purple"], "N-EN": OK["verm"], "N-JR": OK["orange"],
            "N-EXR": OK["green"], "N-SOV": OK["sky"], "S-GP": OK["blue"], "S-MFZ": OK["sky"], "S-GR": OK["orange"],
            "S-MTJ": OK["purple"], "C-JP": OK["green"]}
PERIOD_COL = {"7A 2010-11": "#7f7f7f", "CI Y1 2011-12": OK["blue"], "CI Y2 2012-13": OK["green"],
              "CI Y3 2013-14": OK["orange"], "CI Y4 2014-15": OK["purple"]}
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "font.family": "DejaVu Sans",
                     "legend.fontsize": 6.2, "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 170,
                     "figure.dpi": 170})
EXTENT = {"north": (-131.3, -125.0, 46.0, 50.9), "south": (-128.4, -123.6, 39.8, 43.3)}


def coast(ax):
    f = Q.BIG / "coast_i.txt"
    seg = []
    for ln in f.read_text().splitlines():
        if ln.startswith(">"):
            if len(seg) > 1:
                a = np.array(seg)
                ax.plot(a[:, 0], a[:, 1], color="0.3", lw=0.5, zorder=3)
            seg = []
        else:
            seg.append([float(v) for v in ln.split()[:2]])


def isochrons(ax, ext):
    import xarray as xr
    ds = xr.open_dataset(C.AGE)
    lo0, lo1, la0, la1 = ext
    sub = ds.z.sel(lon=slice(lo0 - 0.2, lo1 + 0.2), lat=slice(la0 - 0.2, la1 + 0.2))
    lv = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30]
    cs = ax.contour(sub.lon, sub.lat, sub.values, levels=lv, colors="0.55", linewidths=0.45, linestyles="--",
                    zorder=1)
    ax.clabel(cs, fmt="%d", fontsize=5.5, inline=True, inline_spacing=1)


def boundaries(ax):
    d = C.boundaries()
    for f in d["features"]:
        p, g = f["properties"], f["geometry"]
        typ = str(p.get("type", ""))
        if g["type"] == "Polygon":
            a = np.array(g["coordinates"][0])
            ax.fill(a[:, 0], a[:, 1], color=OK["yellow"], alpha=0.25, lw=0.4, ec="0.5", zorder=1)
            continue
        if g["type"] != "LineString":
            continue
        a = np.array(g["coordinates"])
        if "alternative" in typ or "strand" in typ or "bathymetric" in typ:
            continue
        if typ.startswith("spreading ridge") or ("length_km" in p and "offset_sign" in p and "east" in p["offset_sign"]):
            ax.plot(a[:, 0], a[:, 1], color="k", lw=1.3, zorder=4)
        elif typ.startswith("transform") or "north" in str(p.get("offset_sign", "")):
            ax.plot(a[:, 0], a[:, 1], color="k", lw=0.9, zorder=4)
        elif typ in ("step-over", "bend"):
            ax.plot(a[:, 0], a[:, 1], color="k", lw=0.6, zorder=4)
    pts, sub, tj = P.pb2002("v2")
    ax.plot(sub[:, 0], sub[:, 1], color="k", lw=0.8, ls=(0, (4, 1.5)), zorder=4)
    # Nootka fault zone: schematic NE-SW line (approximate; drawn for orientation only, not used to count)
    ax.plot([-128.75, -127.05], [48.95, 49.62], color=OK["purple"], lw=0.8, ls=":", zorder=4)
    ax.text(-128.35, 49.33, "NFZ (approx.)", color=OK["purple"], fontsize=5.5, rotation=33, zorder=6)


def setup(ax, end, title):
    ext = EXTENT[end]
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect(1 / np.cos(np.radians((ext[2] + ext[3]) / 2)))
    ax.set_title(title, loc="left")
    isochrons(ax, ext)
    boundaries(ax)
    coast(ax)
    # 100 km scale bar
    lat0 = ext[2] + 0.25
    dlon = 100 / (P.KM * np.cos(np.radians(lat0)))
    ax.plot([ext[0] + 0.2, ext[0] + 0.2 + dlon], [lat0, lat0], color="k", lw=1.5, zorder=7)
    ax.text(ext[0] + 0.2 + dlon / 2, lat0 + 0.07, "100 km", ha="center", fontsize=6, zorder=7)
    ax.tick_params(length=2)


def stations_on(ax, st, picked, end):
    ext = EXTENT[end]
    s = st[(st.lon > ext[0] - 0.5) & (st.lon < ext[1] + 0.5) & (st.lat > ext[2] - 0.5) & (st.lat < ext[3] + 0.5)]
    s = s[pd.to_datetime(s.start) < "2017-01-01"]
    s = s[pd.to_datetime(s.end.fillna("2030-01-01")) > "2010-01-01"]
    used = s.code.isin(picked)
    obs = s.elev < 0
    period = []
    for r in s.itertuples():
        y = pd.Timestamp(r.start)
        if r.network == "NV":
            period.append("NEPTUNE")
        elif r.network == "7A" and y.year == 2010:
            period.append("7A 2010-11")
        elif r.elev < 0 and r.network in ("7D", "X9", "Z5", "OO", "XQ"):
            k = (y - pd.Timestamp("2011-07-01")).days // 365
            period.append(["CI Y1 2011-12", "CI Y2 2012-13", "CI Y3 2013-14", "CI Y4 2014-15"][min(max(k, 0), 3)])
        elif r.elev < 0:
            period.append("other OBS")
        else:
            period.append("land")
    s = s.assign(period=period, used=used.values)
    mk = {"7A 2010-11": ("s", 11), "CI Y1 2011-12": ("^", 22), "CI Y2 2012-13": ("^", 22),
          "CI Y3 2013-14": ("v", 13), "CI Y4 2014-15": ("v", 13)}
    for per, col in PERIOD_COL.items():
        k = s[(s.period == per) & s.used]
        if len(k):
            ax.scatter(k.lon, k.lat, marker=mk[per][0], s=mk[per][1], facecolor=col, edgecolor="k", lw=0.3,
                       zorder=8, label=f"OBS {per} (used, {len(k)})")
    k = s[(s.period == "NEPTUNE") & s.used]
    ax.scatter(k.lon, k.lat, marker="*", s=40, facecolor=OK["yellow"], edgecolor="k", lw=0.4, zorder=9,
               label=f"NEPTUNE NV (used, {len(k)})")
    k = s[(s.period == "other OBS") & s.used]
    if len(k):
        ax.scatter(k.lon, k.lat, marker="^", s=12, facecolor="w", edgecolor="k", lw=0.4, zorder=8,
                   label=f"other OBS (used, {len(k)})")
    k = s[(s.period == "land") & s.used]
    ax.scatter(k.lon, k.lat, marker="v", s=7, facecolor="0.4", edgecolor="none", zorder=8,
               label=f"land (used, {len(k)})")
    k = s[~s.used & obs]
    if len(k):
        ax.scatter(k.lon, k.lat, marker="^", s=12, facecolor="none", edgecolor="0.4", lw=0.4, zorder=8,
                   label=f"OBS without v6.1 picks ({len(k)})")
    return s


def fig_maps(ev, st, picked, ext_cats):
    for end in ("north", "south"):
        ext = EXTENT[end]
        w = (ext[1] - ext[0]) * np.cos(np.radians((ext[2] + ext[3]) / 2))
        h = ext[3] - ext[2]
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 7.2 * h / (2 * w) + 1.4), constrained_layout=True)
        ax = axs[0]
        setup(ax, end, f"({'a' if end == 'north' else 'c'}) v6.1 epicentres and stations, {end} end")
        e = ev[(ev.lon > ext[0]) & (ev.lon < ext[1]) & (ev.lat > ext[2]) & (ev.lat < ext[3])]
        cd = e[~e.tier.isin(["A", "B"])]
        ax.scatter(cd.lon, cd.lat, s=0.6, c="0.72", lw=0, rasterized=True, zorder=2,
                   label=f"v6.1 tier C-D ({len(cd):,} in map)")
        for u, col in UNIT_COL.items():
            k = e[(e.unit == u) & e.tier.isin(["A", "B"])]
            if len(k):
                ax.scatter(k.lon, k.lat, s=2.5, c=col, lw=0, rasterized=True, zorder=5,
                           label=f"{u} tier A-B ({len(k):,})")
        stations_on(ax, st, picked, end)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, markerscale=1.4, frameon=False,
                  handletextpad=0.3, borderpad=0.3, labelspacing=0.25, columnspacing=0.8)
        ax = axs[1]
        setup(ax, end, f"({'b' if end == 'north' else 'd'}) other catalogs, {end} end")
        for name, col, s_ in ext_cats[end]:
            d = name[1]
            d = d[(d.lon > ext[0]) & (d.lon < ext[1]) & (d.lat > ext[2]) & (d.lat < ext[3])]
            ax.scatter(d.lon, d.lat, s=s_, c=col, lw=0, rasterized=True, zorder=5, alpha=0.6 if s_ < 1 else 0.9,
                       label=f"{name[0]} ({len(d):,} in map)")
        if end == "north":
            ax.scatter([-129.098691], [47.94956], marker="*", s=60, facecolor=OK["yellow"], edgecolor="k", lw=0.5,
                       zorder=9, label="KEMF (single-station catalog)")
        hf = pd.read_csv(C.WORK / "heat_flow_boxes.csv")
        hf = hf[(hf.lon > ext[0]) & (hf.lon < ext[1]) & (hf.lat > ext[2]) & (hf.lat < ext[3])]
        ax.scatter(hf.lon, hf.lat, marker="+", s=7, c="0.25", lw=0.4, zorder=6, alpha=0.7,
                   label=f"heat-flow sites GHFDB ({len(hf):,} in map)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, markerscale=2, frameon=False,
                  handletextpad=0.3, borderpad=0.3, labelspacing=0.25, columnspacing=0.8)
        fig.savefig(FIG / f"map_{end}.png", bbox_inches="tight")
        plt.close(fig)


def fig_timeline(ev, picks):
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.6), constrained_layout=True, height_ratios=[1.25, 1])
    ax = axs[0]
    bars = [
        ("v6.1 (this catalog)", [("2010-01-01", "2017-01-01")], OK["blue"]),
        ("CI OBS near the north end (7D J-line, M01-M03, J73)", [("2011-10-18", "2012-08-07"),
                                                                 ("2013-08-03", "2014-07-07")], OK["sky"]),
        ("CI OBS near the Gorda end (7D/X9/Z5/OO)", [("2012-09-01", "2015-10-15")], OK["sky"]),
        ("7A W01-W10 off Vancouver Is.", [("2010-07-13", "2011-06-28")], "0.5"),
        ("NEPTUNE KEMF/NCHR picks in v6.1", [(picks.loc[picks.station.isin(["KEMF.NV", "NCHR.NV"]),
                                                        "pick_datetime"].min()[:10],
                                              picks.loc[picks.station.isin(["KEMF.NV", "NCHR.NV"]),
                                                        "pick_datetime"].max()[:10])], OK["yellow"]),
        ("Krauss v1 (1995, 2003-06, 2016-21)", [("1995-06-10", "1995-08-31"), ("2003-08-01", "2006-10-31"),
                                                 ("2016-07-01", "2021-02-28")], OK["orange"]),
        ("Krauss v2 (NV, 2016-23)", [("2016-07-01", "2023-12-31")], OK["orange"]),
        ("KEMF single station (Krauss 2025)", [("2011-09-26", "2012-06-01"), ("2013-06-30", "2017-05-31")],
         OK["orange"]),
        ("Niksejel & Zhang 2026 (OBS, all Cascadia)", [("2010-10-04", "2015-10-09")], OK["green"]),
        ("NRCan bulletin (north)", [("1985-01-01", "2026-11-30")], OK["purple"]),
        ("ISC Bulletin / GCMT / ComCat", [("1976-01-01", "2026-11-30")], "0.6"),
    ]
    for i, (lab, spans, col) in enumerate(bars[::-1]):
        for a, b in spans:
            t0, t1 = pd.Timestamp(a), pd.Timestamp(b)
            ax.barh(i, (t1 - t0).days, left=t0, height=0.6, color=col, edgecolor="k", lw=0.3)
        ax.text(pd.Timestamp("1994-06-01"), i, lab, va="center", ha="right", fontsize=6.2)
    ax.set_yticks([])
    ax.set_xlim(pd.Timestamp("1994-07-01"), pd.Timestamp("2024-06-01"))
    ax.axvspan(pd.Timestamp("2010-01-01"), pd.Timestamp("2017-01-01"), color=OK["blue"], alpha=0.07)
    ax.set_title("(a) time coverage of catalogs and stations", loc="left")
    ax = axs[1]
    ev = ev.copy()
    ev["m"] = ev.t.dt.to_period("M").dt.to_timestamp()
    for u, col, ls in [("N-JP", OK["blue"], "-"), ("N-EXP", OK["purple"], "-"), ("N-EN", OK["verm"], "-"),
                       ("S-GP", OK["blue"], "--"), ("S-MFZ", OK["sky"], "--")]:
        k = ev[ev.unit == u].groupby("m").size()
        k = k.reindex(pd.date_range("2010-01-01", "2016-12-01", freq="MS"), fill_value=0)
        ax.step(k.index, k.values + 0.8, where="post", color=col, ls=ls, lw=0.8, label=u)
    ax.set_yscale("log")
    ax.set_ylabel("v6.1 events per month (+0.8)")
    for a, b in [("2011-10-18", "2012-08-07"), ("2013-08-03", "2014-07-07")]:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=OK["sky"], alpha=0.15, lw=0)
    ax.legend(ncol=5, loc="upper left", frameon=False)
    ax.set_title("(b) monthly v6.1 event counts (all tiers); shaded: northern CI OBS years", loc="left")
    fig.savefig(FIG / "timeline.png")
    plt.close(fig)


def fig_quality(ev):
    units = ["S-GP", "S-MFZ", "N-JP", "N-EXP", "N-EN", "N-JR", "C-JP"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
    for u in units:
        k = ev[(ev.unit == u)]
        col = UNIT_COL[u]
        ls = "--" if u.startswith("S") else ("-" if u.startswith("N") else ":")
        for ax, v, lab in [(axs[0], k.d_obs_op, "km to nearest operating OBS"),
                           (axs[1], k.dist_min, "km to nearest station used (dist_min)"),
                           (axs[2], k.sig_z[k.tier.isin(["A", "B"])], "sig_z of tier A-B events (km)")]:
            x = np.sort(np.asarray(v, float)[np.isfinite(v)])
            if len(x) < 3:
                continue
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=col, ls=ls, lw=1, label=f"{u} ({len(x):,})")
            ax.set_xlabel(lab)
    axs[0].set_xlim(0, 150)
    axs[1].set_xlim(0, 150)
    axs[2].set_xlim(0, 6)
    for a, t in zip(axs, "abc"):
        a.set_ylabel("cumulative share")
        a.axvline(15 if t != "c" else 3, color="0.6", lw=0.6, ls=":")
        a.set_title(f"({t}) " + ("all tiers" if t != "c" else "tier A-B"), loc="left")
    axs[2].legend(loc="lower right", frameon=False)
    fig.savefig(FIG / "quality.png")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    u = pd.read_parquet(C.WORK / "units_events.parquet")
    u["t"] = pd.to_datetime(u.te, unit="s", utc=True)
    allev = C.ours()
    allev = allev[allev.lon < -123.5][["ID", "lon", "lat", "tier", "unit"]]
    st = C.stations()
    picks = C.picked_stations()
    picked = set(picks.station.unique())
    k2 = C.krauss(2)
    k2 = k2[k2.t < pd.Timestamp("2024-01-01", tz="UTC")].rename(columns={})
    nr = C.nrcan().rename(columns={"Latitude": "lat", "Longitude": "lon"})
    nr = nr[(nr.t >= pd.Timestamp("2010-01-01", tz="UTC")) & (nr.t < pd.Timestamp("2017-01-01", tz="UTC"))]
    nk = pd.read_csv(C.NIKSEJEL)
    nk.columns = ["date", "time", "lat", "lon", "depth", "magtype", "mag"]
    gn, gs = C.gcmt("north"), C.gcmt("south")
    cs = C.comcat("south").rename(columns={"latitude": "lat", "longitude": "lon"})
    cs = cs[(cs.t >= pd.Timestamp("2010-01-01", tz="UTC")) & (cs.t < pd.Timestamp("2017-01-01", tz="UTC"))]
    gong = pd.read_csv(C.GONG, usecols=["Lat", "Lon"]).rename(columns={"Lat": "lat", "Lon": "lon"})
    ext = {"north": [(("NRCan 2010-16", nr), OK["purple"], 1.2), (("Krauss v2 2016-23", k2), OK["orange"], 0.6),
                     (("Niksejel & Zhang 2010-15", nk), OK["green"], 1.5), (("GCMT 1976-2026", gn), "k", 5)],
           "south": [(("ComCat 2010-16", cs), OK["purple"], 1.0), (("Gong & Lee 2025 GrowClust", gong), OK["sky"], 1.0),
                     (("Niksejel & Zhang 2010-15", nk), OK["green"], 1.5), (("GCMT 1976-2026", gs), "k", 5)]}
    fig_maps(allev, st, picked, ext)
    fig_timeline(u, picks)
    fig_quality(u)
    C.log("figures written", C.now())


if __name__ == "__main__":
    main()
