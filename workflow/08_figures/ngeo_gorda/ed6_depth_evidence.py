"""Extended Data Fig. 6: direct depth evidence that does not depend on the gate outcome.

a, b  Waveforms of a deep Gorda-plate (a) and a deep Mendocino-fault-zone (b) earthquake at an ocean-bottom
      seismometer a few km from the epicentre (IRIS/EarthScope FDSN, cached), aligned on our P pick: our P and S picks
      and the S arrival predicted by the location model for the same epicentre at 10, 20 and 30 km depth (S - P of the
      3-D travel-time grids of the relocation, model v0.4.2, without station terms)
c     Depth implied by the nearest-OBS S - P time alone (station within 15 km, catalog epicentre, the same grids)
      against our catalog depth, for every well-constrained GP and MFZ earthquake with P and S picks at such a station
d     Synthetic depth recovery with the real station geometry and model: for well-constrained GP and MFZ events, travel
      times of each picked station-phase computed for a source at the catalog epicentre at 10, 20 and 30 km depth,
      Gaussian pick noise added, located again by a grid search (L2, origin time free) on the same grids; open
      symbols: S times computed with Vp/Vs 3 % higher than the model, located with the model (a velocity-model error)

Descriptive diagnostics computed here (cached in <out>/cache_ed6/); none is a gate statistic.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import common as C
import ngeo_style as S

NAME = "ed6_depth_evidence"
GRIDS = Path("/wd1/mdenolle_data/reloc_v61/run/time_v6_v0.4.2")
PICKS = Path("/wd1/mdenolle_data/tomo_v1/checks/pick_timing_v6/Cascadia_picks_catalog_v4.1tc.csv")
RE = 6371.0
EXAMPLES = {"GP": (105698, "GB281.Z5"), "MFZ": (151745, "GB331.Z5")}
SIG = {"P": 0.10, "S": 0.20}         # s, synthetic pick noise
VPVS_ERR = 1.03
NSYN = 30                            # events per segment in the synthetic test
HALF = 15                            # km, half-width of the grid-search box


def eft(z):
    """True depth (km) -> Earth-flattened grid depth of the relocation grids."""
    z = np.asarray(z, float)
    return RE * np.log(RE / (RE - z))


class Grid:
    _proj = None

    def __init__(self, phase, code):
        h = (GRIDS / f"cascadia3d.{phase}.{code}.time.hdr").read_text().split("\n")
        a = h[0].split()
        self.nx, self.ny, self.nz = map(int, a[:3])
        self.x0, self.y0, self.z0, self.dx, self.dy, self.dz = map(float, a[3:9])
        self.v = np.memmap(GRIDS / f"cascadia3d.{phase}.{code}.time.buf", dtype="<f4", mode="r",
                           shape=(self.nx, self.ny, self.nz))
        if Grid._proj is None:
            t = h[2].split()
            kv = dict(zip(t[2::2], t[3::2]))
            from pyproj import Proj
            Grid._proj = Proj(proj="lcc", lat_1=float(kv["FirstStdParal"]), lat_2=float(kv["SecondStdParal"]),
                              lat_0=float(kv["LatOrig"]), lon_0=float(kv["LongOrig"]), ellps="WGS84", units="km")

    @staticmethod
    def xy(lon, lat):
        return Grid._proj(lon, lat)

    def column(self, x, y, zf):
        """Bilinear in x, y and linear in z along a vertical column (zf: flattened depths, km)."""
        fx, fy = (x - self.x0) / self.dx, (y - self.y0) / self.dy
        i, j = int(np.floor(fx)), int(np.floor(fy))
        ax, ay = fx - i, fy - j
        c = (self.v[i, j] * (1 - ax) * (1 - ay) + self.v[i + 1, j] * ax * (1 - ay) + self.v[i, j + 1] * (1 - ax) * ay
             + self.v[i + 1, j + 1] * ax * ay)
        zz = self.z0 + self.dz * np.arange(self.nz)
        return np.interp(zf, zz, c)

    def box(self, i0, j0, half, k1):
        return np.asarray(self.v[i0 - half:i0 + half + 1, j0 - half:j0 + half + 1, :k1], float)


def picks_for(ids):
    it = pd.read_csv(PICKS, skipinitialspace=True, chunksize=2_000_000,
                     usecols=["event_ID", "pick_datetime", "station", "phase"])
    out = [ch[ch.event_ID.isin(ids)] for ch in it]
    p = pd.concat(out)
    p["t"] = pd.to_datetime(p.pick_datetime.astype(str).str.strip(), utc=True, format="ISO8601")
    p["phase"] = p.phase.astype(str).str.strip()
    p["station"] = p.station.astype(str).str.strip()
    return p


def compute(cfg, cache):
    cache.mkdir(parents=True, exist_ok=True)
    f_sp, f_syn = cache / "near_sp.parquet", cache / "synthetic.parquet"
    if f_sp.exists() and f_syn.exists():
        return pd.read_parquet(f_sp), pd.read_parquet(f_syn)
    Ev = C.events_E(cfg)
    Ev = Ev[Ev.seg.isin(C.GP_MFZ)].set_index("ID")
    P = picks_for(set(Ev.index.astype(int)))
    st = pd.read_csv(cfg.path("stations"))
    st["code"] = st.station + "." + st.network
    sc = st.groupby("code").agg(lat=("lat", "first"), lon=("lon", "first"), sea=("seafloor", "first"))
    g = P.pivot_table(index=["event_ID", "station"], columns="phase", values="t", aggfunc="first")
    g = g.reset_index()
    g = g[g.station.isin(sc.index)]
    g["slat"], g["slon"] = sc.loc[g.station, "lat"].values, sc.loc[g.station, "lon"].values
    g["sea"] = sc.loc[g.station, "sea"].values.astype(bool)
    ev = Ev.loc[g.event_ID]
    from paper_v2 import data as D
    g["delta"] = D.hav(ev.lat.values, ev.lon.values, g.slat.values, g.slon.values)
    for c in ("lat", "lon", "depth", "seg", "sig_z", "tier", "M"):
        g[c] = ev[c].values
    # ---- S - P depth at the nearest OBS within 15 km
    n = g[g.P.notna() & g.S.notna() & g.sea & (g.delta <= 15)].copy()
    n["sp"] = (n.S - n.P).dt.total_seconds()
    n = n.sort_values("delta").groupby("event_ID").head(1)
    zt = np.arange(0.0, 50.01, 0.25)
    zsp, spcat, sp10, sp20, sp30 = [], [], [], [], []
    for r in n.itertuples():
        gp_, gs_ = Grid("P", r.station), Grid("S", r.station)
        x, y = Grid.xy(r.lon, r.lat)
        pred = gs_.column(x, y, eft(zt)) - gp_.column(x, y, eft(zt))
        k = np.argmin(pred)
        zz, pp = zt[k:], pred[k:]
        zsp.append(float(np.interp(r.sp, pp, zz, left=np.nan, right=np.nan)))
        spcat.append(float(np.interp(r.depth, zt, pred)))
        sp10.append(float(np.interp(10, zt, pred)))
        sp20.append(float(np.interp(20, zt, pred)))
        sp30.append(float(np.interp(30, zt, pred)))
    n["z_sp"], n["sp_pred_cat"], n["sp10"], n["sp20"], n["sp30"] = zsp, spcat, sp10, sp20, sp30
    n.drop(columns=["P", "S"]).to_parquet(f_sp)
    # ---- synthetic recovery with the real geometry (stations with picks within 120 km)
    rng = np.random.default_rng(20261130)
    rows = []
    for seg in C.GP_MFZ:
        ids = n[n.seg.eq(seg)].sort_values("M", ascending=False).event_ID.head(NSYN).to_numpy()
        for eid in ids:
            gg = g[g.event_ID.eq(eid) & (g.delta <= 120)]
            sp_ = [(s_, ph) for s_, a, b_ in zip(gg.station, gg.P.notna(), gg.S.notna())
                   for ph, ok in (("P", a), ("S", b_)) if ok]
            if len(sp_) < 6:
                continue
            e0 = Ev.loc[eid]
            x, y = Grid.xy(e0.lon, e0.lat)
            G0 = Grid(sp_[0][1], sp_[0][0])
            i0, j0 = int(round((x - G0.x0) / G0.dx)), int(round((y - G0.y0) / G0.dy))
            k1 = int(np.ceil((eft(48.0) - G0.z0) / G0.dz)) + 1
            T = np.stack([Grid(ph, s_).box(i0, j0, HALF, k1) for s_, ph in sp_])     # [n, X, Y, Z]
            isS = np.array([ph == "S" for _, ph in sp_])
            sig = np.where(isS, SIG["S"], SIG["P"])
            w = 1.0 / sig ** 2
            zz = G0.z0 + G0.dz * np.arange(k1)
            for ztrue in (10.0, 20.0, 30.0):
                kz = int(np.argmin(np.abs(zz - eft(ztrue))))
                t0 = T[:, HALF, HALF, kz]
                for variant in ("model", "vpvs+3%"):
                    for rep in range(3):
                        obs = t0 * np.where(isS & (variant != "model"), VPVS_ERR, 1.0) + sig * rng.standard_normal(len(t0))
                        res = obs[:, None, None, None] - T
                        mu = (w[:, None, None, None] * res).sum(0) / w.sum()
                        cost = (w[:, None, None, None] * (res - mu) ** 2).sum(0)
                        ix, iy, iz = np.unravel_index(np.argmin(cost), cost.shape)
                        rows.append(dict(event_ID=int(eid), seg=seg, z_true=ztrue, variant=variant, rep=rep,
                                         z_rec=float(RE - RE * np.exp(-zz[iz] / RE)),
                                         dh=float(np.hypot(ix - HALF, iy - HALF) * G0.dx), n_phase=len(sp_),
                                         d_min=float(gg.delta.min())))
    syn = pd.DataFrame(rows)
    syn.to_parquet(f_syn)
    return n.drop(columns=["P", "S"]), syn


def waveforms(cfg, cache, eid, code):
    """Cached 3-component waveforms (IRIS/EarthScope FDSN) around our P pick; None if not available."""
    f = cache / f"wf_{eid}_{code}.mseed"
    from obspy import UTCDateTime, read
    if f.exists():
        return read(str(f))
    Ev = C.events_E(cfg).set_index("ID")
    p = picks_for({eid})
    p = p[p.station.eq(code)]
    tp = p[p.phase.eq("P")].t.iloc[0]
    try:
        from obspy.clients.fdsn import Client
        sta, net = code.split(".")
        st = Client("EARTHSCOPE", timeout=60).get_waveforms(net, sta, "*", "?H?", UTCDateTime(tp.isoformat()) - 8,
                                                            UTCDateTime(tp.isoformat()) + 14)
        st.write(str(f), format="MSEED")
        return st
    except Exception as ex:  # noqa: BLE001
        print("waveforms not available:", eid, code, ex)
        return None


def panel_wave(ax, cfg, cache, seg, near):
    eid, code = EXAMPLES[seg]
    st = waveforms(cfg, cache, eid, code)
    r = near[near.event_ID.eq(eid)]
    p = picks_for({eid})
    p = p[p.station.eq(code)]
    tp, ts = p[p.phase.eq("P")].t.iloc[0], p[p.phase.eq("S")].t.iloc[0]
    sp = (ts - tp).total_seconds()
    info = {}
    if st is None or not len(st):
        S.stamp(ax, text="waveforms not available", sub=f"{code}")
        return info
    st = st.copy()
    st.detrend("demean")
    st.taper(0.05)
    st.filter("bandpass", freqmin=3.0, freqmax=15.0, corners=4, zerophase=True)
    from obspy import UTCDateTime
    t0 = UTCDateTime(tp.isoformat())
    comps = sorted({tr.stats.channel[-1] for tr in st}, key=lambda c: {"Z": 0}.get(c, 1))
    for k, cmp_ in enumerate(comps[:3]):
        tr = st.select(channel=f"??{cmp_}")[0]
        t = tr.times() + (tr.stats.starttime - t0)
        d = tr.data / (np.abs(tr.data).max() or 1)
        ax.plot(t, d * 0.42 - k, color=S.INK, lw=0.35, zorder=3)
        ax.text(-7.6, -k + 0.2, f"{tr.stats.channel}", fontsize=S.FS["small"] - 0.5, color=S.INK2, va="bottom")
    lo = -len(comps[:3]) + 0.4
    ax.axvline(0, color=S.INK, lw=0.8, ymin=0, ymax=1, zorder=4)
    ax.axvline(sp, color=S.INK, lw=0.8, zorder=4)
    S.text_halo(ax, 0.1, 0.62, "P", ha="left", va="bottom", fs=S.FS["small"], fontweight="bold", zorder=6)
    S.text_halo(ax, sp + 0.1, 0.62, "S (our pick)", ha="left", va="bottom", fs=S.FS["small"], fontweight="bold",
                zorder=6)
    if len(r):
        r = r.iloc[0]
        for j, (zd, v, ls) in enumerate(((10, r.sp10, (0, (1, 1))), (20, r.sp20, (0, (3, 1.5))),
                                         (30, r.sp30, "-"))):
            ax.axvline(v, color="#6b6b6b", lw=0.9, ls=ls, zorder=2)
            S.text_halo(ax, v + 0.06, lo - 0.1 - 0.22 * j, f"S predicted, {zd} km", ha="left", va="top",
                        fs=S.FS["small"] - 0.5, color="#4d4d4d", zorder=6)
        info = dict(event_ID=int(eid), station=code, delta_km=round(float(r.delta), 1), sp_obs=round(sp, 2),
                    sp10=round(float(r.sp10), 2), sp20=round(float(r.sp20), 2), sp30=round(float(r.sp30), 2),
                    depth=round(float(r.depth), 1), z_sp=round(float(r.z_sp), 1), M=round(float(r.M), 1))
    ax.set_xlim(-8, 8)
    ax.set_ylim(lo - 0.85, 0.95)
    ax.set_yticks([])
    ax.set_xlabel("time after our P pick (s)")
    S.clean(ax, left=False)
    return info


def make(cfg):
    S.use()
    out = Path(cfg["out"])
    cache = out.parent / "cache_ed6" if out.name == "coded" else out / "cache_ed6"
    near, syn = compute(cfg, cache)
    W, H = S.COL2, 12.2
    fig = S.fig_cm(W, H)
    axA = S.axes_cm(fig, 0.6, 7.0, 8.2, 4.3)
    axB = S.axes_cm(fig, 9.85, 7.0, 8.2, 4.3)
    axC = S.axes_cm(fig, 1.2, 0.95, 4.6, 4.6)
    axD = S.axes_cm(fig, 7.5, 0.95, 4.6, 4.6)
    axE = S.axes_cm(fig, 13.6, 0.95, 4.5, 4.6)
    facts = {}
    for ax, seg, t in ((axA, "GP", "Gorda plate interior"), (axB, "MFZ", "Mendocino fault zone")):
        info = panel_wave(ax, cfg, cache, seg, near)
        facts[f"example_{seg}"] = info
        if info:
            ax.set_title(f"{t}: M {info['M']:.1f}, our depth {info['depth']:.0f} km below sea level, "
                         f"{info['station']} at {info['delta_km']:.0f} km", fontsize=S.FS["small"], loc="left", pad=2)
    # c: S-P depth vs catalog depth
    lim = (0, 42)
    axC.plot(lim, lim, color=S.INK2, lw=0.6, zorder=1)
    for d in (-5, 5):
        axC.plot(lim, np.array(lim) + d, color=S.INK2, lw=0.4, ls=(0, (2, 2)), zorder=1)
    for seg, fill in (("GP", True), ("MFZ", False)):
        q = near[near.seg.eq(seg)]
        axC.scatter(q.depth, q.z_sp, s=6, marker="o", facecolors=S.INK if fill else "white", edgecolors=S.INK,
                    linewidths=0.5, zorder=3, label=f"{'Gorda plate interior' if seg == 'GP' else 'Mendocino FZ'} "
                    f"({q.z_sp.notna().sum()})")
        dz = (q.z_sp - q.depth).dropna()
        facts[f"sp_minus_cat_{seg}"] = dict(n=int(len(dz)), median=round(float(dz.median()), 2),
                                            p10=round(float(dz.quantile(0.1)), 2), p90=round(float(dz.quantile(0.9)), 2),
                                            n_nan=int(q.z_sp.isna().sum()))
    axC.set_xlim(*lim)
    axC.set_ylim(*lim)
    axC.set_aspect("equal")
    axC.set_xlabel("our depth below sea level (km)")
    axC.set_ylabel("depth from nearest-OBS S − P (km)")
    axC.legend(loc="upper left", frameon=False, borderaxespad=0.2, handletextpad=0.2)
    S.clean(axC)
    # d: S-P observed vs predicted at our depth (residual), histogram
    bins = np.arange(-1.5, 1.51, 0.1)
    for seg, fc, ec in (("GP", "#9a9a9a", "none"), ("MFZ", "none", S.INK)):
        q = near[near.seg.eq(seg)]
        res = (q.sp - q.sp_pred_cat).dropna()
        if fc != "none":
            axD.hist(res, bins, color=fc, zorder=2, label=f"Gorda plate interior ({len(res)})")
        else:
            axD.hist(res, bins, histtype="step", color=ec, lw=0.8, zorder=3, label=f"Mendocino FZ ({len(res)})")
        facts[f"sp_residual_{seg}"] = dict(n=int(len(res)), median_s=round(float(res.median()), 3))
    axD.axvline(0, color=S.INK, lw=0.6)
    axD.set_xlabel("S − P observed − predicted at our depth (s)")
    axD.set_ylabel("events")
    axD.legend(loc="upper left", frameon=False, borderaxespad=0.2)
    S.clean(axD)
    # e: synthetic recovery
    axE.plot([0, 42], [0, 42], color=S.INK2, lw=0.6, zorder=1)
    jit = {"GP": -0.9, "MFZ": 0.9}
    for (seg, var), q in syn.groupby(["seg", "variant"]):
        for zt, qq in q.groupby("z_true"):
            med = qq.z_rec.median()
            lo, hi = qq.z_rec.quantile([0.05, 0.95])
            x = zt + jit[seg] + (0.35 if var != "model" else -0.35)
            axE.plot([x, x], [lo, hi], color=S.INK, lw=0.7, zorder=3)
            axE.plot(x, med, "o" if seg == "GP" else "s", ms=3.2, mfc=S.INK if var == "model" else "white",
                     mec=S.INK, mew=0.7, zorder=4)
            facts[f"syn_{seg}_{var}_{int(zt)}"] = dict(n=int(len(qq)), median=round(float(med), 2),
                                                       p05=round(float(lo), 2), p95=round(float(hi), 2))
    axE.set_xlim(0, 40)
    axE.set_ylim(40, 0)
    axE.set_xticks([10, 20, 30])
    axE.set_xlabel("true depth (km)")
    axE.set_ylabel("recovered depth (km)")
    axE.invert_yaxis()
    axE.set_ylim(0, 40)
    S.clean(axE)
    hs = [Line2D([], [], ls="", marker="o", ms=3.2, mfc=S.INK, mec=S.INK, label="Gorda plate interior"),
          Line2D([], [], ls="", marker="s", ms=3.2, mfc=S.INK, mec=S.INK, label="Mendocino FZ"),
          Line2D([], [], ls="", marker="o", ms=3.2, mfc="white", mec=S.INK, label="S times with Vp/Vs +3%")]
    axE.legend(handles=hs, loc="upper left", frameon=False, borderaxespad=0.2, handletextpad=0.2)
    for ax, s_, dx in ((axA, "a", -0.45), (axB, "b", -0.45), (axC, "c", -1.1), (axD, "d", -1.0), (axE, "e", -1.0)):
        S.letter(ax, s_, dx=dx, dy=0.35 if ax in (axA, axB) else 0.15)
    size = S.save(fig, cfg["out"], NAME)
    (cache / "facts.json").write_text(json.dumps(facts, indent=1, default=float))
    ea, eb = facts.get("example_GP", {}), facts.get("example_MFZ", {})
    fgp, fmf = facts.get("sp_minus_cat_GP", {}), facts.get("sp_minus_cat_MFZ", {})
    nsyn = syn.groupby("seg").event_ID.nunique().to_dict()
    title = ("Near-station S − P times put Gorda-plate earthquakes at or below our depths"
             + (f" (median {fgp['median']:+.1f} km)" if fgp else "")
             + " and Mendocino earthquakes slightly shallower"
             + (f" ({fmf['median']:+.1f} km)".replace("-", "−") if fmf else "")
             + ", and the real station geometry recovers synthetic depths of 10–30 km.")
    cap = (f"**{title}** "
           "**a**, **b**, Vertical and horizontal records (3–15 Hz) of a Gorda-plate and a Mendocino-fault-zone "
           "earthquake at an ocean-bottom seismometer a few kilometres from the epicentre, aligned on our P pick; "
           "solid lines: our P and S picks; grey lines: the S arrival predicted by the location model (3-D travel "
           "times of the relocation, without station corrections) for the same epicentre at 10 (dotted), 20 "
           "(dashed) and 30 km (solid) depth below sea level"
           + (f" (a: observed S − P {ea['sp_obs']:.2f} s, predicted {ea['sp10']:.2f}, {ea['sp20']:.2f} and "
              f"{ea['sp30']:.2f} s; b: {eb['sp_obs']:.2f} s against {eb['sp10']:.2f}, {eb['sp20']:.2f} and "
              f"{eb['sp30']:.2f} s)" if ea and eb else "") + ". "
           "**c**, Depth that the S − P time at the nearest ocean-bottom station (within 15 km) implies on its own, "
           "with our epicentre and the same travel times, against our depth, for every well-constrained earthquake "
           "with P and S picks at such a station; lines: 1:1 and ±5 km"
           + (f" (S − P depth minus our depth: Gorda plate interior median {fgp['median']:+.1f} km, 10–90% "
              f"{fgp['p10']:+.1f} to {fgp['p90']:+.1f}, n = {fgp['n']}; Mendocino fault zone {fmf['median']:+.1f} "
              f"km, {fmf['p10']:+.1f} to {fmf['p90']:+.1f}, n = {fmf['n']})".replace("-", "−")
              if fgp and fmf else "") + ". "
           "**d**, Observed minus predicted S − P at our depth. **e**, Synthetic recovery with the real station "
           f"geometry ({nsyn.get('GP', 0)} Gorda-plate and {nsyn.get('MFZ', 0)} Mendocino events, the picked "
           "station-phases within 120 km): arrival times for a source at the event's epicentre at 10, 20 and 30 km "
           f"depth, Gaussian pick noise ({SIG['P']:g} s for P, {SIG['S']:g} s for S, 3 realisations), located again "
           f"by a grid search on the same travel times (1 km nodes, origin time free); median and 5–95% of the "
           f"recovered depths; open: S times computed with a Vp/Vs {int(round((VPVS_ERR - 1) * 100))}% higher than "
           "the model and located with the model.")
    return [dict(name=NAME, title="Extended Data Fig. 6 · Direct depth evidence", files=[f"{NAME}.pdf",
                 f"{NAME}.png"], size_cm=size, caption=cap, status="complete", gate_inputs=[],
                 inputs=["q2_events", "picks (Cascadia_picks_catalog_v4.1tc.csv)", "stations",
                         "3-D travel-time grids v0.4.2 (reloc_v61/run/time_v6_v0.4.2)", "IRIS/EarthScope FDSN"],
                 facts=facts)]
