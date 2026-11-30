"""Extended Data Fig. 4: GP and MFZ seismicity through time, the independent catalog and the station coverage.

a  GP events per month: ours (tier A-C), ours depth-reliable (Q2 set E), Niksejel & Zhang (2026) by own epicentre
   (gate table npop.parquet); ComCat M >= 5 (gate's fixed list) as stars
b  the same for MFZ
c  depth against time of the depth-reliable GP (filled) and MFZ (open) events
d  ocean-bottom stations operating in the map region of Fig. 1
One time axis, stacked panels (no dual axes).
"""
from __future__ import annotations

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import common as C
import ngeo_style as S

NAME = "ed4_time"
T0, T1 = pd.Timestamp("2010-01-01"), pd.Timestamp("2017-01-01")


def monthly(t):
    t = pd.DatetimeIndex(pd.to_datetime(t, utc=True)).tz_convert(None)
    return pd.Series(1, index=t).sort_index().resample("MS").sum().reindex(
        pd.date_range(T0, T1, freq="MS"), fill_value=0)


def make(cfg):
    S.use()
    gate = C.Gate(cfg)
    E = C.events_abc(cfg)
    Ev = C.events_E(cfg)
    npop = gate.big_parquet("npop")
    ms = C.mainshocks(cfg)
    W = S.COL2
    left, right, top, bottom, gap = 1.4, 0.3, 0.85, 0.75, 0.22
    hs = [2.3, 2.3, 3.0, 1.4]
    H = top + bottom + sum(hs) + gap * (len(hs) - 1)
    fig = S.fig_cm(W, H)
    axs = []
    y = H - top
    for h in hs:
        y -= h
        axs.append(S.axes_cm(fig, left, y, W - left - right, h, sharex=axs[0] if axs else None))
        y -= gap
    facts = {}
    for ax, seg in zip(axs[:2], ("GP", "MFZ")):
        a = monthly(E[E.seg.eq(seg)].t)
        e = monthly(Ev[Ev.seg.eq(seg)].t)
        ax.step(a.index + pd.Timedelta(days=15), np.log10(1 + a.values), where="mid", color="#9a9a9a", lw=0.7,
                label="this study, located (quality A–C)")
        ax.step(e.index + pd.Timedelta(days=15), np.log10(1 + e.values), where="mid", color=S.INK, lw=1.0,
                label="this study, well-constrained depths")
        facts[seg] = dict(n_abc=int(a.sum()), n_E=int(e.sum()))
        if npop is not None:
            n = npop[npop.seg.eq(seg)]
            t = pd.to_datetime(n.te, unit="s", utc=True) if np.issubdtype(n.te.dtype, np.number) else n.te
            m = monthly(t)
            ax.step(m.index + pd.Timedelta(days=15), np.log10(1 + m.values), where="mid", color=S.SRC_COL["ind"],
                    lw=0.9, label="independent catalog (Niksejel & Zhang 2026)")
            facts[seg]["n_niksejel"] = int(m.sum())
        top = np.log10(1 + max(a.max(), 10)) * 1.25
        ax.set_ylim(0, top)
        tv = [v for v in (0, 1, 10, 100, 1000) if np.log10(1 + v) <= top]
        ax.set_yticks(np.log10(1 + np.array(tv)))
        ax.set_yticklabels([str(v) for v in tv])
        ax.set_ylabel(f"{seg} events\nper month")
        S.clean(ax, grid_axis="y")
        if ms is not None:
            sel = C.segments_epicentre(ms.longitude.values, ms.latitude.values) == seg
            labelled = []
            for _, r in ms[sel].sort_values("mag", ascending=False).iterrows():
                tt = r.time.tz_convert(None)
                ax.plot([tt], [ax.get_ylim()[1] * 0.75], "*", ms=5.5, mfc="white", mec=S.INK, mew=0.5,
                        clip_on=False, zorder=6)
                ax.axvline(tt, color=S.INK2, lw=0.4, ls=(0, (2, 2)), zorder=1)
                if all(abs((tt - t0).days) > 75 for t0 in labelled):
                    S.text_halo(ax, tt + pd.Timedelta(days=12), ax.get_ylim()[1] * 0.75, f"M{r.mag:.1f}",
                                ha="left", va="center", fs=S.FS["small"] - 0.5, zorder=7)
                    labelled.append(tt)
                facts.setdefault(f"{seg}_mainshocks", []).append(f"{tt:%Y-%m-%d} M{r.mag:.1f}")
        ax.tick_params(labelbottom=False)
    axs[0].legend(loc="lower left", frameon=False, ncol=3, borderaxespad=0.0, bbox_to_anchor=(0.0, 1.12))
    ax = axs[2]
    for seg, fill in (("GP", True), ("MFZ", False)):
        q = Ev[Ev.seg.eq(seg)]
        t = pd.DatetimeIndex(pd.to_datetime(q.t, utc=True)).tz_convert(None)
        ax.scatter(t, q.depth, s=S.msize(q.M, 0.8) + 1, marker="o", c=S.INK if fill else "white", edgecolors=S.INK,
                   linewidths=0.35, zorder=3, rasterized=True, label=f"{seg}")
    # D90 of the well-constrained depths per deployment year (descriptive, event bootstrap)
    years = [("2012–13", "2012-09-01", "2013-07-01"), ("2013–14", "2013-07-01", "2014-07-01"),
             ("2014–15", "2014-07-01", "2015-11-01")]
    rng = np.random.default_rng(20261130)
    for seg, ls in (("GP", "-"), ("MFZ", (0, (3, 1.5)))):
        q = Ev[Ev.seg.eq(seg)]
        tq = pd.DatetimeIndex(pd.to_datetime(q.t, utc=True)).tz_convert(None)
        for lab, t0s, t1s in years:
            sel = (tq >= pd.Timestamp(t0s)) & (tq < pd.Timestamp(t1s))
            d = q.depth.to_numpy(float)[sel]
            if len(d) < 20:
                facts.setdefault("D90_year", {})[f"{seg} {lab}"] = dict(n=int(len(d)))
                continue
            bs = np.percentile(d[rng.integers(0, len(d), (1000, len(d)))], 90, axis=1)
            d90, lo, hi = float(np.percentile(d, 90)), *np.percentile(bs, [2.5, 97.5])
            x0, x1 = pd.Timestamp(t0s), pd.Timestamp(t1s)
            ax.fill_between([x0, x1], lo, hi, color=S.INK, alpha=0.12, lw=0, zorder=1)
            ax.plot([x0, x1], [d90, d90], color=S.INK, lw=1.2, ls=ls, zorder=4)
            facts.setdefault("D90_year", {})[f"{seg} {lab}"] = dict(n=int(len(d)), D90=round(d90, 1),
                                                                    lo95=round(float(lo), 1), hi95=round(float(hi), 1))
    ax.set_ylim(45, 5)
    ax.set_ylabel("depth below\nsea level (km)")
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=2.6, mfc=S.INK, mec=S.INK, label="GP"),
                       Line2D([], [], ls="", marker="o", ms=2.6, mfc="white", mec=S.INK, label="MFZ"),
                       Line2D([], [], color=S.INK, lw=1.2, label="D90 per deployment year, GP"),
                       Line2D([], [], color=S.INK, lw=1.2, ls=(0, (3, 1.5)), label="D90, MFZ")],
              loc="lower left", frameon=False, ncol=4, borderaxespad=0.1, title="well-constrained depths",
              title_fontsize=S.FS["small"])
    S.clean(ax, grid_axis="y")
    ax.tick_params(labelbottom=False)
    ax = axs[3]
    st = C.stations(cfg)
    W_, E_, S_, N_ = cfg["region"]
    st = st[st.used & st.sea & st.lon.between(W_, E_) & st.lat.between(S_, N_)]
    days = pd.date_range(T0, T1, freq="7D")
    a0, a1 = st.epoch_start.to_numpy(), st.epoch_end.to_numpy()
    code = (st.network + "." + st.station).to_numpy()
    cnt = np.array([len(np.unique(code[(a0 <= d) & (a1 >= d)])) for d in days.to_numpy()])
    ax.fill_between(days, 0, cnt, color="#9a9a9a", alpha=0.25, lw=0)
    ax.plot(days, cnt, color=S.INK, lw=0.9)
    ax.set_ylim(0, max(cnt.max(), 1) * 1.2)
    ax.set_ylabel("ocean-bottom\nstations")
    S.clean(ax, grid_axis="y")
    ax.set_xlim(T0, T1)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    facts["obs_max"] = int(cnt.max())
    for a_, s_ in zip(axs, "abcd"):
        S.letter(a_, s_, dx=-1.3, dy=0.05)
    status = "complete" if npop is not None else "awaiting gate result"
    size = S.save(fig, cfg["out"], NAME)
    dy = facts.get("D90_year", {})
    dtxt = "; ".join(f"{k} {v['D90']:.0f} km ({v['lo95']:.0f}–{v['hi95']:.0f}, n = {v['n']})"
                     for k, v in dy.items() if "D90" in v)
    cap = ("**Seismicity of the Gorda plate interior and the Mendocino fault zone through time.** **a**, GP and "
           "**b**, MFZ earthquakes per month (axis log10(1 + n), labelled in events): our located earthquakes "
           "(quality A–C, grey), our well-constrained depths (black) and the independent ocean-bottom catalog of "
           "Niksejel & Zhang (2026) by its own epicentres (blue; October 2010 to October 2015). Stars and dashed "
           "lines: ComCat M ≥ 5 earthquakes in the segment (2009–2015). **c**, Depth of the well-constrained events "
           "of GP (filled) and MFZ (open), symbol area scaling with magnitude, and the base of seismicity (D90) per "
           "deployment year of the ocean-bottom array with its 95% event-bootstrap interval (shaded): " + dtxt +
           ". The base changes with the deployment year, i.e. with the station geometry of panel d and with the "
           "aftershock sequences of the 2014 M 6.8. **d**, Ocean-bottom stations operating in the region of "
           "Fig. 1 (weekly). "
           + (f"Counts: GP {facts['GP']['n_abc']:,} located, {facts['GP']['n_E']} well-constrained"
              + (f", {facts['GP'].get('n_niksejel', 0):,} independent" if npop is not None else "")
              + f"; MFZ {facts['MFZ']['n_abc']:,}, {facts['MFZ']['n_E']}"
              + (f", {facts['MFZ'].get('n_niksejel', 0):,} independent" if npop is not None else "") + "."))
    return [dict(name=NAME, title="Extended Data Fig. 4 · Seismicity through time", files=[f"{NAME}.pdf",
                 f"{NAME}.png"], size_cm=size, caption=cap, status=status, gate_inputs=["npop.parquet"],
                 inputs=["events_segments", "q2_events", "stations", "mainshocks"], facts=facts)]
