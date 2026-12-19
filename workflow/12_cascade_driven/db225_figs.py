#!/usr/bin/env python3
"""D-B225 figures of the paper draft: airgun records (S5), S/P ratios (SP1), waveform modelling (W1), b-values (B1), completeness maps (S6),
station corrections (S7). Style of db223_paper_figs.   python db225_figs.py S5,SP1,W1,B1,S6,S7"""
import sys, pickle, json
WANT = sys.argv[1].split(",") if len(sys.argv) > 1 else ["S5", "SP1", "W1", "B1", "S6", "S7"]
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import db223_paper_figs as F
from db223_paper_figs import plt, Line2D, G, FS, BOX, PBRED, AXC, BLUE, VERM, GREEN, PURP, GOLD, INK, save, degfmt, newlines
AL = "/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/"
BV = "/wd1/mdenolle_data/paper_plan/bvalue_1218/"
SC = "/wd1/mdenolle_data/paper_plan/station_corrections_1218/"
NB = "/wd1/mdenolle_data/paper_plan/plate_boundaries_v4B_1218/"



def s5():
    D = pickle.load(open(AL + "shots/records.pkl", "rb"))
    t0, g = D["t0"], D["shots"]
    fig = plt.figure(figsize=(16, 24))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 2.3], hspace=.17)
    ax = fig.add_subplot(gs[0])
    for j, (s, n) in enumerate([("I02D.TA", "I02D"), ("JEDS.UW", "JEDS"), ("BABR.UW", "BABR")]):
        _, t, y = D["long", s][0]
        w = (t > t0) & (t < t0 + 780)
        y = y[w] / np.percentile(np.abs(y[w]), 99.7)
        ax.plot((t[w] - t0) / 60, np.clip(y, -1.1, 1.1) * .45 - j, color=INK, lw=.9)
        ax.text(-.15, -j, n, fontsize=FS, weight="bold", va="center", ha="right")
    for x in g.t[(g.t > t0) & (g.t < t0 + 780)]:
        ax.axvline((x - t0) / 60, color=VERM, lw=3, alpha=.75, zorder=1)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(0, 13); ax.set_ylim(-2.6, .95)
    ax.set_xlabel(f"minutes after {pd.Timestamp(t0, unit='s'):%H:%M:%S} UTC, 4 July 2012"); ax.set_title("a  Thirteen minutes of shooting")
    ax.legend(handles=[Line2D([], [], color=VERM, lw=4, label="origin time of a removed event")], loc="upper right", bbox_to_anchor=(1, 1.13), frameon=False)
    sub = gs[1].subgridspec(1, 2, wspace=.08)
    ks = sorted({k[1] for k in D if k[0] == "shot"})
    for c, (s, nm) in enumerate([("I02D.TA", "b  Station I02D"), ("BABR.UW", "c  Station BABR")]):
        ax = fig.add_subplot(sub[c]); R = []
        for k in ks:
            ot, r = D["shot", k, s]
            if r and len(r) == 3:
                _, t, y = r[0]; n = np.abs(y[(t < ot)]).std() + 1e-9; R.append((np.abs(y[(t > ot) & (t < ot + 40)]).max() / n, ot, r, f"shot, {pd.Timestamp(ot, unit='s'):%-d %B %H:%M}, M {g.magnitude[k]:.1f}", VERM))
        R = sorted(R, key=lambda x: -x[0])[:4]
        for i, lab in ((152737, "earthquake, August 2015, M 2.3"), (26478, "earthquake, March 2012, M 3.0")):
            ot, r = D["eq", i, s]
            if r: R.append((0, ot, r, lab, INK))
        for j, (_, ot, r, lab, col) in enumerate(R):
            for q, (_, t, y) in enumerate((r[0], r[1])):
                w = (t > ot - 5) & (t < ot + 45); m = max(np.abs(yy[(tt > ot) & (tt < ot + 45)]).max() for _, tt, yy in r[:2]); ax.plot(t[w] - ot, np.clip(y[w] / m, -1, 1) * .155 - j - .06 - .33 * q, color=col, lw=1.1, alpha=1 if q == 0 else .6)
            ax.text(-5, -j + .25, lab, fontsize=FS - 1, color=col, weight="bold", va="center")
        ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(-5, 45); ax.set_ylim(-5.6, .42); ax.set_xlabel("seconds after origin"); ax.set_title(nm)
    save(fig, "S5_airgun_records")


def sp1():
    r = pd.read_parquet(AL + "sp/ratios.parquet"); W = pickle.load(open(AL + "sp/traces.pkl", "rb")); ref = pd.read_parquet(AL + "sp/reference.parquet"); ref = ref[ref.ok]
    pol = pd.read_parquet(AL + "fm/polarities_used.parquet").set_index(["ID", "station"]).pol
    fig = plt.figure(figsize=(16, 25)); gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=.2)
    sub = gs[0].subgridspec(4, 2, hspace=.12, wspace=.06)
    ST = [("I02D.TA", "I02D"), ("B030.PB", "B030"), ("I03D.TA", "I03D"), ("JEDS.UW", "JEDS")]; EV = [(26478, "a  Fault end, March 2012, M 3.0", INK), (47156, "b  Mapped trace, Jan. 2013, M 3.1", "#7A3E9D")]
    for c, (ID, ti, col) in enumerate(EV):
        for k, (s, n) in enumerate(ST):
            ax = fig.add_subplot(sub[k, c]); q = r[(r.ID == ID) & (r.station == s)]
            if not len(q) or q.i.iloc[0] < 0: ax.axis("off"); ax.text(.5, .5, f"{n}: no record", transform=ax.transAxes, ha="center"); continue
            q = q.iloc[0]; V = W[int(q.i)]; t = np.arange(V.shape[1]) * .01 - 12; e = np.sqrt((V ** 2).sum(0)); m = e[(t > -3) & (t < q.sp + 5)].max(); w = (t > -2) & (t < 23)
            ax.axvspan(-.2, min(2, .8 * q.sp), color=BLUE, alpha=.2, lw=0); ax.axvspan(q.sp - .2, q.sp + 3, color=VERM, alpha=.2, lw=0)
            for a in range(3): ax.plot(t[w], V[a][w] / m * .55 - a * .8, color=col, lw=1)
            p = pol.get((ID, s), None); p = p if np.isscalar(p) or p is None else p.iloc[0]
            ax.text(.985, .04, f"{n}   S/P {10 ** q.lr:.1f}" + ("" if p is None else "   first motion " + ("up" if p > 0 else "down")), transform=ax.transAxes, ha="right", va="bottom", fontsize=FS - 1, weight="bold", bbox=dict(fc="w", ec="none", pad=2, alpha=.85))
            ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(-2, 23); ax.set_ylim(-2.55, .65)
            if k == 0: ax.set_title(ti, fontsize=FS + 1)
            if k < 3: ax.set_xticklabels([])
            else: ax.set_xlabel("seconds after the P wave")
    sub = gs[1].subgridspec(1, 2, width_ratios=[1.1, 1], wspace=.14); ax = fig.add_subplot(sub[0]); j = pd.read_csv(AL + "sp/shared_stations.csv").sort_values("obs"); u = ref.groupby("station").lr.agg(["median", "size"]); u = u[u["size"] >= 10]["median"]
    for k, q in enumerate(j.itertuples()):
        ax.plot([q.lr_T, q.lr_S], [k, k], color="0.6", lw=3, zorder=1); ax.scatter(q.lr_S, k, s=230, color=INK, zorder=3); ax.scatter(q.lr_T, k, s=230, color="#B58AD0", marker="s", ec="#7A3E9D", lw=2, zorder=3)
        if q.station in u.index: ax.scatter(u[q.station], k, s=380, marker="|", color=GREEN, lw=5, zorder=4)
    ax.set_yticks(range(len(j))); ax.set_yticklabels([s.split(".")[0] for s in j.station]); ax.set_xticks(np.log10([1, 2, 4])); ax.set_xticklabels(["1", "2", "4"]); ax.set_xlabel("S/P amplitude ratio"); ax.grid(axis="x", color="0.9"); ax.set_axisbelow(True); ax.set_title("c  Ratio at the 13 shared stations")
    ax.legend(handles=[Line2D([], [], marker="o", lw=0, ms=15, color=INK, label="fault-end cluster"), Line2D([], [], marker="s", lw=0, ms=15, mfc="#B58AD0", mec="#7A3E9D", mew=2, label="on the mapped trace"), Line2D([], [], marker="|", lw=0, ms=20, mew=5, color=GREEN, label="usual ratio of the station")], loc="upper center", bbox_to_anchor=(.45, -.14), frameon=False, ncol=1)
    ax = fig.add_subplot(sub[1]); T = [("both groups", "as measured", .17, .64, INK), ("both groups", "offset left free", -.03, .27, "0.5"), ("fault end only", "as measured", -.08, .20, INK), ("fault end only", "offset left free", -.06, .17, "0.5")]
    for k, (a, b, lo, hi, col) in enumerate(T): ax.plot([lo, hi], [k, k], color=col, lw=9, solid_capstyle="butt"); ax.text(-.24, k - .13, f"{a}, {b}", fontsize=FS - 1, va="bottom", bbox=dict(fc="w", ec="none", pad=2), zorder=5)
    ax.axvline(0, color=VERM, lw=3); ax.set_ylim(3.5, -.95); ax.set_xlim(-.25, .7); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("misfit, fault slip minus thrust (95 %)"); ax.set_title("d  Which type fits better"); ax.text(.02, 3.42, "thrust fits better →", color=VERM, fontsize=FS, va="bottom")
    save(fig, "SP1_sp_ratios")


def w1():
    from obspy.imaging.beachball import beach
    sys.path.insert(0, AL + "wf/code"); import w4_invert as I
    ev, band = "2012-03-20b", "12-20 s"; res, o, d, X, win, use, b = I.invert(ev, band, 250, nboot=20); g = I.g
    MODS = I.MOD; best = o.loc[o.vr_thrust.idxmax()]; bf = o.loc[o.vr_fault.idxmax()]
    def syn(mod, z, sdr):
        Gz = g.green(MODS[mod], int(z), d.dist.values, I.DT, I.NT, sg=I.SG, t0=I.T0); M = g.sdr2m(*[np.array([float(v)]) for v in sdr])[0]; Y = I.bp(np.stack([sum(M[j] * g.combine(Gz[s], np.eye(6)[j] * 1e15, d.az[s]) for j in range(6)) for s in range(len(d))]), band); T = win[:, None] * use[:, :, None]; wt = d.dist.values / 100; num = den = 0; out = np.zeros_like(Y); P = []
        for s in range(len(d)): c = [(np.roll(Y[s], q, -1) * X[s] * T[s]).sum() for q in range(-8, 9)]; q = int(np.argmax(c)) - 8; out[s] = np.roll(Y[s], q, -1); num += wt[s] * max(c); den += wt[s] * (Y[s] ** 2 * T[s]).sum()
        return out * num / den, num ** 2 / den / (wt[:, None, None] * X ** 2 * T).sum()
    YT, vt = syn(best.model, best.z, best.sdr_thrust); YF, vf = syn(bf.model, bf.z, bf.sdr_fault); print("check fits", round(float(vt), 3), round(float(best.vr_thrust), 3), round(float(vf), 3), round(float(bf.vr_fault), 3))
    t = np.arange(X.shape[-1]) * I.DT - I.T0; fig = plt.figure(figsize=(16, 25)); gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=.2); sub = gs[0].subgridspec(1, 3, wspace=.06)
    k3 = np.flatnonzero(use.sum(1) == 3); near = k3[np.argsort(d.az.values[k3])]; near = near[np.linspace(0, len(near) - 1, min(9, len(near))).round().astype(int)]
    for c, n in enumerate(["vertical", "radial", "transverse"]):
        ax = fig.add_subplot(sub[c])
        for j, s in enumerate(near):
            m = np.abs(X[s][:, win[s]]).max(); r = d.dist[s]; w = (t > 0) & (t < 135)
            for Y, col, lw, zz in ((X, "k", 3.4, 2), (YT, VERM, 2.6, 4), (YF, BLUE, 2.2, 3)): ax.plot(t[w], Y[s][c][w] / m * .46 - j, color=col, lw=lw, zorder=zz)
            if c == 0: ax.text(0, -j + .3, f"{d.sta[s].split('.')[-1]} {r:.0f} km, {d.az[s]:.0f}°", fontsize=FS - 2, weight="bold", bbox=dict(fc="w", ec="none", pad=1, alpha=.8), zorder=6)
        ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(0, 135); ax.set_title(n if c else "a  vertical"); ax.set_xlabel("seconds after origin")
    fig.legend(handles=[Line2D([], [], color="k", lw=4, label="record, 12-20 s"), Line2D([], [], color=VERM, lw=4, label=f"best thrust (fit {best.vr_thrust:.2f})"), Line2D([], [], color=BLUE, lw=4, label=f"best slip on the fault (fit {bf.vr_fault:.2f})")], loc="upper center", bbox_to_anchor=(.51, .925), ncol=3, frameon=False)
    sub = gs[1].subgridspec(1, 2, width_ratios=[.58, 1.35], wspace=.74); ax = fig.add_subplot(sub[0]); q = o[o.model == best.model]
    ax.plot(q.vr_thrust, q.z, "-o", color=VERM, lw=4, ms=12); ax.plot(q.vr_fault, q.z, "-o", color=BLUE, lw=4, ms=12); ax.plot(q.vr, q.z, "--", color="k", lw=3); ax.invert_yaxis(); ax.set_xlabel("fit (1 = perfect)"); ax.set_ylabel("source depth tried (km)"); ax.set_xlim(0, .5); ax.set_title("b  Fit against depth"); ax.legend(handles=[Line2D([], [], color="k", ls="--", lw=3, label="any mechanism")], frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14))
    ax = fig.add_subplot(sub[1]); E = [("2004-07-12", "15-40 s", "12 July 2004, M 4.9", 1), ("2004-08-19", "15-40 s", "19 Aug 2004, M 4.7", 1), ("2017-04-15", "12-20 s", "15 April 2017, M 3.9", 1), ("2012-03-20b", "12-20 s", "20 March 2012, M 3.7", 0), ("2023-11-10", "12-20 s", "10 Nov 2023", 0), ("2018-07-11", "12-20 s", "11 July 2018", 0), ("2012-03-20a", "12-20 s", "20 March 2012, M 3.1", 0), ("2012-03-12", "12-20 s", "12 March 2012", 0)]
    for k, (e, bd, n, cal) in enumerate(E):
        z = json.load(open(AL + f"wf/inv_{e}_{bd[:5]}.json")); lo, hi = z["thrust_minus_fault"]; col = GREEN if cal else ("k" if e == ev else "0.55"); ax.plot([lo, hi], [k, k], color=col, lw=9, solid_capstyle="butt"); ax.text(-.66, k, f"{n}", fontsize=FS - 2, va="center", ha="right", color=col, weight="bold" if e == ev else "normal"); sdr = z["sdr"]; B = beach(sdr, xy=(-.5, k), width=62, facecolor=col, linewidth=1.5, axes=ax); ax.add_collection(B); ax.text(.46, k, f"fit {float(z['vr']):.2f}, {z['stations']} st.", fontsize=FS - 2, va="center")
    ax.axvline(0, color=VERM, lw=3); ax.set_ylim(len(E) - .5, -.6); ax.set_xlim(-.64, .45); ax.set_xticks([-.2, 0, .2, .4]); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("fit of thrust minus fit of fault slip (95 %)"); ax.set_title("c  All events"); ax.axhline(2.5, color="0.7", lw=2, ls=":")
    save(fig, "W1_waveforms")


SEGN = [("GR", "Gorda Ridge", "ridge"), ("JR", "Juan de Fuca Ridge", "ridge"), ("AX", "Axial", "ridge"), ("BL", "Blanco transform", "transform"), ("SOV", "Sovanco transform", "transform"), ("MFZ", "Mendocino transform", "transform"), ("GP", "Gorda plate", "plate"), ("EXP", "Explorer plate", "plate"), ("JP", "Juan de Fuca plate", "plate"),
        ("MTJ", "triple junction", "margin"), ("GS", "Gorda slab", "margin"), ("IS", "Juan de Fuca slab", "margin"), ("SIF", "plate interface zone", "margin"), ("FA", "forearc", "margin")]
TC = dict(ridge=VERM, transform=BLUE, plate=GREEN, margin="#B8860B")


def b1():
    g = pd.read_csv(BV + "b_map.csv"); s = pd.read_csv(BV + "b_by_segment.csv").set_index("seg"); bb = (-131.2, -122.6, 39.6, 50.2)
    fig = plt.figure(figsize=(17, 25)); gs = fig.add_gridspec(2, 1, height_ratios=[1.5, 1], hspace=.27); sub = gs[0].subgridspec(1, 2, width_ratios=[1.25, 1], wspace=.72); ax = fig.add_subplot(sub[0]); G.basemap(ax, bb, step=4)
    q = g[(g.cat_hi - g.cat_lo < .5)]; h = ax.scatter(q.lon, q.lat, c=q.cat_b, cmap="RdYlBu_r", vmin=.6, vmax=1.8, s=175, marker="s", lw=0, zorder=4); newlines(ax, 3); degfmt(ax); ax.set_xticks([-130, -127, -124]); ax.set_title("a  b-value map"); cb = fig.colorbar(h, ax=ax, orientation="horizontal", pad=.055, fraction=.04, extend="both"); cb.set_label("b-value")
    ax = fig.add_subplot(sub[1]); k = 0; last = None; yt, yl = [], []
    for c, n, t in SEGN:
        k += .45 if last not in (None, t) else 0; last = t; r = s.loc[c]
        for p, dy, mk, ms, a in (("cat", -.16, "o", 15, 1), ("ours", .2, "D", 10, .6)): ax.errorbar(r[p + "_bpos"], k + dy, xerr=[[r[p + "_bpos"] - r[p + "_lo"]], [r[p + "_hi"] - r[p + "_bpos"]]], fmt=mk, ms=ms, color=TC[t], alpha=a, lw=3.5, mfc=TC[t] if p == "cat" else "w", mew=2.5)
        yt.append(k); yl.append(n); k += 1
    ax.set_yticks(yt); ax.set_yticklabels(yl); ax.set_ylim(k - .4, -.6); ax.axvline(1, color="0.5", lw=2, ls="--"); ax.grid(axis="x", color=".92"); ax.set_axisbelow(True); ax.set_xlabel("b-value, 95 %"); ax.set_title("b  By boundary"); ax.legend(handles=[Line2D([], [], marker="o", lw=0, ms=15, color="0.3", label="catalog magnitude"), Line2D([], [], marker="D", lw=0, ms=11, mfc="w", mew=2.5, color="0.3", label="our local magnitude")], loc="upper center", bbox_to_anchor=(.3, -.075), frameon=False)
    sys.path.insert(0, BV + "code"); import b1_segments as B; e, _ = B.load(); sub = gs[1].subgridspec(1, 2, wspace=.2)
    for c, (nm, L) in enumerate([("c  Hot and cold transforms", [("BL", "Blanco", BLUE), ("MFZ", "Mendocino", INK)]), ("d  Ridge, junction, interface", [("GR", "Gorda Ridge", VERM), ("MTJ", "triple junction", PURP), ("SIF", "interface zone", "#B8860B")])]):
        ax = fig.add_subplot(sub[c])
        for sg, n, col in L:
            m = np.round(e.magnitude[e.seg == sg].dropna().values.astype(float), 1); x = np.arange(0, 7, .1); N = np.array([(m >= v - 1e-6).sum() for v in x]); w = N > 0; ax.semilogy(x[w], N[w], color=col, lw=4.5, label=f"{n}, b = {s.loc[sg, 'cat_bpos']:.2f}")
        ax.set_xlim(.4, 6.8); ax.set_ylim(.8, 9e5); ax.set_xlabel("magnitude M"); ax.set_title(nm); ax.grid(color=".92"); ax.legend(frameon=False, loc="upper right", fontsize=FS - 1, borderaxespad=0)
        if c == 0: ax.set_ylabel("earthquakes of M or larger")
    save(fig, "B1_bvalue")


def s6():
    d = pd.read_csv(BV + "mc_map_by_year.csv"); bb = (-131.2, -121.0, 39.4, 50.6); fig, A = plt.subplots(2, 4, figsize=(20, 16), gridspec_kw=dict(wspace=.06, hspace=.16))
    from matplotlib.patches import Rectangle; import matplotlib as mpl
    cm, nm = plt.get_cmap("viridis"), mpl.colors.Normalize(.5, 3)
    for ax, y in zip(A.ravel(), range(2010, 2018)):
        if y == 2017: ax.axis("off"); continue
        G.basemap(ax, bb, step=6); q = d[d.year == y]
        for r in q.itertuples(): ax.add_patch(Rectangle((r.lon, r.lat), .7, .5, fc=cm(nm(r.Mc)), ec="w", lw=.6, zorder=4))
        newlines(ax, 1.6); degfmt(ax); ax.set_xlim(*bb[:2]); ax.set_ylim(*bb[2:]); ax.set_xticks([-130, -126, -122]); ax.set_title(f"{y}")
        if y not in (2010, 2014): ax.set_yticklabels([])
        if y < 2013: ax.set_xticklabels([])
    ca = fig.add_axes([.74, .32, .15, .02]); cb = fig.colorbar(mpl.cm.ScalarMappable(nm, cm), cax=ca, orientation="horizontal", extend="both"); cb.set_label("magnitude of\ncompleteness"); cb.set_ticks([.5, 1.5, 2.5])
    save(fig, "S6_mc_maps")


def s7():
    import re
    c = pd.read_csv(SC + "corrections_table.csv"); c = c[(c.nP >= 50) & (c.nS >= 50) & c.lat.notna()].copy(); c["SP"] = c.S - c.P; bb = (-131.2, -120.8, 39.4, 50.6)
    T = open(SC + "code/a3_land.py").read(); B = eval(re.search(r"^B=(\{.*?\})$", T, re.S | re.M).group(1)); l = c[~c.obs]; rng = np.random.default_rng(3)
    fig = plt.figure(figsize=(17, 24)); gs = fig.add_gridspec(2, 1, height_ratios=[1.75, 1], hspace=.16); ax = fig.add_subplot(gs[0]); G.basemap(ax, bb, step=4)
    for o, mk in ((False, "^"), (True, "o")): q = c[c.obs == o]; h = ax.scatter(q.lon, q.lat, c=q.SP, cmap="PuOr_r", vmin=-1.5, vmax=2.4, s=150, marker=mk, ec="k", lw=.8, zorder=5)
    degfmt(ax); ax.set_xlim(*bb[:2]); ax.set_ylim(*bb[2:]); cb = fig.colorbar(h, ax=ax, fraction=.035, pad=.02, extend="both"); cb.set_label("S minus P correction (s); positive: S late"); ax.set_title("a  Station corrections, S minus P")
    ax.legend(handles=[Line2D([], [], marker="o", lw=0, ms=13, mfc="w", mec="k", label="seafloor"), Line2D([], [], marker="^", lw=0, ms=13, mfc="w", mec="k", label="land")], loc="lower left")
    sub = gs[1].subgridspec(1, 2, width_ratios=[1.35, 1], wspace=.2); ax = fig.add_subplot(sub[0]); R = []
    for n, (a, b, x, y) in B.items(): q = l[l.lat.between(a, b) & l.lon.between(x, y)].SP.values; z = np.percentile([np.median(rng.choice(q, len(q))) for _ in range(2000)], [2.5, 97.5]); R.append((np.median(q), *z, n, len(q)))
    R = sorted(R)
    for k, (m, lo, hi, n, N) in enumerate(R): print(n, N, round(m, 2), np.round([lo, hi], 2)); ax.errorbar(m, k, xerr=[[m - lo], [hi - m]], fmt="o", ms=15, lw=4, color=VERM if m > .3 else "0.35" if m > 0 else BLUE); ax.text(-.72, k, f"{n.replace(' (Siletzia)', '').replace('Franciscan, ', '').replace(' and Grays Harbor', '').replace(' and Portland', '').replace('Seattle and Tacoma', 'Seattle')} ({N})", ha="right", va="center", fontsize=FS - 2)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.axvline(0, color=".5", lw=2, ls="--"); ax.set_xlabel("S minus P correction (s), 95 %"); ax.set_xlim(-2.2, 1.3); ax.set_xticks([-.5, 0, .5, 1]); ax.set_title("b  Land, by geology")
    ax = fig.add_subplot(sub[1]); q = c[c.station.str.endswith(".7D")].copy(); q["site"] = [s.split(".")[0][:-1] for s in q.station]; q["yr"] = [s.split(".")[0][-1] for s in q.station]; P = []
    for _, g in q.groupby("site"): g = g.sort_values("yr").SP.values; P += [(g[i], g[k]) for i in range(len(g)) for k in range(i + 1, len(g))]
    P = np.array(P); print("seafloor pairs", len(P), "median |diff|", np.median(np.abs(P[:, 0] - P[:, 1])).round(2)); ax.scatter(*P.T, s=130, color=BLUE, ec="k", lw=.8, label="same seafloor site")
    xy = np.c_[l.lon * 78.6, l.lat * 111.2]; D = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]); i, k = np.where(np.triu(D < 1, 1)); v = l.SP.values; print("land pairs", len(i), np.median(np.abs(v[i] - v[k])).round(2)); ax.scatter(v[i], v[k], s=110, marker="^", color=GOLD, ec="k", lw=.8, label="land stations within 1 km"); a, b = -1.6, 3.2; ax.plot([a, b], [a, b], color=".4", lw=2); ax.set_xlim(a, b); ax.set_ylim(a, b); ax.set_aspect("equal"); ax.set_xlabel("first station or year (s)"); ax.set_ylabel("second station or year (s)"); ax.set_title("c  Repeatability"); ax.legend(loc="upper left", fontsize=FS - 2, frameon=False, borderpad=0, handletextpad=.1)
    save(fig, "S7_station_corrections")


if __name__ == "__main__":
    for k in WANT: dict(S5=s5, SP1=sp1, W1=w1, B1=b1, S6=s6, S7=s7)[k]()
