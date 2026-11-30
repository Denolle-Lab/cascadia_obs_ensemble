"""Nature Geoscience layer on the paper style (paper_style.py): sizes, panel letters, the class palette of the Blanco
test, a strip map in a transform frame, rotated beachballs, placeholders and output.

  sizes      89 mm (one column) and 183 mm (two columns), at most 247 mm tall (Nature Geoscience final sizes)
  type       paper_style fonts (Helvetica metrics), 6 pt ticks and notes, 7 pt labels, 8 pt bold lowercase letters
  classes    the pre-registered geometry classes of the Blanco gate (RULES.md 4.2): R releasing, N non-releasing,
             X excluded (EBD); Okabe-Ito vermillion, blue and grey, each with its own marker
  mechanisms Frohlich (1992) classes of ComCat moment tensors: normal, strike-slip, thrust, oblique (sky blue, near
             black, Tol purple, yellow; worst protan/deutan Delta E 21.8) with their own glyphs (v, P, ^, X), so no
             glyph or colour is shared with the geometry classes (o, s, D)
  ink        secondary text #4a4a4a (darker than paper_style INK2, legible at 6 pt in print)
  strip map  StripMap: map axes in the (s, u) frame of a transform (pbv2_common.Section, azimuthal equidistant):
             1 km = 1 km on both axes, west on the left, a north arrow from the local meridian and a km scale bar
  output     save(): vector PDF (TrueType fonts embedded, dense layers rasterised at 300 dpi), 300 dpi PNG and a web
             JPEG for the review page
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "11_paper_plan"))
import paper_style as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# ------------------------------------------------------------------ Nature Geoscience sizes
S.COL1, S.COL2, S.MAX_H = 8.9, 18.3, 24.7
COL1, COL2, MAX_H = S.COL1, S.COL2, S.MAX_H
S.INK2 = "#4a4a4a"                       # secondary text: darker than the paper default (#5c5c5c) for 6 pt in print
FS, LW, INK, INK2, GRID = S.FS, S.LW, S.INK, S.INK2, S.GRID

# ------------------------------------------------------------------ categories
CLS_ORDER = ["R", "N", "X"]
CLS_COL = {"R": "#D55E00", "N": "#0072B2", "X": "#8F8F8F"}
CLS_MK = {"R": "o", "N": "s", "X": "D"}
CLS_LABEL = {"R": "releasing step-over", "N": "non-releasing", "X": "excluded (disputed)"}
CLS_SHORT = {"R": "releasing", "N": "non-releasing", "X": "excluded"}
FRO_ORDER = ["normal", "strike-slip", "thrust", "oblique"]
FRO_COL = {"normal": "#56B4E9", "strike-slip": "#1b1b1b", "thrust": "#AA3377", "oblique": "#F0E442"}
FRO_MK = {"normal": "v", "strike-slip": "P", "thrust": "^", "oblique": "X"}
FRO_EC = {"normal": "#1b1b1b", "strike-slip": "white", "thrust": "white", "oblique": "#1b1b1b"}
SWARM_COL, OTHER_COL = "#F0E442", "#2a2a2a"     # events in swarm families / all other events (strip map)
NET_STYLE = {"X9": dict(marker="^", mfc=INK, mec="white", label="OBS, 2012-2013 deployment"),
             "Z5": dict(marker="^", mfc="white", mec=INK, label="OBS, 2013-2015 deployment"),
             "7D": dict(marker="v", mfc="#bdbdbd", mec="#6a6a6a", label="Cascadia Initiative OBS")}
DEPLOY = {"X9": "2012-2013 deployment", "Z5": "2013-2015 deployment"}
ZONE_NAME = {"GD": "Gorda Depression", "CAS": "Cascadia Depression", "SUR": "Surveyor Depression",
             "EBD": "East Blanco Depression", "WBD": "West Blanco Depression"}
PLACEHOLDER = "awaiting gate result"


def use():
    S.use()


def letter(ax, s, dx=-0.55, dy=0.12, fig=None):
    """Bold lowercase panel letter (8 pt) above the top-left corner of the axes."""
    S.letter(ax, s.lower(), dx=dx, dy=dy, fig=fig)


def fig_cm(w, h):
    assert h <= MAX_H + 1e-6, f"height {h} cm > {MAX_H} cm"
    return plt.figure(figsize=(w * S.CM, h * S.CM))


axes_cm = S.axes_cm


def cls_handles(classes=("R", "N", "X"), ms=4.2, labels=None):
    return [Line2D([], [], ls="", marker=CLS_MK[c], ms=ms, mfc=CLS_COL[c], mec="white", mew=0.4,
                   label=(labels or CLS_LABEL)[c]) for c in classes]


def fro_handles(ms=4.0):
    return [Line2D([], [], ls="", marker=FRO_MK[c], ms=ms, mfc=FRO_COL[c], mec=FRO_EC[c], mew=0.4, label=c)
            for c in FRO_ORDER]


def size_key(ax, x, y, ns=(30, 100, 300, 1000), area=lambda n: 4 + 0.11 * n, title="events per bin", dx=0.05,
             marker="o", color="#9a9a9a"):
    """Key for scatter symbols whose area grows with a count: title at (x, y) (axes fraction), the symbols in a row
    below it, each count under its symbol."""
    ax.text(x, y, title, transform=ax.transAxes, fontsize=FS["small"], ha="left", va="bottom", color=INK,
            path_effects=S.halo(1.4), zorder=30)
    hcm = ax.get_position().height * ax.figure.get_size_inches()[1] * 2.54
    dmax = np.sqrt(area(max(ns))) / 72 * 2.54 / hcm                 # largest diameter, axes fraction (vertical)
    yc = y - 0.02 - 0.5 * dmax
    for i, n in enumerate(ns):
        xx = x + 0.015 + i * dx
        ax.scatter([xx], [yc], s=area(n), marker=marker, c=color, edgecolors="white", linewidths=0.3,
                   transform=ax.transAxes, clip_on=False, zorder=30)
        ax.text(xx, yc - 0.5 * dmax - 0.015, f"{n:g}", transform=ax.transAxes, fontsize=FS["small"], ha="center",
                va="top", color=INK, path_effects=S.halo(1.4), zorder=31)


def check_palettes():
    """Dataviz checks (paper_style.delta_e: OKLab Delta E x 100, Machado 2009 dichromacy) on the class and mechanism
    palettes: worst pair under protanopia/deuteranopia, under tritanopia and in normal vision."""
    out = {}
    for name, pal in (("geometry classes", CLS_COL), ("mechanism classes", FRO_COL),
                      ("swarm / other events", {"swarm": SWARM_COL, "other": OTHER_COL})):
        keys = list(pal)
        pairs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]]
        cvd = min((min(S.delta_e(pal[a], pal[b], v) for v in ("protan", "deutan")), a, b) for a, b in pairs)
        tri = min((S.delta_e(pal[a], pal[b], "tritan"), a, b) for a, b in pairs)
        nv = min((S.delta_e(pal[a], pal[b]), a, b) for a, b in pairs)
        out[name] = dict(colours=pal, cvd=round(cvd[0], 1), cvd_pair=f"{cvd[1]} / {cvd[2]}", tritan=round(tri[0], 1),
                         tritan_pair=f"{tri[1]} / {tri[2]}", normal=round(nv[0], 1), normal_pair=f"{nv[1]} / {nv[2]}",
                         verdict="pass" if cvd[0] >= 8 and nv[0] >= 15 else
                         "floor: marker carries identity" if cvd[0] >= 6 else "below floor: marker carries identity")
    return out


# ------------------------------------------------------------------ placeholders and stamps
def placeholder(ax, what, path=None, fs=None):
    """A hatched box stamped 'awaiting gate result' with the planned input."""
    ax.set_facecolor("#f4f4f2")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="none", edgecolor="#b5b5b5",
                               hatch="////", lw=0, zorder=0))
    ax.text(0.5, 0.56, PLACEHOLDER.upper(), transform=ax.transAxes, ha="center", va="center",
            fontsize=FS["base"], fontweight="bold", color="#8a4b00", path_effects=S.halo(2.5, "#f4f4f2"))
    t = what + (f"\n{Path(path).name}" if path else "")
    ax.text(0.5, 0.40, t, transform=ax.transAxes, ha="center", va="top", fontsize=fs or FS["small"], color=INK2,
            path_effects=S.halo(2.0, "#f4f4f2"))
    ax.set_xticks([])
    ax.set_yticks([])


# ------------------------------------------------------------------ strip map in a transform frame
class StripMap:
    """Map axes in the (s, u) frame of a pbv2_common.Section: x = s (km along p0 -> p1), y = u (km across, + north).
    invert=True puts the larger s on the left (Blanco: s grows westward). Equal aspect, so 1 km is the same length on
    both axes and the frame is a rotation of map view (no mirror: + y is 90 degrees counter-clockwise of + x)."""

    def __init__(self, ax, sec, srange, urange, invert=False):
        self.ax, self.sec, self.inv = ax, sec, invert
        ax.set_xlim(srange[::-1] if invert else srange)
        ax.set_ylim(urange)
        ax.set_aspect(1.0)
        S.boxed(ax)

    def su(self, lon, lat):
        return self.sec.su(np.asarray(lon, float), np.asarray(lat, float))

    def up_azimuth(self, lon, lat):
        """Azimuth (degrees from north, clockwise) of the plot's 'up' direction at (lon, lat)."""
        s0, u0 = self.su(lon, lat)
        s1, u1 = self.su(lon, np.asarray(lat) + 0.02)                  # a step north
        ds, du = np.asarray(s1) - s0, np.asarray(u1) - u0
        if self.inv:
            ds = -ds                                                   # plot x grows with - s
        ang_north_from_up = np.degrees(np.arctan2(ds, du))             # clockwise from plot up to north
        return (-ang_north_from_up) % 360

    def relief(self, s, u, z, cmap, vmin, vmax, ve=6.0, strength=0.55, zorder=0.2, alpha=1.0):
        from matplotlib.colors import LightSource, Normalize
        ls = LightSource(azdeg=315, altdeg=40)
        zz = np.where(np.isfinite(z), z, np.nanmedian(z))
        ds = (s[1] - s[0]) * 1000.0
        du = (u[1] - u[0]) * 1000.0
        rgb = cmap(Normalize(vmin, vmax)(zz))[..., :3]
        hs = ls.hillshade(zz, vert_exag=ve, dx=ds, dy=du, fraction=1.0)
        shade = 1.0 - strength * (1.0 - hs)
        shade = shade / np.percentile(shade, 70)
        img = np.clip(rgb * shade[..., None], 0, 1)
        img = np.where(np.isfinite(z)[..., None], img, 1.0)
        ext = [s[0], s[-1], u[0], u[-1]]
        self.ax.imshow(img, extent=ext, origin="lower", interpolation="bilinear", zorder=zorder, aspect="auto",
                       rasterized=True, alpha=alpha)
        xl, yl = self.ax.get_xlim(), self.ax.get_ylim()
        self.ax.set_xlim(xl)
        self.ax.set_ylim(yl)

    def north(self, s, u, lon_lat, size_cm=0.42, fs=None):
        """North arrow at (s, u), pointing to the local meridian of lon_lat."""
        ax = self.ax
        az_up = float(self.up_azimuth(*lon_lat))
        a = np.radians(-az_up)                                         # rotation of north from plot up (clockwise +)
        H = ax.get_position().height * ax.figure.get_size_inches()[1] * 2.54
        L = size_cm / H * abs(ax.get_ylim()[1] - ax.get_ylim()[0])
        sx = -1.0 if self.inv else 1.0
        dx, dy = sx * L * np.sin(a), L * np.cos(a)
        ax.annotate("", xy=(s + dx, u + dy), xytext=(s, u), zorder=25,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.22", lw=0.7, color=INK,
                                    shrinkA=0, shrinkB=0, path_effects=S.halo(1.6)))
        ax.text(s + dx * 1.3, u + dy * 1.3, "N", ha="center", va="center", fontsize=fs or FS["small"],
                fontweight="bold", zorder=25, path_effects=S.halo(1.4))

    def scalebar(self, s, u, km, h_cm=0.07, fs=None):
        ax = self.ax
        H = ax.get_position().height * ax.figure.get_size_inches()[1] * 2.54
        hh = h_cm / H * abs(ax.get_ylim()[1] - ax.get_ylim()[0])
        sx = -1.0 if self.inv else 1.0
        for i in range(2):
            x0 = s + sx * i * km / 2
            ax.add_patch(plt.Rectangle((min(x0, x0 + sx * km / 2), u), km / 2, hh, facecolor=INK if i == 0 else "white",
                                       edgecolor=INK, lw=0.4, zorder=25))
        for xx, t in ((s, "0"), (s + sx * km, f"{km:g} km")):
            ax.text(xx, u + hh * 1.7, t, ha="center", va="bottom", fontsize=fs or FS["small"], zorder=25,
                    path_effects=S.halo(1.4))

    def beachball(self, mt6, lon, lat, s, u, width_km, facecolor, zorder=9, lw=0.3):
        """A moment-tensor beachball at (s, u), rotated into the frame (strike measured from the plot's up)."""
        from obspy.imaging.beachball import beach, mt2plane
        from obspy.imaging.beachball import MomentTensor
        az_up = float(self.up_azimuth(lon, lat))
        mt = MomentTensor(*mt6, 26)
        try:
            # rotate the tensor about the vertical axis: strike' = strike - az_up (+ mirror when x is inverted? no:
            # the frame is a proper rotation, see the class docstring)
            np1 = mt2plane(mt)
            fm = [(np1.strike - az_up) % 360, np1.dip, np1.rake]
            b = beach(fm, xy=(s, u), width=width_km, linewidth=lw, facecolor=facecolor, edgecolor="#2a2a2a",
                      zorder=zorder)
        except Exception:  # noqa: BLE001
            return None
        self.ax.add_collection(b)
        return b


def su_grid(sec, srange, urange, step, tiles, mosaic=None, cache=None):
    """Bathymetry (m) on a regular (s, u) grid of a transform frame: GMRT 'med' tiles (bilinear), the paper GMRT
    mosaic where no tile covers a node. Cached as npz."""
    if cache is not None and Path(cache).exists():
        d = np.load(cache)
        return d["s"], d["u"], d["z"]
    import xarray as xr
    from scipy.interpolate import RegularGridInterpolator
    s = np.arange(srange[0], srange[1] + 1e-9, step)
    u = np.arange(urange[0], urange[1] + 1e-9, step)
    SS, UU = np.meshgrid(s, u)
    lon, lat = sec.lonlat(SS.ravel(), UU.ravel())
    lon, lat = np.asarray(lon), np.asarray(lat)
    z = np.full(lon.shape, np.nan)
    for t in tiles:
        ds = xr.open_dataset(t)
        v = ds[list(ds.data_vars)[0]]
        tl, ta, zz = v.lon.values, v.lat.values, v.values.astype("float32")
        if ta[0] > ta[-1]:
            ta, zz = ta[::-1], zz[::-1]
        f = RegularGridInterpolator((ta, tl), zz, bounds_error=False, fill_value=np.nan)
        m = np.isnan(z) & (lon >= tl[0]) & (lon <= tl[-1]) & (lat >= ta[0]) & (lat <= ta[-1])
        z[m] = f(np.c_[lat[m], lon[m]])
    if mosaic is not None and np.isnan(z).any():
        f = RegularGridInterpolator((mosaic.lat, mosaic.lon), mosaic.z, bounds_error=False, fill_value=np.nan)
        m = np.isnan(z)
        z[m] = f(np.c_[lat[m], lon[m]])
    z = z.reshape(SS.shape)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, s=s, u=u, z=z)
    return s, u, z


# ------------------------------------------------------------------ output
def save(fig, out, name, web_px=1800):
    """name.pdf (vector, TrueType fonts embedded, rasterised layers at 300 dpi), name.png (300 dpi) and
    web/name.jpg (web size, for the review page). Returns the size in cm."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    w, h = fig.get_size_inches() / S.CM
    assert h <= MAX_H + 0.05 and w <= COL2 + 0.05, f"{name}: {w:.1f} x {h:.1f} cm"
    fig.savefig(out / f"{name}.pdf", dpi=S.DPI, metadata={"Creator": "ngeo_blanco figures"})
    fig.savefig(out / f"{name}.png", dpi=S.DPI)
    (out / "web").mkdir(exist_ok=True)
    fig.savefig(out / "web" / f"{name}.jpg", dpi=web_px / fig.get_size_inches()[0],
                pil_kwargs={"quality": 88, "optimize": True})
    plt.close(fig)
    return round(float(w * 10), 1), round(float(h * 10), 1)          # mm


def pdf_fonts(path):
    """Font names and embedding flags in a PDF (pdffonts if available)."""
    import subprocess
    try:
        r = subprocess.run(["pdffonts", str(path)], capture_output=True, text=True, timeout=20)
        rows = [ln.split() for ln in r.stdout.splitlines()[2:] if ln.strip()]
        return [dict(name=x[0], emb=x[-5] if len(x) >= 5 else "?") for x in rows]
    except Exception:  # noqa: BLE001
        return []


def dump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=str))
