"""Nature Geoscience layer over the paper style (workflow/08_figures/paper_style.py, figures v2, D-B114).

Everything else (colours, line weights, map furniture, relief, symbol-size law, colour checks) is paper_style; this
module only changes what the journal fixes:

  sizes   COL1 = 8.9 cm (single column), COL2 = 18.3 cm (double column), MAX_H = 24.7 cm
  type    one sans-serif family (Nimbus Sans = Helvetica metrics), 5.5 pt ticks and notes, 6.5 pt labels,
          7 pt bold lowercase panel letters (a, b, c)
  output  vector PDF with embedded fonts (TrueType/CFF, pdf.fonttype 42) and a 300 dpi PNG; widths checked against
          the two column widths, height against MAX_H
  stamps  placeholder stamp for panels that wait for the gate result (never a number that is not in a file)
  colour  Okabe-Ito categorical set for depth sources; a CVD check of every categorical pair used here and swatches of
          the Crameri maps under deuteranopia, protanopia, tritanopia and greyscale (paper_style method)

Import this module instead of paper_style: `import ngeo_style as S` gives every paper_style name with the journal
values applied.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

import paper_style as _P  # noqa: E402
from paper_style import *  # noqa: E402,F401,F403

# ------------------------------------------------------------------ journal sizes and type
COL1, COL2, MAX_H = 8.9, 18.3, 24.7
_P.COL1, _P.COL2, _P.MAX_H = COL1, COL2, MAX_H          # paper_style functions read these at call time
_P.FS.update({"small": 5.5, "base": 6.5, "title": 6.5, "letter": 7.0})
FS = _P.FS
DPI = _P.DPI

# Okabe-Ito (Wong 2011). ONE meaning per colour across the whole figure set (critique 2026-11-30):
#   near-black / greys   this study (our catalog)
#   blue  #0072B2        the independent ocean-bottom catalog (Niksejel & Zhang 2026), same events
#   sky blue #56B4E9     the same independent catalog, all its events (lighter member of the same family)
#   reddish purple       moment-tensor centroid depths (ComCat)
#   bluish green         published depth constraints (literature)
#   lajolla yellow-red   isotherms only (350, 600, 800 C)
# Faulting styles (Fig. 5 only) are drawn in greys with their own line style / marker, never in a source colour.
OKABE = {"black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
         "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}
SRC_COL = {"ours": "#1b1b1b", "ours_pairs": "#8a8a8a", "ind": OKABE["blue"], "ind_all": OKABE["skyblue"],
           "mt": OKABE["purple"], "lit": OKABE["green"],
           # legacy keys (coded build): every independent-catalog source in the blue family
           "niksejel": OKABE["blue"], "niksejel_cal": OKABE["blue"], "pop": OKABE["skyblue"],
           "geom": OKABE["skyblue"], "gong": "#6b6b6b"}
SRC_MK = {"ours": "o", "ours_pairs": "o", "ind": "D", "ind_all": "s", "geom": "^", "mt": "*", "lit": "P",
          "niksejel": "D", "niksejel_cal": "d", "pop": "s", "gong": "v"}
STYLE_GREY = {"strike-slip": "#1b1b1b", "oblique": "#9a9a9a", "normal": "#ffffff", "thrust": "#5c5c5c"}

# Publication build by default: no gate codes, no verdict banner, no provisional stamps. NGEO_CODED=1 gives the coded
# build for the coordinator (run labels, verdict banner, provisional tags), written to <out>/coded/.
import os as _os  # noqa: E402
CODED = _os.environ.get("NGEO_CODED", "") == "1"

# isotherm lines: 600 and 800 C in two lightness steps of one hue family (lajolla), half-space solid, GDH1 dashed
ISO_COL = {350.0: "#E3B33C", 600.0: "#D9763A", 800.0: "#8E2F23"}
ISO_LS = {"HSC": "-", "GDH1": (0, (3.2, 1.6))}
MODEL_LABEL = {"HSC": "half-space", "GDH1": "plate (GDH1)"}


def use():
    _P.use()
    import matplotlib.pyplot as plt
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": FS["base"],
                         "axes.labelsize": FS["base"], "axes.titlesize": FS["base"],
                         "xtick.labelsize": FS["small"], "ytick.labelsize": FS["small"],
                         "legend.fontsize": FS["small"], "legend.title_fontsize": FS["small"]})


def letter(ax, s, dx=-0.55, dy=0.12, fig=None):
    """Bold lowercase panel letter (Nature style)."""
    _P.letter(ax, s.lower(), dx=dx, dy=dy, fig=fig)


def save(fig, out, name):
    """name.pdf (vector, fonts embedded) and name.png (300 dpi). Width must be one of the journal widths."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    w, h = fig.get_size_inches() / _P.CM
    assert min(abs(w - COL1), abs(w - COL2)) < 0.05, f"{name}: width {w:.2f} cm is not {COL1} or {COL2} cm"
    assert h <= MAX_H + 0.05, f"{name}: {h:.1f} cm tall"
    fig.savefig(out / f"{name}.pdf", dpi=DPI, metadata={"Creator": "ngeo_gorda_figs.py"})
    fig.savefig(out / f"{name}.png", dpi=DPI)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return round(float(w), 2), round(float(h), 2)


# ------------------------------------------------------------------ placeholders for gate-dependent panels
AWAIT = "#B03A2E"


def stamp(ax, text="awaiting gate result", sub=None, alpha_bg=0.78, fs=None):
    """A clearly visible placeholder stamp over an axes: hatched veil and a boxed label (no number drawn)."""
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="white", alpha=alpha_bg, zorder=40,
                           edgecolor="none"))
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="none", hatch="////", edgecolor="#d9b3ae",
                           lw=0, zorder=40.5))
    s = text.upper() + (f"\n{sub}" if sub else "")
    ax.text(0.5, 0.5, s, transform=ax.transAxes, ha="center", va="center", fontsize=fs or FS["base"],
            fontweight="bold", color=AWAIT, zorder=41, linespacing=1.25,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=AWAIT, lw=0.8))


def provisional_tag(ax, text, x=0.99, y=0.99, ha="right", va="top"):
    """Small corner tag for panels drawn from gate tables that exist but whose verdict is not final."""
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=FS["small"], color=AWAIT, zorder=42,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=AWAIT, lw=0.5))


# ------------------------------------------------------------------ colour checks (paper_style / dataviz method)
def check_pairs(colours: dict, pairs=None):
    """Delta E (OKLab x 100) under normal vision and the worst of protan/deutan, and tritan, for colour pairs."""
    names = list(colours)
    pairs = pairs or list(itertools.combinations(names, 2))
    rows = []
    for a, b in pairs:
        ha, hb = colours[a], colours[b]
        rows.append(dict(a=a, b=b, normal=round(_P.delta_e(ha, hb), 1),
                         cvd=round(min(_P.delta_e(ha, hb, v) for v in ("protan", "deutan")), 1),
                         tritan=round(_P.delta_e(ha, hb, "tritan"), 1)))
    for r in rows:
        r["verdict"] = ("pass" if r["cvd"] >= 8 and r["normal"] >= 15 else
                        "floor (marker carries identity)" if r["cvd"] >= 6 else "below floor: marker/label carry identity")
    return rows


def cmap_cvd_png(path, maps):
    """Swatches of the colour maps used here under normal vision, deuteranopia, protanopia, tritanopia, greyscale."""
    import matplotlib.pyplot as plt
    use()
    views = _P.scm.VIEWS
    fig = _P.fig_cm(COL2, 1.0 + 0.55 * len(maps) * len(views) / 2.5)
    H = fig.get_size_inches()[1] / _P.CM
    rowh = (H - 0.8) / (len(maps) * len(views))
    k = 0
    for name, (cm, lab) in maps.items():
        for v in views:
            y = H - 0.5 - (k + 1) * rowh
            ax = _P.axes_cm(fig, 3.6, y + 0.03, 14.2, rowh - 0.06)
            rgb = cm(np.linspace(0, 1, 256))[:, :3]
            sim = _P.scm.simulate(rgb, v)
            ax.imshow(sim[None], aspect="auto", extent=[0, 1, 0, 1])
            ax.set_axis_off()
            fig.text(3.5 / COL2, (y + rowh / 2) / H, f"{lab} · {_P.scm.VIEW_LABEL[v]}", ha="right", va="center",
                     fontsize=FS["small"])
            k += 1
    fig.savefig(path, dpi=200)
    plt.close(fig)
