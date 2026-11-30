#!/usr/bin/env python3
"""Nature Geoscience figure set, storyline Gorda: "A young oceanic plate breaks below its thermal limit" (D-B118).

    python workflow/08_figures/ngeo_gorda/ngeo_gorda_figs.py [--config ngeo_gorda.yaml] all
    python workflow/08_figures/ngeo_gorda/ngeo_gorda_figs.py fig3 ed3 review     # after the gate verdict

Main figures (183 mm or 89 mm wide, fonts 5.5-7 pt, lowercase bold panel letters, vector PDF + 300 dpi PNG):
    fig1  setting: plate age, boundaries, GP/MFZ seismicity, stations, plate motions; depth relative to 800 C
    fig2  depth sections 1-1', 2-2', 3-3' with the 600 and 800 C isotherms (95 % band), D90 per bin, and the
          independent depths of the same events as sea-level-to-seafloor bars
    fig3  independent depths: ECDFs of depth minus the 800 C isotherm, paired offsets, the test statistic per depth
          source (plain words), moment-tensor offsets (gate tables, read only)
    fig4  base of seismicity against plate age (>= 0.3 Myr) with literature ranges; temperature at D90
    fig5  SHmax of the tensors (map, roses) and the strength of 3-5 Myr lithosphere against the base of seismicity
Extended Data:
    ed1   cooling-model, isotherm and velocity-level variants per segment
    ed2   independent catalog: pairs, false matches, Blanco calibration
    ed3   every depth source and control of the test, plain labels
    ed4   GP and MFZ seismicity through time, D90 per deployment year, OBS coverage
    ed5   moment-tensor centroid depths (quantised depth grids, offsets, centroid vs isotherm)
    ed6   direct depth evidence: near-OBS waveforms and S - P depths, synthetic depth recovery
    ed7   full age range including the ridge-axis bins
    ed8   secondary sources, transform geotherm choice, D90 against nearest-station distance
    palette, fonts, review   CVD checks; embedded-font check; the self-contained review page (review.html)
Coded build for the coordinator (gate run labels, verdict banner): NGEO_CODED=1 ... fig3 ed3 -> <out>/coded/.

Outputs in `out` (ngeo_gorda.yaml): <name>.pdf, <name>.png, manifest.json, review.html. Gate tables are read only;
a missing table gives a stamped placeholder ("awaiting gate result"); rerun after the verdict.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import ngeo_style as S  # noqa: E402

FIGURES = {"fig1": "f1_setting", "fig2": "f2_sections", "fig3": "f3_test", "fig4": "f4_age", "fig5": "f5_stress",
           "ed1": "ed1_variants", "ed2": "ed2_calibration", "ed3": "ed3_controls", "ed4": "ed4_time",
           "ed5": "ed5_mt", "ed6": "ed6_depth_evidence", "ed7": "ed7_age_full", "ed8": "ed8_sources"}
ORDER = ["palette", *FIGURES, "fonts", "review"]


def manifest_update(out, entries):
    f = Path(out) / "manifest.json"
    m = json.loads(f.read_text()) if f.exists() else {}
    for e in entries:
        e["built"] = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        m[e["name"]] = e
    f.write_text(json.dumps(m, indent=1, default=str))


def run_palette(cfg):
    out = Path(cfg["out"])
    maps = {"age": (S.scm.scm_cmap("batlow", lo=0.0, hi=0.92), "batlow (plate age)"),
            "dz": (S.scm.scm_cmap("vik"), "vik (depth relative to 800 °C; Fig. 1b uses -6 to +21 km)"),
            "time": (S.scm.scm_cmap("lipari", lo=0.05, hi=0.92), "lipari (time)")}
    S.cmap_cvd_png(out / "palette_cvd.png", maps)
    chk = dict(sources=S.check_pairs({k: S.SRC_COL[k] for k in ("ours", "ours_pairs", "ind", "ind_all", "mt",
                                                                 "lit")}),
               isotherms=S.check_pairs({f"{int(k)} C": v for k, v in S.ISO_COL.items()}),
               types=S.check_palette())
    (out / "palette_check.json").write_text(json.dumps(chk, indent=1))
    return [dict(name="palette", kind="asset", files=["palette_cvd.png"], check=chk)]


def run_fonts(cfg):
    """Fonts of every PDF (PyMuPDF): name, type, embedded; written to <out>/pdffonts.txt for the review page."""
    import pymupdf
    out = Path(cfg["out"])
    lines, bad = [], 0
    for p in sorted(out.glob("*.pdf")):
        doc = pymupdf.open(p)
        fonts = {}
        for page in doc:
            for f in page.get_fonts(full=True):
                # (xref, ext, type, basefont, name, encoding, referencer); ext '' or 'n/a' = not embedded
                fonts[f[3]] = (f[2], f[1] not in ("", "n/a"))
        for name, (typ, emb) in sorted(fonts.items()):
            lines.append(f"{p.name:34s} {name:40s} {typ:10s} embedded={'yes' if emb else 'NO'}")
            bad += 0 if emb else 1
    (out / "pdffonts.txt").write_text("\n".join(lines) + f"\nnot embedded: {bad}\n")
    return [dict(name="fonts", kind="asset", files=["pdffonts.txt"], not_embedded=bad)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "ngeo_gorda.yaml"))
    ap.add_argument("figures", nargs="+", choices=ORDER + ["all"])
    a = ap.parse_args(argv)
    cfg = C.load_config(a.config)
    if S.CODED:                      # coordinator build: gate run labels, verdict banner, provisional tags
        cfg["out"] = str(Path(cfg["out"]) / "coded")
        FIGURES.update({"fig3": "f3_test_coded", "ed3": "ed3_controls_coded"})
    S.use()
    names = ORDER if "all" in a.figures else a.figures
    Path(cfg["out"]).mkdir(parents=True, exist_ok=True)
    for n in names:
        t0 = time.time()
        print(f"== {n} {datetime.now():%H:%M:%S}", flush=True)
        if n == "palette":
            ent = run_palette(cfg)
        elif n == "fonts":
            ent = run_fonts(cfg)
        elif n == "review":
            import review
            review.make(cfg)
            continue
        else:
            mod = importlib.import_module(FIGURES[n])
            ent = mod.make(cfg)
        manifest_update(cfg["out"], ent)
        print(f"   {n}: {time.time() - t0:.0f} s; " + ", ".join(f"{e['name']} {e.get('size_cm', '')} "
                                                            f"{e.get('status', '')}" for e in ent), flush=True)


if __name__ == "__main__":
    main()
