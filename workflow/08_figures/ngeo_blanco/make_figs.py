#!/usr/bin/env python3
"""Nature Geoscience figure set, storyline Blanco ("Clamping sets how an oceanic transform slips"), draft.

    python workflow/08_figures/ngeo_blanco/make_figs.py [--config ngeo_blanco.yaml] all
    python workflow/08_figures/ngeo_blanco/make_figs.py fig2 review       # some figures, then the page

Main figures (183 mm wide): fig1 geometry and classes; fig2 the gate test (D-B118 test 2, read from its outputs);
fig3 contrasting sequences; fig4 Blanco against the Mendocino transform (mechanisms, magnitude ordering).
Extended Data: ed1 class maps and basin extents; ed2 coverage, completeness and location check; ed3 power; ed4
controls and variants; ed5 secondary analyses. review: the self-contained review page (images embedded).
Outputs: <out>/<name>.pdf, .png (300 dpi), web/<name>.jpg, manifest.json, review.html.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ngeo_style as N  # noqa: E402
import data as D  # noqa: E402

FIGURES = {"fig1": "f1_geometry", "fig2": "f2_test", "fig3": "f3_sequences", "fig4": "f4_transforms",
           "ed": "ed_figs"}
ORDER = ["palette", *FIGURES, "review"]


def manifest_update(out, entries):
    f = Path(out) / "manifest.json"
    m = json.loads(f.read_text()) if f.exists() else {}
    for e in entries:
        e["built"] = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        m[e["name"]] = e
    f.write_text(json.dumps(m, indent=1, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "ngeo_blanco.yaml"))
    ap.add_argument("figures", nargs="+", choices=ORDER + ["all"])
    a = ap.parse_args(argv)
    cfg = D.load_config(a.config)
    N.use()
    names = ORDER if "all" in a.figures else a.figures
    Path(cfg["out"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["cache"]).mkdir(parents=True, exist_ok=True)
    for n in names:
        t0 = time.time()
        print(f"== {n} {datetime.now():%H:%M:%S}", flush=True)
        if n == "palette":
            chk = N.check_palettes()
            N.dump(chk, Path(cfg["out"]) / "palette_check.json")
            continue
        if n == "review":
            import review
            review.make(cfg)
            continue
        mod = importlib.import_module(FIGURES[n])
        ent = mod.make(cfg)
        manifest_update(cfg["out"], ent)
        print(f"   {n}: {time.time() - t0:.0f} s; " + ", ".join(f"{e['name']} {e.get('size_mm', '')} mm "
                                                         f"[{e.get('status')}]" for e in ent), flush=True)


if __name__ == "__main__":
    main()
