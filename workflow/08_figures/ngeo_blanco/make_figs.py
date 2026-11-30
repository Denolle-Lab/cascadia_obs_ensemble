#!/usr/bin/env python3
"""Blanco figure set in Nature Geoscience format, revised after the Blanco bends test (D-B118 test 2) returned
INCONCLUSIVE, low power: a Methods and Extended Data package plus one main-text candidate.

    python workflow/08_figures/ngeo_blanco/make_figs.py [--config ngeo_blanco.yaml] all
    python workflow/08_figures/ngeo_blanco/make_figs.py ed4 review       # some figures, then the page

main  main-text candidate: swarm share by plate-boundary segment (segment tables, outcome-independent of the test)
ed1   Blanco geometry and the pre-registered classes            ed2   class maps of every check and variant
ed3   coverage, completeness, location                          ed4   the pre-registered test (read from its outputs)
ed5   checks, controls and class variants (labelled)            ed6   power, pre-registered and post hoc
ed7   post hoc: east-west structure and the two deployments     ed8   example sequences
ed9   moment tensors of the Blanco and Mendocino transforms     ed10  secondary analyses
review: the self-contained review page (images embedded).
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

FIGURES = {"main": "main_segments", "ed1": "ed_geometry", "ed4": "ed_test", "ed7": "ed_posthoc",
           "ed8": "ed_sequences", "ed9": "ed_mechanisms", "ed": "ed_figs"}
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
