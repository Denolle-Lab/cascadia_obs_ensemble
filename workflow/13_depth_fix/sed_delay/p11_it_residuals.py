"""P1 (track P): per station-phase median residual of the production v6.3 relocation passes, to label the station
terms. PRIVATE run folder only (the picks rest on an unpublished association).

The production static terms (run/v63/terms/station_terms.csv, used in f03_terms_by_class.csv) are it0 static terms
(b4_v6_relocate.log: "static terms from it0"). This reads the NonLinLoc hyp files of one pass (LOCATED events only)
and writes, per station and phase, the count, the median residual (Res = observed - predicted - Tcorr) and the
median of the applied correction Tcorr, so that a measured delay can be set against the it0 static term and against
what is left after the last pass (it2).

Usage: python p11_it_residuals.py --it it2 --dest <csv> [--root /wd4/mdenolle_v63_v052/run/v63]
"""
import argparse
import collections
import glob
import json
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--it", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--root", default="/wd4/mdenolle_v63_v052/run/v63")
    a = ap.parse_args()
    res = collections.defaultdict(list)
    tc = collections.defaultdict(list)
    n_loc = n_other = n_files = 0
    for f in sorted(glob.glob(os.path.join(a.root, a.it, "hyp", "*.hyp"))):
        n_files += 1
        located = inph = False
        with open(f) as fh:
            for line in fh:
                if line.startswith("NLLOC "):
                    located = '"LOCATED"' in line
                    n_loc += located
                    n_other += not located
                elif line.startswith("PHASE "):
                    inph = True
                elif line.startswith("END_PHASE"):
                    inph = False
                elif inph and located:
                    w = line.split()
                    g = w.index(">")
                    key = (w[0], w[4])
                    res[key].append(float(w[g + 2]))
                    tc[key].append(float(w[-2]))
    rows = []
    for (sta, ph), v in res.items():
        v = np.asarray(v)
        rows.append(dict(sta=sta, phase=ph, n=len(v), res_med_s=float(np.median(v)),
                         res_mad_s=float(np.median(np.abs(v - np.median(v)))),
                         tcorr_med_s=float(np.median(tc[(sta, ph)]))))
    O = pd.DataFrame(rows).sort_values(["sta", "phase"])
    os.makedirs(os.path.dirname(a.dest), exist_ok=True)
    O.to_csv(a.dest, index=False, float_format="%.4f")
    print(json.dumps({"it": a.it, "files": n_files, "located": n_loc, "not_located": n_other,
                      "station_phases": len(O), "dest": a.dest}))


if __name__ == "__main__":
    main()
