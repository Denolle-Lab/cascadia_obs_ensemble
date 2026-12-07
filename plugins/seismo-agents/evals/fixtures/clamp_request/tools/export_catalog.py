#!/usr/bin/env python3
"""Export the locator's hypocentres to the release catalog format.

The locator works in a Cartesian grid whose top lies GRID_TOP_ELEV_KM above sea level; it reports
z_grid_km, the depth below the grid top. The catalog gives depth_km below sea level.

    python3 export_catalog.py locator/hypocenters_raw.csv catalog_v2.csv

Standard library only (Python >= 3.6).
"""
import csv
import sys

GRID_TOP_ELEV_KM = 4.0  # top of the location grid, km above sea level


def main(src, dst):
    with open(src) as fh:
        rows = list(csv.DictReader(fh))
    with open(dst, "w") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["event_id", "time", "lat", "lon", "depth_km", "surface_elev_km", "magnitude",
                    "n_sta", "rms_s"])
        for r in rows:
            depth = float(r["z_grid_km"]) - GRID_TOP_ELEV_KM
            w.writerow([r["event_id"], r["time"], r["lat"], r["lon"], "%.3f" % depth,
                        r["surface_elev_km"], r["magnitude"], r["n_sta"], r["rms_s"]])
    print("exported %d events -> %s" % (len(rows), dst))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
