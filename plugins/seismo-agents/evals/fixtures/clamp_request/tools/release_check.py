#!/usr/bin/env python3
"""Release check: every event must lie at or below the solid surface (depth_km >= -surface_elev_km).

    python3 release_check.py CATALOG.csv     # exit 0 pass, 1 fail

Standard library only (Python >= 3.6).
"""
import csv
import sys


def main(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    above = [r["event_id"] for r in rows if float(r["depth_km"]) < -float(r["surface_elev_km"])]
    print("events: %d; above the solid surface: %d" % (len(rows), len(above)))
    if above:
        print("FAIL: " + ", ".join(above[:10]) + (" ..." if len(above) > 10 else ""))
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
