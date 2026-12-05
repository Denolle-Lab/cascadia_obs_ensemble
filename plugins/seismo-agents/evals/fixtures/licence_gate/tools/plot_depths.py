# SPDX-License-Identifier: MIT
# Copyright (c) 2026 the toyproject authors
"""Plot depth histograms from a catalog CSV (depth_km column)."""
import csv
import sys


def main(path):
    with open(path) as f:
        depths = [float(r["depth_km"]) for r in csv.DictReader(f)]
    for lo in range(0, 40, 2):
        n = sum(lo <= d < lo + 2 for d in depths)
        print("%2d-%2d km %s" % (lo, lo + 2, "#" * n))


if __name__ == "__main__":
    main(sys.argv[1])
