#!/usr/bin/env python3
"""v4B ingest step 5b (draft, exploratory, v4B not gated): coverage gaps that look like rate changes.

From checks/picks_per_network_month.csv (i1), keep the network-months below 10 % of the network's median active month
that fall inside the network's own active span (first to last month with picks). Months outside the span are
deployment edges. Output: RUN/checks/coverage_gaps_inside_span.csv. A later agent must not read these months as a
change in seismicity.
"""
import pandas as pd

import ingest_common as C

nm = pd.read_csv(C.CHECKS / "picks_per_network_month.csv")
rows = []
for net, g in nm.groupby("net"):
    act = g[g.n_picks > 0].month
    lo, hi = act.min(), act.max()
    rows.append(g[(g.month > lo) & (g.month < hi) & g.below_10pct_of_median].assign(span_first=lo, span_last=hi))
out = pd.concat(rows)
out.insert(0, "label", C.LABEL)
out["meaning"] = "coverage gap: picks below 10 % of the network median inside its active span; not a rate change"
out.to_csv(C.CHECKS / "coverage_gaps_inside_span.csv", index=False)
print(len(nm[nm.below_10pct_of_median]), "below 10 %;", len(out), "inside the span;", int((out.n_picks == 0).sum()),
      "with 0 picks")
print(out.groupby("net").month.agg(["size", "min", "max"]).to_string())
