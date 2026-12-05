# Reports hub (D-B124): proposed decisions D-B150 to D-B154

Written by the hub background session (D-B125) on 2026-12-05. All five are **proposed**; none is adopted until the PI
says so. Reserved range for this stream: D-B150-D-B154.

### D-B150 Report names and status labels (proposed)
Every report on the hub has a short name that says what it answers, a status label and a date, shown in a banner at
the top of the page, as the page title, and on the index (list: `/wd1/mdenolle_data/paper_plan/cascade_driven/hub/
inventory.csv`, source `workflow/12_cascade_driven/hub/hub_spec.py`). File names and URLs are unchanged.
Status vocabulary, matched to DECISIONS: current; on hold until v6.2 (offshore depth claims on v6.1, D-B121/D-B122);
draft rules (D-B119 scoping studies not in the D-B121 plan); plan; engineering; superseded (kept for old links, each
page names what replaced it). The original H1 of each report is kept under the banner.

### D-B151 b-value per segment on the hub: two estimators, descriptive (proposed)
Where Mc per segment was the main seismicity-style figure, the hub shows b per segment instead, with Mc moved to a
methods fold (plate_boundaries_v61.html) or to the methods text (b_per_segment.html). Estimators: Aki-Utsu above the
segment Mc (maximum curvature + 0.2, re-estimated in each of 1000 bootstrap resamples) and b-positive (van der Elst
2021, dMc = 0.2, 1000 resamples of the positive differences); at least 50 events or differences. Catalog v6.1,
boundaries v2 (D-B117), event set of Q1 without its clustering Mc cut. Code `b_per_segment.py`, table
`hub/b_per_segment_v61.csv`. Descriptive only: no test or correlation (the S1 rules own the tests, D-B123). On
catalog v6.2 the same script is rerun (inputs are constants at the top of the file).
Result in one line: b does not split along the hot and cold groups (hot 0.80-1.41, cold 0.92-1.18, Aki-Utsu);
b-positive is higher than Aki-Utsu by 0.15-0.22 at Axial, Blanco and the Gorda plate.

### D-B152 Paper figure 2 (seismicity-style fingerprint): b per segment instead of the Mc row (proposed)
figures_v2 Fig. 2 shows Mc per segment as one of its rows. Proposal: replace the Mc row and the single-estimator b row
by b per segment with both estimators and their intervals (the hub figure), and move Mc per segment to the supplement
figure "Mc, three methods". Not applied: the PI chooses the paper figures (D-B114); the hub figure is shown at the top
of figures_v2/index.html as the proposed replacement.

### D-B153 b-positive with spatially local pairs as a reported variant (proposed)
On large segments with uneven station coverage, consecutive events can lie far apart and come from areas of different
completeness, which biases b-positive low. On v6.1 b-positive is about 0.3 below Aki-Utsu in the Puget (1.15 against
1.45) and Cascades (0.86 against 1.17) segments; taking consecutive events within each 0.2 degree cell gives 1.29 and
1.20. Proposal: keep the segment-wide estimate as the primary (it is the published method) and always report the
cell-local variant next to it; flag a segment when the two differ by more than 0.2. For the descriptive b table only.

### D-B154 Hub status changes that follow from earlier decisions, for PI confirmation (proposed)
(a) Nature Geoscience figure drafts (ngeo_figs_gorda, ngeo_figs_blanco): superseded, because D-B121 chose Science
Advances; the Blanco test material stays as methods material. (b) paper_figures_converged (v4.1 figures): superseded,
because D-B109 moved the paper to catalog v6.1 (figures_v2). (c) v60_clustering: superseded; the v6.1 clustering
(D-B106) that Q1 and the paper plan use has no page of its own. Proposal: a short clustering page for v6.1, and for v6.2
once it is registered. (d) scoping_plate_ends and scoping_alvin_canyon: "draft rules", outside the D-B121 plan; the PI
decides whether they are on hold or dropped. (e) Q2 and the Gorda depth gate: on hold until v6.2 (D-B121, D-B122).
(f) v61_acceptance shown as registered (D-B085); the old index still said "not registered yet".
