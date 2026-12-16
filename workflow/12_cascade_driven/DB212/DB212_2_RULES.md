# D-B212 (2) rules: offshore fault traces from v4B epicentres

Written Tue Dec 15 17:49 PST 2026 (from `date`), before any trace was fitted. Plan EL-333 (go-with-notes).
Decision D-B212 (PI, 2026-12-15 17:22 PST); D-B211 ended offshore depth work, so this product uses epicentres
only. Code: workflow/12_cascade_driven/db212_offshore_traces.py. Outputs: FINAL_DB212/faults/ on /wd1 (private).

## 1. What is known before registration

- Counts only (stage `scope`, 17:48 PST): 171,459 v4B rows; 134,054 events in the D-B212 (1) selection
  (is_earthquake_v4b and spatial_sigma_km at or below its 80th percentile over all rows, 22.04 km). By region:
  Blanco 28,992; Gorda-Mendocino 13,935; offshore forearc 12,333; Juan de Fuca-Explorer 1,549; Axial box
  (excluded) 21,484; outside the four regions 55,761 (onshore, plus 4,324 events under inland or estuary water:
  Puget Sound, the Straits, the Columbia estuary, and offshore south of 39.8 N).
- D-B212 (1) offsets of the v4B seismicity from PB2002 at Mendocino, Blanco and Gorda Ridge (README there). No
  trace, strike, width or stability number has been computed.
- Epicentral uncertainty: 2 km (v4B and v6.3 scatter about that much against Lange at Blanco; v4B sits 2.3-2.7 km
  off Wilcock at Axial). spatial_sigma is not used as an error (its medians are 12-16 km).

## 2. Inputs and selection

v4B ingest table (EL-023) `ingest/v4B_events.parquet`; columns read: event_id, lat, lon, spatial_sigma_km,
is_earthquake_v4b. The script refuses to run unless the selection gives 134,054 events and a percentile of
22.04 km. Depth, magnitude and time are not read. ComCat focal mechanisms are not read and do not steer or check
anything (PI rule 2026-11-22).

Offshore mask: GEBCO 2026 elevation below 0 m at the epicentre (nearest 15 arc-second cell of the Cascadia subset).
Trench: PB2002 JF\NA line (Bird 2003), interpolated in latitude; "landward" means east of it, and south of its
southern end (40.31 N) everything counts as seaward.

## 3. Regions (offshore events only)

| region | rule |
|---|---|
| Blanco (BL) | 42.9-44.9 N, 131.0-126.3 W, seaward of the trench |
| Gorda-Mendocino (GM) | 39.8-42.9 N (42.9 excluded), 128.6-123.9 W, seaward of the trench |
| Juan de Fuca-Explorer (JE) | 42.9-51.0 N, 132.0-123.9 W, seaward of the trench, not BL, not the Axial box |
| Offshore forearc (FA) | 40.31-50.5 N, landward of the trench, west of 123.9 W (west of 124.7 W from 48.0 N on) |
| Axial (excluded) | 45.6-46.4 N, 130.4-129.6 W; published maps cover it |

Each region is fitted on its own, in an azimuthal equidistant frame centred on its box (km).

## 4. Fitting method

1. Density grouping: DBSCAN written out in scipy, eps 2.0 km (the epicentral uncertainty), 10 points per core.
2. Per group, recursive splitting with a principal-axis line fit. For a group: axis = first principal axis of the
   epicentres; along-strike position s and perpendicular distance d of every event.
   - band width W = 84th minus 16th percentile of d (about 2 sigma);
   - length L = 97.5th minus 2.5th percentile of s; end points = those two positions on the axis;
   - a group is a trace if n >= 30, L >= 10 km, W <= 6 km and L >= 3 W;
   - a group with W <= 6 km that fails n, L or the aspect rule stops there and gives no trace;
   - a group with W > 6 km is split in two by a two-component Gaussian mixture (full covariance, EM written out,
     covariance floor 0.01 km^2), started once from the along-strike median cut and once from the perpendicular
     median cut; the start with the higher likelihood wins. If the split leaves fewer than 10 % of the events in one
     child, the along-strike median cut is used. Groups below 30 events stop.
3. No split of strands closer than 2 km: if a split gives two children within 15 degrees of each other whose
   centroids are less than 2 km apart across the parent axis and that overlap along strike by more than half the
   shorter one, the split is replaced by the along-strike median cut.
4. Merge rule (applied to all traces of a region until nothing changes, closest pair first): two traces merge if
   their strikes differ by 15 degrees or less, their mean lateral separation (end points of each against the other's
   line, both ways) is below 2 km and the along-strike gap is 5 km or less. A merged trace is kept even if its W
   then exceeds 6 km (the no-split rule wins); the note says so.
5. Reported per trace: end points, mid point, strike (geodesic azimuth between the end points, folded to 0-180),
   length (geodesic, between the end points), band width W, number of events. No dip, no depth extent.

Events not in a trace stay in the catalog and on the maps; nothing is moved, clamped or dropped.

## 5. Stability (EXP-140)

Two tests, 20 draws each, the full method (grouping, splitting, merging) rerun on every draw:
- subsample: 80 % of the region's events without replacement;
- perturbation: every epicentre moved by N(0, 2 km) in each horizontal coordinate. In these draws the width limit is
  widened in quadrature by the added noise (W <= sqrt(6^2 + 4^2) = 7.21 km), so the test is about position and
  strike, not about the added width.

A draw recovers a trace if draw traces within 15 degrees of its strike, with mid points within 3 km of its line,
cover at least 50 % of its length (union of their projections). Score = share of the 20 draws that recover it. A
trace is stable if both scores are at least 0.8; otherwise it is exploratory. Seeds: numpy default_rng([20261215,
region index, test, draw]); a seed check with 20261216 is printed beside and does not change the label.

## 6. Literature match and class

Reference lines (geometry, public): Watt et al. 2026 USGS offshore Quaternary fault traces (DOI 10.5066/P14HJMM9;
grouped by fault zone where named); GEM Global Active Faults (Styron and Pagani 2020, DOI
10.1177/8755293020944182; entries other than its copy of Bird 2003); PB2002 (Bird 2003, DOI
10.1029/2001GC000252). Pointers: the v0 literature table (fault_surfaces_v0_literature.csv) rows classed "known
structure", drawn as a line through the v0 centroid along the v0 strike with the v0 length; rows whose references
or basis cite ComCat are not used. The v0 positions come from an earlier catalog of the same family, so a v0 match
counts only through the papers it cites (their DOIs).

A trace matches a reference if the median distance from points every 1 km along the trace to the reference line is
6 km or less (PB2002 lines sit 5.5-6 km off the v4B seismicity at Mendocino and Blanco, D-B212 (1)) and the
reference's local strike at the point nearest the trace mid point is within 20 degrees.

Every DOI kept in the table is resolved by this agent at doi.org (HTTP status, and the CSL title); a DOI that does
not resolve is dropped and the note says so. Classes, in this order:
1. artefact (selection edge): at least 50 % of the trace's events lie within 3 km of a region edge (box sides, the
   trench where it bounds the region, the Axial box, the forearc east limit);
2. known fault: at least one match with a resolved DOI;
3. new candidate: no match and stable;
4. artefact: no match and exploratory (cannot be told from a fitting artefact).

## 7. Onshore and combined file

Fault surfaces v1 (3D, v5.1) are kept unchanged when their centroid is not in one of the four offshore regions or the
Axial box; they get source_flag "v1 3D onshore". v1 surfaces with an offshore centroid are not carried (counted in
run_meta.json). The v4B traces get source_flag "v4B trace offshore".

## 8. Outputs and checks

traces_offshore_v4B.geojson and .csv, faults_combined_db212.geojson, maps/map_<region>.png (13 in wide, text 14 pt
or more, stable traces solid, exploratory dashed, epicentres light, plate axes v2 and v4B, PB2002 trench, mapped
faults, GEBCO shaded relief), README.md, run_meta.json (input md5). Blanco runs first and its map is looked at before
the other regions run. Sanity: one trace's n and length recomputed from the GeoJSON and the catalog rows. No
p-values (D-B187). Compute: at most 16 cores, nice 15, at most 0.5 core-h.

## 9. Scoping, claim tags and circularity (catalog-interpret E2, E3, E5, folded in here)

- Question: which offshore fault traces do the v4B epicentres define at 2 km precision, and which are known?
  Descriptive product; no hypothesis test, so no power study. GO (counts above).
- Claim inputs: epicentres only, v4B p80. Gate: epicentral scatter about 2 km against Lange (Blanco) and Wilcock
  (Axial); no epicentral validation exists for Gorda-Mendocino, Juan de Fuca-Explorer or the forearc, so those traces
  carry that limitation. Depth: not used (D-B211). Magnitudes: not used.
- Circularity: the class does not use the seismicity-derived plate axes (maps only); the v0 pointers come from a
  related catalog and count only through their cited papers; PB2002 and the mapped fault databases are independent
  of v4B.
- Separation below about 4 km (2 x 2 km) between parallel strands is not resolved; the method does not try to.

## Deviations


1. 17:52 PST, after the first fit of all four regions (bug fix, no effect on traces). The v0 lit_dois column
   separates DOIs with ';', and two GSA DOIs contain ';2'; the first parse cut them. The parse now rejoins pieces that
   do not start with "10.". The fit is deterministic; the rerun gave the same 41 traces with the same geometry and
   stability scores.
2. 17:52 PST, post hoc, printed beside (no effect on class): column posthoc_v0_comcat_based lists v0 "known
   structure" rows excluded because their basis cites ComCat that a trace would match under the section 6 geometry
   rule.
3. 17:52-17:54 PST, maps only: offshore forearc map in two panels (Cape Mendocino zoom, whole strip); epicentres drawn
   darker; legend below the panels.
4. 17:53 PST, DOI check: "resolved" means the doi.org handle API returns responseCode 1 and content negotiation
   returns a CSL title. A plain HEAD request returned 403 or 405 at the publisher for 17 of the 29 DOIs (bot blocks);
   all 29 have a registered handle and a title (doi_resolution.csv).
