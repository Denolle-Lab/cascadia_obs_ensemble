# CHECK_DB209_step1: resolved-depth check on v6.3 at Blanco (review R1), operational rules

Written 2026-12-15 16:22 PST by the v4b_ds study lead, before any Lange depth of this population was read for this
step. Decision: D-B209 (PI 16:17:19 PST, "yes, run the resolved-depth check first and remotely incase i have to log
off"; brief MAIN_NOTE_2026-12-15_DB209.md, md5 0878f843). The labels and the pass rule are review R1 as written
(strategy_review_1214/REPORT.md section 5); this file only fixes their operational form. Values and intervals only,
no p-value (D-B187).

## Known at this time

- Read for this step: the column names and row counts of s3_events_PRIVATE.csv (5,950 rows; 4,587 with a Lange
  depth in both readings, zL1 and zL2; 43 cells in `block`), the v6.3 hypo table columns, the layout of the v6.3
  run folder and one NonLinLoc .hyp and .scat file of an Axial-area event (not in the population).
- Known from earlier records, not recomputed: the review's aggregate numbers at Blanco (v6.1 Spearman 0.25
  [0.24, 0.27] against Lange over all matches; within 10 km of an OBS, v4B 2.6-3.0 km shallower and v6.1 2.1-3.1 km
  deeper than Lange) and the S3 result (EL-298; "no direction against Lange" in the bsl reading, D-B196).
- No Spearman or offset of the resolved / other split has been computed by anyone in this study.

## Population

- The S3 Blanco set, /wd4/mdenolle_depthfix/B3/score_s3/s3_events_PRIVATE.csv. An event enters the bsl reading
  when zL1 is present and the bsf reading when zL2 is present (both 4,587 here). v6.3 depth is zV (km below sea
  level). Cells: the `block` column (25 km cells of the v6.3 epicentre, as S3).
- Each event is joined by ID to /wd1/mdenolle_data/catalog_v6/v6.3_staging/catalog_b4_v6.3_hypo.csv for its
  epicentre (lat, lon), loc_pass and tile. The join count is printed; an event that does not join is "not
  computable".

## Final-pass NonLinLoc files

- The event's final location comes from the pass named in loc_pass: ssst_it2 -> /wd4/mdenolle_v63_v052/run/v63/it2/
  <tile>/; coherence -> v63/coh/<event folder>; edge -> v63/edge/; deep -> v63/deep/. The files are
  loc.<date>.<time>_v4_<id>.grid0.loc.hyp and .scat. The specialist states how the id maps to the v6.3 ID and
  checks that the .hyp maximum-likelihood depth equals the catalog depth (or states the exact relation).
- If either file is missing, or the .hyp status is not LOCATED, the event is "not computable": counted, kept out of
  both groups.

## The three labels (all three must hold for "resolved")

1. **S pick within 10 km.** At least one phase line in the final-pass .hyp whose phase starts with S, with
   Weight > 0, from a station whose great-circle distance to the v6.3 catalog epicentre (hypo table lat, lon) is
   at most 10.0 km. Station coordinates come from the station metadata the v6.3 run used (the specialist names the
   file and its md5). Any station, land or OBS.
2. **68 % depth interval at most 4 km wide.** The interval runs from the 16th to the 84th percentile of the depth z
   of all samples in the event's final-pass .scat file (NonLinLoc draws the samples from the location PDF, so
   each counts once). Width = z84 - z16 <= 4.0 km. NonLinLoc's sig_z from the hypo table is printed beside and not
   used.
3. **No second minimum.** Histogram the .scat depths in 1.0 km bins from floor(min z) to ceil(max z). The main peak
   is the bin with the most samples (the shallowest if tied). The misfit has a second minimum when any other bin j
   is a local maximum (count >= both neighbours) and all of:
   - (a) its centre lies at least 3.0 km from the main peak's centre;
   - (b) bins j-1, j, j+1 together hold at least 10 % of all samples;
   - (c) some bin strictly between j and the main peak holds at most half the count of bin j.
   Any such bin means "second minimum".

Groups: **resolved** (1, 2 and 3 hold) and **other** (computable, at least one fails). Counts failing each label,
alone and in combination, are printed.

## Measures and pass rule (R1 as written)

- Per group and per datum reading: n; Spearman rho of zV against the Lange depth (bsl: zL1; bsf: zL2); median
  offset zV - zL in km.
- Intervals: block bootstrap over the S3 cells, 2,000 resamples, seed 20261215. Each resample draws 43 cells with
  replacement; every event in a drawn cell enters as often as its cell is drawn; rho and the median offset are
  computed per group on the resample. A resample with fewer than 10 events in a group gives no value for that
  group; the number of such resamples is printed. 95 % interval = 2.5th to 97.5th percentile.
- **Pass:** under both bsl and bsf, the 2.5th percentile of rho for resolved is above the 97.5th percentile of rho
  for other. Anything else is a fail.
- **Not computable (counts as not passing, so step 2 does not run):** fewer than 20 resolved events, or resolved
  events in fewer than 5 cells, in either reading.
- Printed beside, with no effect on the pass: the difference rho_resolved - rho_other with its interval from the
  same resamples; all measures without the Lange events at the top of their search grid (L_flag_gridtop, as
  DEV-S3-001); counts by nearest-OBS class (nobs_class).

## Figures (text >= 14 pt on about 13 in, short titles)

- v6.3 depth against Lange depth, resolved and other side by side, bsl row and bsf row, 1:1 line, depth down,
  km below sea level.
- Blanco map of resolved and other events with the OBS that recorded them and the land stations nearby.

## After the result

- Pass: step 2 (v4B-NLL) starts under its own plan card and ledger check, without waiting for the PI (D-B209).
- Fail or not computable: stop, write REPORT_DB209.md, no relocation.
- One sanity check: the study lead re-derives the group counts and rho for one reading from the per-event table.
- Code in git on analysis/v4b-downstream (code only). Per-event tables stay in DB209/step1/ (private).
