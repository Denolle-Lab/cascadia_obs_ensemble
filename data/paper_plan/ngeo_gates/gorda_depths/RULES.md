# Gate test "Gorda depths" (D-B118): pre-registration

Written 2026-11-30 06:42-06:47 PST (clock read with `date` at 06:42:15 and 06:45:42 PST; commit time in the commit
message and the report). This file is
the record. The earlier draft (RULES_draft.md, 06:17 PST, never committed) is kept outside git at
/wd1/mdenolle_data/paper_plan/ngeo_gates/gorda_depths/RULES_draft_0617.md.

Worktree /home/mdenolle/wt_gorda, branch science/ngeo-gorda-depths (from science/q2-depth-limit 4c3c6d98). Small tables
and this file: data/paper_plan/ngeo_gates/gorda_depths/. Big outputs: /wd1/mdenolle_data/paper_plan/ngeo_gates/gorda_depths/.
Scripts: workflow/11_paper_plan/ngeo_gorda_*.py, driver workflow/11_paper_plan/run_ngeo_gorda.sh.
Python: LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/lib
/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/bin/python; nice -n 10; at most 4 processes; MemAvailable > 150 GB.

## 0. Status log (time order)
- 2026-11-30 05:58 PST: stage start (clock read with `date`).
- 2026-11-30 06:06 PST: Lange et al. (2026) data release downloaded (public Zenodo 10.5281/zenodo.16879726) to
  /wd1/mdenolle_data/external_geo/ngeo_lange2026_blanco/ (zip md5 8032bc4dad8201a11e54c09ba8e4693a, matches Zenodo);
  PROVENANCE.csv row appended.
- 2026-11-30 06:08-06:11 PST: inventory run (ngeo_gorda_inventory.py; tables inventory/*.csv; map
  /wd1/mdenolle_data/paper_plan/ngeo_gates/gorda_depths/inventory_coverage.png). Counts, time spans, epicentres, match
  counts and station distances only. No depth column of any independent catalog was read; the v6.1 depth column was
  dropped after loading.
- 2026-11-30 06:17 PST: draft written (not committed). Reviewed afterwards (12 required changes, 15 recommendations).
- 2026-11-30 06:32 PST: finalisation stage start.
- 2026-11-30 06:38 PST: ComCat M >= 5.0 list fetched (section 7.3; counts, epicentres and magnitudes only).
- 2026-11-30 06:39:50-06:39:57 PST: inventory rerun with counts-only additions (provenance label fix, selection
  diagnostics, nearest-OBS counts, Niksejel M >= 4 counts, mainshock list and sequence-window counts, duplicate
  epicentres; inventory/inventory_extra.csv, inventory/mainshocks_all_box.csv). No depth value read.
- 2026-11-30 06:42-06:47 PST: this file written. No test statistic, paired offset, depth comparison or swarm metric
  has been computed for any unit, the Blanco calibration included.
- (commit) hash and time are given in the commit message and repeated in the report; every later change goes to
  section 14 and is labelled post-hoc.

## 1. Question, the claim under test, and what changed since the PI brief
Q2 (report /wd1/mdenolle_data/paper_plan/q2_depth_limit/report_q2.html; rules data/paper_plan/q2_depth_limit/RESUME.md)
found, main configuration, D-B117 v2 segments (already seen; groups_main.csv):
- GP (Gorda plate interior), 2 units, 58 events: D90 9.0 km below the HSC 800 C isotherm (95 % 7.5 to 12.3 km) and
  11.3 km below the GDH1 800 C isotherm (10.2 to 14.3 km); H_T falsified.
- MFZ (Mendocino fault zone), 5 units, 534 events: 12.2 km below HSC 800 C (95 % 10.0 to 15.7 km), 15.6 km below GDH1
  800 C (13.5 to 18.6 km); H_T falsified.
- Control L: lit_med keeps the rejection in GP (+5.9 km) and MFZ (+9.1 km); a 350-800 C conductive limit there needs our
  depths to be 6-9 km too deep. No independent depth catalog was used in GP or MFZ.

Gate question: with independent depths, does the base of seismicity (D90) in GP and in MFZ still lie below the 800 C
conductive isotherm (claim survives), or does it fall at or above it, within the 350-800 C range or shallower (claim
dies)? This decides whether "a young plate breaks below its thermal limit" can be a Nature Geoscience headline (D-B118).

Change of primary source since the PI was told about the test (stated here, before any value is seen). On 2026-11-30
the test was described to the PI as "compare our depths with regional moment-tensor centroid depths". The inventory
showed that moment tensors match only 0 GP and 5 MFZ events of Q2's depth-reliable set E (16 GP / 17 MFZ of any
located v6.1 event; phase18 tolerances; inventory/match_counts.csv), too few to move a D90. The primary source is
therefore the Niksejel & Zhang (2026) OBS catalog (independent processing of the same Cascadia Initiative data, 988 GP
and 443 MFZ events by its own epicentres). Moment-tensor centroid depths stay in the test as a tertiary source that can
only weaken the verdict (section 12), with a standalone ours-minus-centroid offset reported per segment.

## 2. Hypotheses and null
- H_S (survive): in GP and in MFZ, with independent depths, D90 lies more than 3 km (Q2's delta) below both 800 C
  isotherms (HSC and GDH1; MFZ with the registered two-sided transform geotherm) in >= 95 % of the draws, with the
  2.5th percentile of the draws above 0 (section 9).
- H_K (kill, null of the gate): in GP and in MFZ the base sits at or above an 800 C isotherm (median draw of
  D90 - z800 <= 3 km for at least one of the two cooling models), i.e. within the 350-800 C range or shallower.
- Null of the paired offset: median(ours - independent) = 0 (no depth bias); interval from the block bootstrap (section 8).
- Null of the matching: pairs are chance coincidences; estimated with time-shifted catalogs (section 6.4).

## 3. Data (inventory numbers from inventory/inventory.csv, match_counts.csv, geometry_counts.csv, inventory_extra.csv)
### 3.1 Ours
- Catalog v6.1 /wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv (md5 1cd909b59cb8493bc823ad60a07fbcde),
  172,342 rows, 2010-01-01 to 2016-12-31; located rows loc_source nll3d; depth_frame "true depth (EFT undone)".
- Segments (D-B117 v2): /wd1/mdenolle_data/paper_plan/v6.1/events_segments_v61.parquet (md5
  cc5e6918962fe73be3e91ae72da92f9d). Provenance of the axes: Q2 RESUME.md, 2026-11-27 19:26:29 PST, "Segment table ...
  (md5 cc5e6918, written 19:22) checked: recomputing assign_segments with PB_AXES=v2 gives identical segments". The
  string "D-B113 (plate_axes_v1)" that q2_common.CATS attaches to v6.1 is stale; ngeo_gorda_inventory.py overrides it in
  its own meta (inventory_meta.json now reads "D-B117 plate boundaries v2 (PB_AXES=v2)"); q2_common.py is not changed.
- Q2 event table /wd1/mdenolle_data/paper_plan/q2_depth_limit/events_q2_main.parquet (md5 d0644c634ebfdf128981008fa2c08d06).
- Counts (v2 segments): all located GP 5,497 / MFZ 3,935; tiers A-C with Q2 quality (abc) GP 356 / MFZ 2,515;
  Q2 set E (tiers A-B, depth_quality ok, sig_z <= 3 km, flags clear) GP 134 / MFZ 594, all between 2012-09-04 and
  2015-09-09. GP events of E all have dist_min <= 15 km (Gorda rule biased_deep); MFZ E events are mostly farther
  (89 of 594 within 15 km).
- Selection diagnostics (counts only, inventory_extra.csv): only 5 of the 134 set-E GP events have a Niksejel partner
  (by magnitude class 0/2, 2/40, 2/67, 0/16, 1/4 for M < 1, 1-1.5, 1.5-2, 2-2.5, >= 2.5; by dist_min 0/7, 3/52, 2/75 for
  0-5, 5-10, 10-15 km; by year 0/15, 0/15, 3/51, 2/53 for 2012-2015). For abc GP: 22 of 356 (15 of 145 in 2014). The
  other 778 GP pairs (of 800, all located) have our event outside abc (tier D, depth_quality biased_deep or a flag
  set). Niksejel misses our near-OBS GP
  clusters at every magnitude and distance class; why is not documented (its three-associator rule is one candidate).

### 3.2 Primary independent catalog: Niksejel & Zhang (2026)
- File /wd1/mdenolle_data/external_geo/pbv2_niksejel2026_offcasc/cascadia_catalog_Niksejel_Zhang_2026.csv, md5
  526781be8d948469259cf830895af223 (= Zenodo checksum), DOI 10.5281/zenodo.19003903, CC-BY-4.0, v1 published 2026-03-13.
  Columns: Date (YYYY/MM/DD), Time (hh:mm:ss.sss), Latitude (deg), Longitude (deg), Depth (km, 0.1 km steps),
  Mag type (all Ml), Magnitude. No event ID, no uncertainty, no quality field, no station count.
- 27,535 events, 2010-10-04 to 2015-10-09; 5,262 in 40-43.2 N, 128-124.3 W with inclusive bounds (the brief's 5,257
  used other bound handling), all 2012-2015. By own epicentre and the v2 segment rule: BL 22,579, MTJ 1,587, GP 988 (773
  in 2014), MFZ 443, GR 4. In the box 18 rows share 9 epicentres (template-inherited locations negligible).
- Method (documented only in the Zenodo record and conference abstracts; no paper found on 2026-11-30): continuous data
  of the four-year Cascadia Initiative amphibious array plus three other temporary OBS deployments; deep-learning picks
  (OBSTransformer on OBS, EQTransformer on land stations); association by REAL, GaMMA and PyOcto, events kept only when
  all three detect them; template matching for completeness; absolute locations refined by double-difference relocation;
  about 24,000 events, ML -2.81 to 5.21, Mc 1.5 (Zhang & Niksejel, SSA 2025 Annual Meeting poster "Deep Learning-driven
  Seismicity Catalog of the Cascadia Region"; JpGU 2025 SCG45-27). Velocity model, locator, depth datum and
  uncertainties are NOT stated anywhere found.
- Independence statement for the report: same raw Cascadia Initiative OBS data (and the same station geometry);
  independent picks, association, velocity model, location and relocation. It is independent in processing, not in
  station geometry.

### 3.3 Calibration catalogs (Blanco; not test units)
- Lange, Ren & Grevemeyer (2026), JGR 131, e2025JB031584; data release 10.5281/zenodo.16879726 (downloaded
  2026-11-30): absolute 13,503 events (with ex, ey, ez), relative 12,731; 2012-09-24 to 2013-10-02; 55 OBS of X9.
- Parse rule (fixed now): lines starting with # are skipped. ABSOLUTE file: 13,497 rows have 12 fields (date, time, lat,
  lon, depth, ex, ey, ez, Ml, nsta, rms, Mw); 6 rows have 15 fields, in which Ml is "X.X" and Mw is replaced by
  "NLL XXX XXX X.X": the first 11 fields are read positionally, "X.X" becomes NaN, Mw is NaN; the rows are kept (their
  location fields are valid). RELATIVE file: 12,727 rows with 9 fields (date, time, lat, lon, depth, Ml, nsta, rms, Mw);
  4 rows with 12 fields read the same way (first 8 positional, Ml/Mw NaN). The ABSOLUTE file's header line says
  "Relative earthquake catalogue" (header error in the release; the file name and the ex/ey/ez columns identify it as
  the absolute catalog). Seconds = 60 are handled by adding the seconds to the day start.
- Zhou et al. (2024) Blanco 2012-2013, 12,585 events (Zenodo 10.5281/zenodo.12569791, on disk).
- Niksejel <-> Lange absolute: 8,655 one-to-one pairs at 5 s / 25 km; Niksejel <-> Zhou 8,138.

### 3.4 Secondary: Gong & Lee (2025) MTJ GrowClust
- /wd1/mdenolle_data/external_geo/pbv2_gong2025_mtj/growclust_catalog.txt (md5 1ba65bc6f3754c733335cf571f52bf3f;
  10.5281/zenodo.16996036), 78,447 events, 2008-2023, lon -125.06 to -122.94, lat 39.95 to 41.11; 1-D model
  MTJ_vel.txt (layer tops from -5.00 km). No paper found; land-network relative relocation (filename and funding text).
- Coverage of the test units: 76 events in GP by own epicentre (lon p10-p90 -125.01 to -124.95, the coast-side edge),
  52 of them 2010-2016; none in MFZ. Pairs with v6.1: GP 2 (E) / 3 (abc); MFZ 0.

### 3.5 Tertiary: moment-tensor centroid depths
- /home/mdenolle/wt_figs2/data/focal/comcat_mt.csv (ComCat preferred tensors; 1,084 lines = 1,083 rows + header, the
  brief counted lines). 2010-2016 by epicentre: GP 20 (12 BSL TMTS, 4 us Mww, 3 us Mwr, 1 us Mwc; M 4.0-6.8), MFZ 20
  (15 TMTS, 3 Mwr, 2 Mww; M 4.0-6.6). Matched to v6.1 with the phase18 tolerances: any located GP 16 / MFZ 17; abc 0 / 13;
  E 0 / 5.
- Niksejel events with ML >= 4 in the box: 20 (MTJ 10, BL 5, GP 3, MFZ 1, GS 1); Niksejel events matched to a ComCat
  tensor (5 s / 50 km, one-to-one): 8 in the box (MTJ 3, MFZ 3, GS 1, BL 1).
- ComCat FDSN query (2026-11-30, box 40-43.2 N, 128-124.3 W, 2010-2016, M >= 2.5, producttype=moment-tensor): 121
  events with at least one tensor product (sources nc, us, at, ci, gcmt, iscgem). The execution stage refetches every
  moment-tensor product of these events (section 12).

### 3.6 Distributional only: Liu, Liu & Tan (2026)
- /wd1/mdenolle_data/external_geo/pbv2_liu2026_mendocino_otf/ (10.5281/zenodo.18974108): S1 2024-11-06 to 2025-01-04
  (8,478 events; MFZ 115 by own epicentre); S2 2016-11-09 to 2017-01-06 (145; MFZ 137); S3 repeating earthquakes
  from the USGS catalog 2008-2024 (224; MFZ 5). Zero pairs with v6.1 tiers A-C in GP/MFZ except S3 (2 abc, 1 E in MFZ).
  GPU match-and-locate: depths inherit template (land-network) hypocentres.

### 3.7 Existing pair tables
- /wd1/mdenolle_data/tomo_v1/depth_literature/pairs/blanco_lange2026_{abs,rel}_pairs.csv (v4 IDs, |dt| <= 3 s,
  <= 20 km) and msh_hirao2025_pairs.csv; Q2 control L used them. Context and known-answer input (section 13.1) only.

### 3.8 Stations (geometry)
- data/station_coverage_review_2026-09-30.csv (network, station, lat, lon, elev, start, end). OBS = rows with elev < 0 m
  (358 rows: 7D 254, Z5 44, X9 30, OO 13, 7A 10, NV 5, C8 1, 9P 1). Stations operating in the box: 2012 54, 2013 68,
  2014 72, 2015 56; 2010-2011 and 2016: 1-3.
- d_OBS = horizontal distance from an epicentre to the nearest OBS operating on the event day (start <= t <= end + 1
  day). PRIMARY geometry measure. d_sta (any network, land included) is the variant.
- Counts by own epicentre: Niksejel GP with d_OBS <= 15 km 99 (one U2 unit of >= 20, 69 events in it), MFZ 65 (one
  unit, 45 events); any network d_sta <= 15 km: GP 99, MFZ 65 (same units).

## 4. Depth datums and conversions (explicit)
- Ours: km below sea level (bsl), positive down, true depth (Earth-flattening undone). surface_km = local solid-surface
  elevation, km, positive up (merged surface D-B068; offshore about -3 km). bsf = depth + surface_km.
- Isotherms: computed below the seafloor and converted to bsl with surface_km at our epicentre (Q2 q2_common /
  q2_analysis, unchanged). For (c-pop)-type runs the epicentre is the independent one (section 9.1).
- Surface for an arbitrary epicentre: b4_surface.surface_m(lon, lat) / 1000 (workflow/10_tomography/b4_surface.py,
  D-B068). Checked 2026-11-30 (between 06:33 and 06:38 PST) on 2,000 v6.1 GP/MFZ/BL events: it reproduces the catalog surface_km within
  0.0003 km.
- Independent catalogs whose datum is not documented (Niksejel, Lange, Zhou, Gong, Liu, ComCat/MT): two readings, both
  always computed:
  - R1 "bsl": depth_bsl = depth as given.
  - R2 "bsf": depth_bsl = depth - surface_km (about 3 km deeper offshore). surface_km of R2: in (a), (a-cal), (b),
    (b-cal) and their variants, OUR epicentre's surface_km, the same value the isotherm conversion of that event uses;
    in (c-pop), (geom), (c-pop-decl) and their variants, the INDEPENDENT epicentre's surface_km (from b4_surface); in the
    Blanco calibration, each catalog's own epicentre.
- R1 is not necessarily the shallowest reading. Niksejel used land stations (EQTransformer on land) and double-difference
  relocation; its model top can sit at a station elevation above sea level, in which case its depths are measured from
  a datum above sea level and R1 is TOO DEEP, which favours SURVIVE. The runs (a-cal) and (b-cal), with Lange read as bsl
  and beta = median(N - L) subtracted when positive, are the runs that guard against a datum above sea level (a datum h
  km above sea level enters beta as +h); this is one reason they are mandatory (section 10).
- Datum diagnostic (reported, decides nothing): share of events per catalog and segment shallower than the seafloor
  under R1 and shallower than 0 under R2; depth values with a hard floor.
- Ours minus independent offsets are always formed in bsl after the conversion.

## 5. Window, region, units
- Overlap window W = 2012-09-01 to 2015-10-15 UTC (Niksejel GP/MFZ events span 2012-09-08 to 2015-10-06; set E lies
  inside W).
- Test units: segments GP and MFZ of the adopted v2 rule (pb_common.assign_segments, PB_AXES=v2). For pairs the
  segment of the v6.1 event is used (segment table). For the independent full population the segment of the
  independent epicentre with the same rule (region boxes of a2_parse_hyp.REGIONS; depth not used: GP, MFZ, GR, MTJ and
  BL do not depend on depth).
- D90 units: Q2 U2 (0.5 x 0.5 deg bins anchored at 132 W / 38 N, >= 20 events; grouping seg).
- Minimum per computation and segment: >= 1 U2 unit AND >= 40 events in the segment's units (recommendation taken: a
  D90 of 20 events is close to the second-deepest event and its bootstrap is lumpy). Below it: NOT COMPUTABLE.

## 6. Event matching
### 6.1 Rule (primary)
- One-to-one, greedy: all candidate pairs with |dt| <= 5.0 s (origin times, UTC; v6.1 `time`) and horizontal
  epicentral distance <= 25 km, sorted by |dt| then distance; a pair is kept when neither event is already used. Depth
  never enters the matching (a depth-aware match would bias the offsets).
- Reason for 5 s: a depth error trades with origin time by up to dz/Vp (about 2 s for 10 km near a station), so 3 s
  could censor the large offsets that are the object of the test. Reason for 25 km: the plate-boundaries v2 test
  (data/paper_plan/plate_boundaries_v2/bias_tests.csv) found a median horizontal shift of common Niksejel/v6.1 events
  of 5.1 km at MFZ (304 pairs) and 1.3 km at Blanco (1,886 pairs); 25 km is five times the MFZ shift.
- Counts at 3 s/20 km, 5 s/25 km, 8 s/40 km were seen before this rule was fixed (GP all-located 792/800/818, MFZ
  397/400/411; E: GP 5/5/5, MFZ 217/217/217).
### 6.2 Pair sets
- P_all: pairs whose v6.1 event is located (nll3d), is_eq (event_flag empty), not review P1, inside W.
- P_abc: P_all with the v6.1 event in Q2's abc set (tiers A-C, depth_quality ok, flags clear; Q.select tiers A-C, no
  sig_z cut).
- P_E: P_all with the v6.1 event in Q2 set E (Q.select tiers A-B, sig_z <= 3 km).
- Ambiguity flag: v6.1 event with >= 2 independent candidates inside the tolerance before the one-to-one step.
### 6.3 Same rule for every reference (Niksejel, Lange abs/rel, Zhou, Gong, Liu); MT: phase18 rule (section 12).
### 6.4 False-match null and the tolerance switch
- Repeat the matching with the independent origin times shifted by +60 s, +3,600 s and +86,400 s. False-match rate per
  segment (P_all) = mean number of pairs over the three shifts / number of real pairs.
- Rate > 5 % in a segment: that segment uses 3 s / 20 km (a pre-registered switch, not post-hoc). If the rate at
  3 s / 20 km is still > 5 %: 3 s / 20 km is kept and the segment's results carry the rate as a label; if it is > 10 %
  the segment is UNDERPOWERED (section 10). Rates are always reported.
### 6.5 Sensitivity (reported): 3 s/20 km; 8 s/40 km; ambiguous pairs removed; combined-cost assignment (greedy on
  |dt|/5 s + km/25 km instead of |dt| first, so that small-dt partners in dense sequences are not favoured).

## 7. Selections on the independent catalogs
### 7.1 Order of filters (fixed)
1. P_all cuts (section 6.2) and the window W.
2. False-match switch per segment (section 6.4).
3. Fixed-depth spike exclusion (section 7.2).
4. n minimums counted after the exclusion (sections 5 and 8).
5. (a) fallback: offset from P_E; if P_E fails the offset minimum, from P_abc; if that fails too, (a) and (a-cal) are
   NOT COMPUTABLE for the segment. No further fallback (P_all is never used for (a)).
### 7.2 Fixed-depth spikes
- Grid values v of the catalog's depth resolution (Niksejel 0.1 km). Count(v) = number of events at v. Neighbours = the
  20 grid values v +- 0.1 k, k = 1..10 (zeros included). v is a spike if count(v) >= threshold AND count(v) >= 5 x
  max(median neighbour count, 1).
- Applied twice, a value flagged by either is a spike: (1) whole catalog, threshold 0.5 % of its rows (Niksejel:
  ceil(0.005 x 27,535) = 138); (2) the GP-plus-MFZ subset (own epicentre, inside W), threshold ceil(0.005 x n_subset).
- Events at spike values carry no depth information and are excluded from every computation that uses Niksejel depths;
  variant with them kept (reported). The same rule (whole catalog) is applied to Lange in the calibration.
### 7.3 Sequence windows (mainshock list fixed now)
- Mainshocks: ComCat M >= 5.0, fetched 2026-11-30 06:38 PST (FDSN event query, box 39.5-43.5 N, 129-123.5 W,
  2009-09-01 to 2015-10-16; file /wd1/mdenolle_data/external_geo/ngeo_comcat_mainshocks_gorda/
  comcat_M5_2009-09-01_2015-10-16_box.csv, md5 8c1a7f5bf009112b51173a089d55a6cb; 17 events), kept when the v2 segment of
  the ComCat epicentre is GP, MFZ or MTJ: 11 events (inventory/mainshocks_all_box.csv): 2010-01-10 M6.5 MTJ, 2010-02-04
  M5.88 MTJ, 2010-05-13 M5.3 GP, 2012-07-21 M5.1 MFZ, 2012-07-21 M5.19 MFZ, 2013-12-01 M5.5 GP, 2014-03-10 M6.8 GP,
  2014-03-13 M5.5 GP, 2015-01-01 M5.36 MFZ, 2015-01-28 M5.72 MTJ, 2015-04-24 M5.4 MFZ. The start 2009-09-01 (W start
  minus 3 years) is an extension of the reviewer's "inside W" so that windows that begin before W and reach into it
  (2012-07-21) are included.
- Window (Gardner & Knopoff 1974): L(M) = 10^(0.1238 M + 0.983) km; T(M) = 10^(0.032 M + 2.7389) days for M >= 6.5,
  10^(0.5409 M - 0.547) days otherwise. An event is a sequence event if its epicentral distance to a kept mainshock is
  <= L and t_m - 1 day <= t <= t_m + T. For the M 6.8: L 66.8 km, T 905 days.
- Pairs are tagged by the v6.1 event's time and epicentre; independent full-population events by their own.
- Counts already seen (inventory_extra.csv): Niksejel GP 881 of 988 and MFZ 272 of 443 events are sequence events;
  pairs (all located) GP 726 of 800, MFZ 249 of 400; v6.1 set E GP 39 of 134, MFZ 235 of 594.
- Variant (reported): Uhrhammer (1986) windows, L = exp(-1.024 + 0.804 M) km, T = exp(-2.87 + 1.235 M) days.
### 7.4 Other
- Geometry subset: d_OBS <= 15 km at the independent epicentre (the 15 km of the Gorda depth_quality rule of v6.1);
  variant any-network d_sta <= 15 km.
- Niksejel has no per-event depth errors: in the D90 draws sig_z = 0 (bootstrap only); variant sig_z = 2 km (reported).
  Lange: its ez. Ours: sig_z (Q2).
- Nothing is moved, clamped or dropped beyond these rules; above-seafloor events stay in and are counted.

## 8. Paired offset (primary statistic)
- Per pair i: d_i = z_ours,i - z_ind,i (km, both bsl after section 4), per reading R1/R2.
- Point estimate: median of d over the pair set. Also p10, p90, n pairs, n UTC days, n cells.
- Two block bootstraps, each K draws (K = 1,000; 10,000 in a precision rerun), percentiles 2.5/97.5:
  - day blocks: UTC days of the v6.1 origin time (seed 2026113001);
  - space blocks: 0.1 x 0.1 deg cells of the v6.1 epicentre (floor(lon / 0.1), floor(lat / 0.1)) x Cascadia
    Initiative deployment year (1 August to 31 July, UTC) (seed 2026113002).
  Each draw resamples the blocks of the set with replacement (as many blocks as the set has) and takes the median of all
  pairs in the drawn blocks. The reported 95 % interval is the WIDER (hi - lo) of the two; the draws of that bootstrap
  feed (a) (ties: day blocks). R1 and R2 use the same seeds and blocks (identical resample indices), so they differ only
  in the datum.
- n minimum for an offset: >= 20 pairs from >= 5 distinct UTC days and >= 3 distinct 0.1 deg cells, counted after the
  spike exclusion.
- PRIMARY OFFSET (headline number) per segment: the offset of the pair set that feeds (a): P_E for MFZ; for GP P_E if it
  meets the minimum, else P_abc (expected: P_abc). Reported under R1 and R2. Every other offset (P_all, tiers, distance
  classes, magnitude, year, tail) is secondary.
- Secondary offsets: P_E, P_abc and P_all; by tier (A, B, C); by our dist_min class and by the independent d_OBS class
  (<= 10, 10-15, 15-30, > 30 km); by magnitude (ours M < 1.5, 1.5-2.5, >= 2.5); by year; median signed dt (ours - N) per
  segment (clock / origin-time trade-off diagnostic).
- Tail checks (reported, decide nothing): offsets of pairs in the top quartile of the independent depth (lower bound of a
  tail offset, regression to the mean) and of the top quartile of our depth (upper bound); tail offset q90(ours) -
  q90(N) on the (a) pair set, with its bootstrap (same blocks and seeds), and the (a-tail) variant of (a) that subtracts
  it (labelled, section 13).

## 9. Decisive computations (all through Q2's code, workflow/11_paper_plan/q2_analysis.py, unchanged)
Isotherm models, thermal draws, age sampling, the transform two-sided geotherm, the D90 estimator, U2 units, the depth
reference and the draw count (1,000) are those of Q2's main configuration. The wrapper ngeo_gorda_isotherms.py imports
q2_analysis (q2a) and:
- appends HSC_800_young, HSC_800_old, GDH1_800_young, GDH1_800_old to q2a.ISO_EXTRA before any run (iso_event and
  iso_unit already parse these keys; the isotherm loop of run_config draws no random numbers, so every other draw is
  unchanged; checked in 13.1 (iii));
- registers one configuration at run time, q2a.CONFIGS["ngeo_ref"] = dict(lange="ref") (the control-L2 code path: after
  predictors(), depth := ref_depth and sig_z := ref_ez), and always passes an explicit seed;
- calls q2a.run_config(name, E_all=<event table>, seed=<seed>) and q2a.evaluate(U, D, preds).
Nothing in q2_analysis.py, q2_common.py or pb_common.py is edited (hashes in 13.1).

### 9.1 Mandatory computations (each under R1 and R2)
- (a) Offset-corrected ours, built as an exact transform of Q2 main. Q2 main is rerun with Q2's seed (Q.SEED + 0 =
  20261127), giving D[u,k] and preds[X][u,k] (identical to draws_main.npz for the stored keys, checked in 13.1).
  For every unit u of segment s: D_a[u,k] = D[u,k] - off_s,k (draw k of the offset bootstrap of section 8) and the
  central D90_a = D90 - off_s (point offset). Exact because the percentile is shift-equivariant and every unit belongs
  to one segment; so b_a,k = b_main,k - off_s,k and the only difference from Q2 main is the offset. Offset source:
  section 7.1 step 5. (Seen counts before the cuts: GP P_E 5, P_abc 22; MFZ P_E 217.)
- (a-cal) As (a), each pair's offset replaced by d_i + max(beta_c(i), 0), beta_c = the Blanco calibration median
  N - L (section 11) of the same reading for the d_OBS class of the Niksejel epicentre (<= 15, 15-30, > 30 km; a class
  with < 20 calibration pairs takes the all-pairs beta); same blocks and resample indices as (a). If Niksejel is deep by
  beta, ours minus the truth is (ours - N) + beta.
- (b) Independent depths, paired events: P_all of the segment after section 7.1; the v6.1 rows (epicentre, segment,
  surface_km, predictors) merged (inner, on ID, catalog row order kept) with ref_depth = the Niksejel depth in bsl by
  reading and ref_ez = 0, run as "ngeo_ref" (seed 2026113011).
- (b-cal) As (b), ref_depth - max(beta_c, 0) (seed 2026113012).
- (c-pop) Independent full population: all Niksejel events of the segment by their own epicentre, inside W, spikes
  excluded; pseudo-catalog rows: ID = -(row number in the Niksejel file + 1) (negative, so ext_variants() joins nothing),
  lon, lat, time, depth (bsl by reading), sig_z 0, surface_km at the own epicentre, region, seg and d_otf from
  assign_segments, dist_min = d_OBS, in_tomo False; run with lange=None as configuration "main" on this table (seed
  2026113013).
- (geom) As (c-pop), only events with d_OBS <= 15 km (seed 2026113014). [Changed from the draft's (b-geom) on paired
  events, before any value was seen: the near-OBS paired set has 38 events in a unit in MFZ (geometry_counts.csv), below
  the 40-event minimum; the independent population near OBS (69 GP / 45 MFZ in units) is the independent catalog's own
  geometry. (b-geom) is reported in section 13.]

### 9.2 Sequence-free computations (mandatory for SURVIVE, can only downgrade; each under R1 and R2)
- (b-decl) As (b) without sequence events (section 7.3) (seed 2026113015).
- (c-pop-decl) As (c-pop) without sequence events (seed 2026113016).

### 9.3 Seeds (every stream has its own seed)
| stream | seed |
|---|---|
| Q2 main draws used by (a), (a-cal) and their variants | 20261127 (Q.SEED + 0, Q2's own) |
| offset bootstrap, UTC-day blocks (all pair sets, readings, segments) | 2026113001 |
| offset bootstrap, cell x deployment-year blocks | 2026113002 |
| Blanco calibration bootstraps (beta, closure) | 2026113003 |
| MT bootstraps (ours - MT, N - MT, grid jitter) | 2026113004 |
| block (UTC-day) D90 bootstrap within units (reported control) | 2026113005 |
| (b) / (b-cal) / (c-pop) / (geom) | 2026113011 / 2026113012 / 2026113013 / 2026113014 |
| (b-decl) / (c-pop-decl) | 2026113015 / 2026113016 |
| reported controls of section 13, in their listed order j = 1, 2, ... | 2026113100 + j |
| known-answer checks | Q2's seeds: main 20261127, lit_med 20261137, lange 20261140 |
- R1 and R2 of one computation share its seed: same events, same units, same bootstrap indices, noise and thermal draws
  (kfac, Tm, afac); they differ only in the datum. GP and MFZ are processed in one run_config call per computation.
- Monte Carlo precision rerun: q2a reads the draw count from Q.NDRAW at call time; the wrapper sets Q.NDRAW = 10,000
  (the attribute behind the Q2_NDRAW switch, which q2_common labels "code tests only"; used here deliberately for this
  pre-registered rule) with the same seed, and draws 10,000 offset draws from the offset seeds. For (a) / (a-cal) Q2 main
  is rerun at 10,000 draws with Q2's seed.

### 9.4 Gate statistic (new wrapper code; never evaluate()'s P_far)
For each computation, reading, segment s and isotherm key X, from the D and preds arrays that run_config returns (for
(a): D_a):
- b_X,k = nanmedian over the units u of seg:s with finite preds[X][u,k] of (D[u,k] - preds[X][u,k]); NaN if no such unit.
- P_far+ = (number of draws k with b_X,k > 3 km) / K; a non-finite draw counts as not > 3 km; K stays the denominator.
- q2.5 = 2.5th percentile of b_X,k, and med = 50th percentile, with non-finite draws set to -inf (numpy percentile,
  method "inverted_cdf"); the number of non-finite draws is reported.
- evaluate()'s P_far (two-sided, |b| > 3 km) and abs_cat ("falsified" also for a base far ABOVE an isotherm) are
  reported for comparison with Q2 and never decide a category.

### 9.5 Category of a computation (per segment and reading)
- BELOW: for both X in {HSC_800, GDH1_800}: P_far+ >= 0.95 and q2.5 > 0.
- WITHIN (at or above 800 C): for at least one X: med <= 3 km. Sub-label "within 350-800 C" if, for that cooling model,
  med of b_350 >= -3 km; else "shallower than 350 C".
- MARGINAL: neither.
- NOT COMPUTABLE: below the minimum of section 5, or (a)/(a-cal) without an offset (sections 7.1, 8).
- MFZ transform geotherm (reported for every decisive run): the same P_far+, q2.5, med for HSC_800_young/old and
  GDH1_800_young/old. If MFZ is BELOW_MFZ (section 10) but any decisive run is not BELOW under the old-side pair
  (HSC_800_old, GDH1_800_old), MFZ carries the label "MFZ BELOW conditional on the two-sided transform geotherm". Q2's
  seen numbers motivate this: the MFZ base is +17.8 km below the two-sided HSC 600 C isotherm but +10.8 km below the
  old-side one (groups_main.csv), a 7 km dependence of the size of the offsets under test. Decision variables stay as in
  Q2 (two-sided).
- Monte Carlo precision: if in a decisive or sequence-free run P_far+ lies within 0.02 of 0.95, or the share of draws
  with b <= 3 km lies within 0.02 of 0.5, or the share of draws with b <= 0 lies within 0.01 of 0.025, that computation
  is rerun with 10,000 draws (section 9.3) and the rerun decides.

## 10. Decision rule (primary catalog: Niksejel & Zhang 2026)
Per segment s in {GP, MFZ}:
- BELOW_s: BELOW in all twelve decisive runs [(a), (a-cal), (b), (b-cal), (c-pop), (geom)] x [R1, R2].
- WITHIN_s: WITHIN in (a) and (b) under both R1 and R2 (all four computable). If (geom) is BELOW under both readings at
  the same time, the label is "WITHIN, contested by the near-OBS subset" (still WITHIN).
- Otherwise the segment is not decided; its sub-label: UNDERPOWERED if any decisive run is NOT COMPUTABLE or its
  false-match rate exceeds 10 % (section 6.4); else MARGINAL.
Overall (in this order):
1. SURVIVE: BELOW_GP and BELOW_MFZ. Then downgrades, each turning SURVIVE into INCONCLUSIVE with its label:
   - "sequence-dependent": any of the eight sequence-free runs (9.2; 2 segments x 2 computations x 2 readings) is not
     BELOW, NOT COMPUTABLE included (a headline about the plate's thermal limit cannot rest on the aftershock zone of one
     M 6.8; high strain rates after a mainshock can push brittle failure deeper);
   - "primary depths contested by centroid depths" (section 12, MT rule);
   - "contested by Gong & Lee" (section 12).
2. KILL: WITHIN_GP and WITHIN_MFZ.
3. INCONCLUSIVE otherwise, with ONE sub-label by precedence UNDERPOWERED > SPLIT > MARGINAL: UNDERPOWERED if either
   segment is UNDERPOWERED; else SPLIT if one segment is BELOW_s and the other WITHIN_s; else MARGINAL. The per-segment
   outcomes are always stated next to it (e.g. "MFZ BELOW, GP UNDERPOWERED").
Gate outcome (D-B118): SURVIVE is the only pass. Any combination short of BELOW in both segments (and no downgrade) is a
gate fail, including "MFZ BELOW + GP UNDERPOWERED", the most likely outcome given the inventory, and SPLIT.
No MFZ-only outcome is pre-registered as a pass: the PI has not said that an MFZ-only (transform) headline would be
accepted. Pivoting to an MFZ-only headline after this test is post-hoc and would be labelled so; it would need its own
PI decision.
KILL removes the "below 800 C" bullet for both segments from the Q2 manuscript material; INCONCLUSIVE keeps it only with
the gate result stated next to it.
Asymmetry, stated: (geom), (a-cal), (b-cal), the sequence-free runs and the secondary/tertiary sources can only block
SURVIVE; none can turn a WITHIN into BELOW. The burden of proof is on the headline claim.

### 10.1 Power statement (written before the commit; for the PI)
- GP offset for (a) will come from P_abc (about 22 pairs before cuts; P_E has 5). Using the spread of the paired offset
  already seen at Blanco in Q2's control L (v6.1 minus Lange, tiers A-C: p10 -2.59, p90 +11.16 km, paired_v6.1.csv),
  sigma_d ~ (p90 - p10) / 2.563 = 5.4 km, the i.i.d. 95 % half-width of a median of 22 pairs is about 1.96 x 1.2533 x
  5.4 / sqrt(22) = 2.8 km; 15 of the 22 abc GP pairs are 2014 events, so the block bootstrap will be wider (about 4-5 km
  if the effective n is 8-10).
- What flips GP: Q2 main GP is +9.0 km (HSC 800) and +11.3 km (GDH1 800). (a) GP becomes WITHIN for an offset >= about
  +6 km; it is BELOW only if 9.0 - offset minus about 1.645 x sqrt(1.2^2 + (half-width/1.96)^2) > 3 km, i.e. for an
  offset near 0 km a half-width up to about 6.7 km is tolerated, for an offset of +3 km (Blanco-like) only about 2.7 km.
- The GP pair set may fall below the offset minimum after the cuts (UNDERPOWERED). 881 of the 988 Niksejel GP events
  and 726 of the 800 GP pairs lie in Gardner-Knopoff windows (mostly the 2014 M 6.8), so the GP sequence-free runs may be
  NOT COMPUTABLE, which blocks SURVIVE ("sequence-dependent"). MFZ (geom) has 45 events in its one unit before the
  cuts, close to the 40-event minimum.
- Expected gate outcome from counts alone: INCONCLUSIVE (GP UNDERPOWERED or sequence-dependent) is likely; a pass needs
  GP to survive both the offset minimum and the sequence windows. The test is run anyway because its values say where the
  GP and MFZ bases lie with independent depths, which the paper needs in any storyline; the PI asked for both gate tests
  to run. A KILL is possible if the independent depths are 6-9 km shallower.

## 11. Calibration of the primary catalog at Blanco (pre-registered; feeds (a-cal), (b-cal); decides nothing else)
- Niksejel <-> Lange absolute pairs (section 6 rule, 5 s / 25 km, one-to-one), inside the Lange span; spikes (7.2, whole
  catalog rule) excluded in both catalogs: beta = median(N - L), day-block and cell-block bootstraps (wider interval;
  seed 2026113003), all pairs and by d_OBS class of the Niksejel epicentre (<= 15, 15-30, > 30 km), and by the Blanco
  longitude segments of b4_lit_paired.py. Readings: Niksejel R1 and R2 (R2 with the Niksejel epicentre's surface); Lange
  read as bsl (Q2 convention; variant bsf). beta of reading R feeds (a-cal) / (b-cal) of reading R.
- Same with Lange relative and with Zhou (2024) (reported).
- Three-way closure on events matched in all three (ours, Niksejel, Lange abs): median of (ours - N) + (N - L) -
  (ours - L); reported.
- Reading: |beta| <= 1.5 km "Niksejel consistent with Lange"; beta > 1.5 km "Niksejel deeper than Lange" (then (a-cal),
  (b-cal) matter); beta < -1.5 km "Niksejel shallower than Lange".
- Ours minus Lange on the same events is Q2's known result (about +3 km, already seen) and is recomputed for the closure.
- Limitation stated now: Blanco 2012-13 had the dense X9 array; the GP/MFZ geometry (2014 sequence events far from OBS)
  is not sampled by the calibration; the d_OBS classes address this only partly.

## 12. Secondary and tertiary sources: what they can change
They can only weaken the primary verdict (SURVIVE -> INCONCLUSIVE with a label); none can turn INCONCLUSIVE or KILL
into SURVIVE. Justification: none of them samples the GP/MFZ microseismic population with OBS geometry (MT: M >= 4 only,
land-network 1-D models; Gong: coast-side edge, land network; Liu: other years, template-inherited land-network
depths), so they can raise a doubt about the primary depths but cannot establish the base by themselves.
- MT centroids (tertiary; waveform depths of M >= 4 events):
  - Refetch: all moment-tensor products (ComCat event detail, producttype moment-tensor, every source) of events in the
    box 40-43.2 N, 128-124.3 W, 2010-2016, M >= 2.5; per product: source, method (TMTS, Mww, Mwr, Mwc, GCMT), derived
    depth, Mw. Provenance to PROVENANCE.csv; files under /wd1/mdenolle_data/external_geo/ngeo_comcat_mt_gorda/. Depth per
    event: the ComCat preferred product; each source as a variant. MT depths read as bsl (variant bsf).
  - Depth-grid step of a source = the most common difference between consecutive distinct depths of that source in the
    whole box (all years). In each bootstrap draw the MT depth gets a uniform jitter of +- step/2.
  - Matching: phase18 rule (|dt| < 5 s, < 50 km, minimise |dt|/5 s + km/20 km among candidates within 60 s), one-to-one.
  - Centroid vs hypocentre: Mw < 5.5 only (rupture of up to about 10 km; centroid-hypocentre differences up to about
    3 km for Mw 5-5.5); variant Mw < 5.0 (differences about 1-2 km or less).
  - Standalone offset (reported): ours - MT paired offset per segment of the v6.1 event (GP, MFZ) and pooled GP+MFZ, any
    located v6.1 event and abc, with n, median, and 95 % interval from an event bootstrap with the grid jitter (1,000
    draws, seed 2026113004).
  - Weakening rule (direct Niksejel-vs-MT pairs; replaces the draft's comparison of medians of different event sets):
    Niksejel events matched to tensors (same rule, Mw < 5.5), pooled over all segments of the box (inventory: 8 matched,
    20 Niksejel events with ML >= 4). If n >= 5 and median(N_R1 - MT) > 3 km and the 2.5th percentile of its event
    bootstrap (with jitter; seed 2026113004) is > 0, SURVIVE is downgraded to INCONCLUSIVE "primary depths contested by
    centroid depths". (R1 is the shallower Niksejel reading unless its datum is above sea level; a Niksejel deeper than
    the centroids even in R1 contests the primary depths.)
  - Reported: per segment, share of MT centroids (2010-2016, own epicentre) more than 3 km below their 800 C isotherms
    (HSC, GDH1; Q2 iso_event at the MT epicentre); centroid depths against D90; source-by-source table.
- Gong & Lee 2025 (secondary): (b)-type computation only if a segment meets the minimum of section 5 with paired events
  (inventory: GP 2-3 pairs, MFZ 0, so expected not computable). If computable and WITHIN under both readings while the
  primary says BELOW, SURVIVE is downgraded ("contested by Gong & Lee"). Stated expectation: land-network GrowClust
  depths offshore inherit coast-station geometry (stations 50-150 km away); their absolute depths are not an
  independent constraint at GP/MFZ distances.
- Liu et al. 2026 S1/S2/S3: distributional only (no pairs). D90 of their MFZ events against the same isotherms (own
  epicentre, Q2 units, both readings), reported with the caveats: other years (2016-17, 2024-25), aftershock sequences,
  template-inherited land-network depths. No power over the verdict.
- Stretch (only if time allows, labelled): published waveform or depth-phase depths of the largest 2010-2016 GP/MFZ
  events (W-phase, GCMT, Wei & McGuire 2014 for the 2010-01-10 Mw 6.5): table only, no power over the verdict.

## 13. Known-answer checks, robustness and descriptive controls
### 13.1 Known-answer checks (FIRST stage of the driver, before any matching, offset or calibration is computed)
- (h) Hashes asserted at run time: git hash-object of workflow/11_paper_plan/q2_analysis.py =
  2ae3527aabfa76c5056dada468a98ba213bd45f1, q2_common.py = f77391b1b07cbc0592d0e738578d7498817960ef, pb_common.py =
  be932ea28bb91d86ba53cbfb0a56b9cdbb1f012d; PB_AXES == "v2"; md5 of the segment table ==
  cc5e6918962fe73be3e91ae72da92f9d.
- (i) Q2 configuration `lange` through the (b) code path: Q2 set E (Q.select A-B, sig_z <= 3 km), segment BL, merged
  (inner, on ID) with Q2's own pair table blanco_lange2026_abs_pairs.csv (ref_depth, ref_ez), run as "ngeo_ref" with
  Q2's seed for lange (20261140): every row of evaluate() equals groups_lange.csv (n_units, n_events, bias, bias_lo95,
  bias_hi95, P_far) after rounding to the CSV's 4 significant digits.
- (ii) The (a) code path: Q2 main rerun with lit_med's seed (20261137); offsets = Q2's lit_med per-event offset of GP and
  MFZ events (q2a.lit_offsets(E, "med"), constant there) fed as zero-variance offset draws through the (a) transform;
  evaluate() rows of seg:GP and seg:MFZ equal groups_lit_med.csv (same columns, same rounding).
- (iii) Q2 main rerun with Q2's seed and the extended ISO_EXTRA: D, Dsf and preds of every key stored in
  draws_main.npz equal it (max |diff| <= 1e-9 km); the gate-statistic code (9.4) on it gives b draws whose 2.5/97.5
  percentiles equal bias_lo95 / bias_hi95 of groups_main.csv for seg:GP and seg:MFZ (every isotherm key, 4 significant
  digits).
- On failure: the driver stops. The code is fixed, the fix is logged in section 14 as a code fix (time, what, why), no
  rule is changed, and no gate number is read until all checks pass.
### 13.2 Robustness and descriptive controls (reported; they can label a result, they cannot change a category of
section 10 except where section 10 says so). Listed in seed order j = 1, 2, ...
1. (b-E): P_E with Niksejel depths and with our depths (the exact Q2 L2 analogue; where P_E has a unit: MFZ).
2. (b-geom): P_all pairs with d_OBS <= 15 km at the Niksejel epicentre (the draft's geometry run).
3. (geom-any): (geom) with any-network d_sta.
4. Magnitude: (c-pop) with Niksejel ML >= 1.5 (its Mc).
5. Magnitude: (b) with our M >= 1.5.
6. Tier: (a) with the offset from P_E tier A only (MFZ; GP if computable).
7. Tier: (b) on P_abc.
8. Time: (c-pop) 2012-13 vs 2014-15 deployments (two runs).
9. Sequence windows: (b-decl), (c-pop-decl) with Uhrhammer (1986) windows.
10. Estimator: D95 for (b) and (c-pop) (configuration q = 95 through a registered run-time config).
11. Estimator: pooled event-normalised P90 of (z_i - z800_i) per segment, no binning, event bootstrap.
12. Matching: 3 s/20 km; 8 s/40 km; ambiguous pairs removed; combined-cost assignment (offsets and (b)).
13. Fixed-depth spikes kept ((b), (c-pop)).
14. Niksejel sig_z = 2 km ((b), (c-pop)).
15. (b-cal) with Lange relative instead of absolute.
16. (a) with sig_z = 0 in Q2 main (the D90 draws without location noise, comparable with (b) and (c-pop) which use
    sig_z = 0); labelled if the category changes.
17. Block D90 bootstrap within units (UTC-day blocks, seed 2026113005) for (b) and (c-pop): b draws from block-resampled
    D90 with run_config's preds; a SURVIVE that fails under block resampling carries the label "fails under block
    resampling".
18. (a-tail): (a) with the tail offset q90(ours) - q90(N) of section 8.
19. Clock: pairs removed in epochs where a station within 50 km had a confirmed timing correction
    (/wd1/mdenolle_data/catalog_v6/v6.1/pick_timing_confirmed_epochs.csv: 2 epochs, both in 2016 at XD stations MH07 and
    MG07, outside W; the control is therefore identical to the primary and is reported as such).
20. Matched vs unmatched: distribution of our depths for set-E / abc events with and without a Niksejel partner per
    segment (does pairing depend on depth?), labelled as a post-commit selection diagnostic.
21. (a-decl): (a) on Q2 set E without sequence events and the offset from sequence-free pairs (reported only).

## 14. Post-hoc changes and code fixes
(every change after the commit, with time (clock), reason and effect; labelled post-hoc in the report)
- 2026-11-30 06:49-06:51 PST: known-answer checks (h), (i), (ii), (iii) all passed at the first run (checks.csv); no
  code fix was needed before any gate number was read.
- Code fix, 06:53 PST (pairs stage crashed before writing any number): cell-block identifiers were built with an
  invalid numpy string addition; and the block bootstrap could not hold the two-reading tail statistic. No rule change.
- Implementation details not fixed by the rules (no effect on any category): the matching ran on all located v6.1
  events against all Niksejel events and the P_all cuts were applied to the pairs afterwards (as in the inventory
  counts); every bootstrap call restarts its registered seed; the (a-cal) draws use the same block type (UTC day or
  cell x deployment year) that (a) used for that reading.
- 06:59-07:10 PST: Monte Carlo precision rule triggered for (a) and (a-cal) (GP R1 P_far+ 0.950 at 1,000 draws); both
  rerun with 10,000 draws (Q.NDRAW = 10,000, Q2 seed for the main draws, 10,000 offset draws); the rerun decides.
- Code fix, 07:11-07:12 PST: the system curl fails under the pixi LD_LIBRARY_PATH; the moment-tensor downloads use
  Python urllib. Runs with no unit (Liu S3) crashed the gate code; they are now NOT COMPUTABLE. No rule change.
- Rule-conforming addition, 07:13 PST: the Gong & Lee (b)-type run. The inventory counted 2-3 pairs for our abc/E
  events, but P_all has 65 GP pairs, so the registered run was computed (the rule asks for it whenever the minimum is
  met; MFZ has none). The first MT run (07:12) only counted the pairs.
- Code fix, 07:14 PST, after the first MT numbers were seen: tensors whose preferred product carries no derived
  magnitude were dropped by the Mw < 5.5 cut; the ComCat event magnitude is now used for them. Control 11 (pooled
  P90) used seeds other than its registered 2026113111; corrected. Both before the final end-to-end run.
- Seeds not in the table (secondary sources only, no power over the verdict): Liu runs 2026113200, Gong run 2026113201.
- Post-hoc clarification of section 11: the three-way closure as written, median of (ours - N) + (N - L) - (ours - L),
  is zero by construction for any triplet; the report gives median(ours - L) - median(ours - N) - median(N - L).
- Effect of the 07:14 MT magnitude fix: matched ours - MT pairs with Mw < 5.5 went from 22 to 24 (GP) and 22 to 23
  (MFZ); the Niksejel - MT set (n 11) and the weakening rule (no downgrade) did not change.
- 2026-11-30 07:21 PST: first end-to-end driver run (code commit a358676e) stopped after the decisive runs: an
  uncommitted wording edit of ngeo_gorda_report.py had a syntax error, so the flagged-computation step failed (set -e).
  Fixed and committed (a316e773); the driver was rerun end to end 07:32:43-07:50:53 PST from a316e773: known-answer
  checks passed again, precision rerun of (a), (a-cal), verdict INCONCLUSIVE (MARGINAL), gate FAIL; the report
  /wd1/mdenolle_data/paper_plan/ngeo_gates/gorda_depths/report.html was written at 07:50 PST.
- 2026-11-30 07:55-08:04 PST: adversarial verification by three lenses (data, statistics, novelty) on the results
  commit a641486f. No computational error in the gate result; none refuted the verdict. Outputs in
  /wd1/mdenolle_data/paper_plan/ngeo_gates/gorda_depths/verify_{data,stats,novelty}/.
- Omissions fixed after the verification (08:09-08:18 PST; no rule change, no registered number or category changed):
  (1) registered controls 19 and 20 had not been computed; ngeo_gorda_post.py computes them (controls_19_20.csv;
  control 19: 0 pairs in the two 2016 timing epochs, identical to the primary). (2) RULES 13.2 item 16 asks for a label
  when control 16 changes a category; verdict() did not write it. verdict.csv now has per-segment extra_labels
  (registered labels; GP R1: "GP (a) BELOW only with sig_z draws") and descriptive_labels (controls 8, 9, 18 and the
  old-side 800 C reading; post-hoc, they restate reported controls).
- Post-hoc additions (08:09-08:18 PST, ngeo_gorda_post.py; reported only, decide nothing): per-unit D90, base
  temperature and apparent half-space age for Q2 main, (b), (b-E), (c-pop), (geom) (post_units.csv); offsets of the
  primary pair sets and P_all by tier, sequence window, d_OBS class, year and longitude band with the registered offset
  statistic (post_offset_subsets.csv); (a-strat): Q2 main shifted by the P_all offset of each event's dist_min class
  (classes <= 15, 15-30, > 30 km; point offsets; Q2 seed) (post_a_strat*.csv); Niksejel depth shares in the bands
  26.0-28.5 km (GP) and 12.5-17.5 km (MFZ), which the verifiers chose after seeing the depths
  (post_niksejel_depths.csv); MFZ by year (post_mfz_years.csv); M >= 5 mainshocks with windows and ComCat centroid
  depths (post_mainshocks.csv); v6.1 region-label check (post_region_check.csv). No new seed: the offset bootstraps
  reuse the registered off_day/off_cell seeds, (a-strat) Q2's main seed, the unit runs the registered (b), (c-pop),
  (geom) and control-1 seeds.
- Report changes after the verification: verdict box, claims, novelty (Kohli & Warren 2020; Kohli et al. 2021; Hill
  et al. 2015; Pollitz, Guns & Yoon 2025; Behn et al. 2007; Roland et al. 2010; Journeau et al. 2026; Ren 2025 thesis
  unverified), a Nature Geoscience assessment, manuscript bullets, limitations and a Verification section. The
  registered verdict is stated first and is unchanged: INCONCLUSIVE (MARGINAL), gate FAIL.

## 15. Outputs
- Tables (git): data/paper_plan/ngeo_gates/gorda_depths/{checks, false_match, spikes, pairs_summary, offsets,
  calibration_blanco, decisive_runs, controls, mt_offsets, verdict}.csv; inventory/ (pre-commit).
- Big: pair tables, draws_*.npz, figures, report.html (self-contained, data-URI figures, Crameri colour maps
  batlow/roma/vik/lipari, categorical Okabe-Ito or batlowS).
- Report contents: question; rules and commit time; data and independence statement; datum table; matching and
  false-match null; offsets; calibration; the decisive runs per segment; verdict; controls; MT/Gong/Liu; what was seen
  before; novelty; limitations; manuscript bullets (bullets only); reproduction command.
- Driver run_ngeo_gorda.sh stages: checks -> match -> offsets -> calibration -> decisive runs -> controls -> MT ->
  verdict -> figures -> report. A failed check stops the driver.

## 16. Known risks
1. GP is likely underpowered with the primary catalog (section 10.1): Niksejel detects few of our near-OBS GP events
   (P_E 5, P_abc 22); its GP events are mostly the 2014 M 6.8 sequence (773 of 988 in 2014; 881 of 988 in GK windows),
   mostly > 15 km from the nearest OBS (99 of 988 within 15 km).
2. Shared station geometry: Niksejel uses the same OBS; if the depth error is set by geometry (our B4 study found depth
   growing with station distance in every Gorda subarea), Niksejel can share it. (geom) and the Blanco calibration by
   d_OBS class address this only partly (Blanco 2012-13 had the dense X9 array).
3. Niksejel method undocumented: velocity model, locator, datum, uncertainties unknown; no per-event errors.
4. Datums unknown for every independent source; R1/R2 differ by about 3 km offshore, the size of the Blanco offset; a
   datum above sea level makes R1 too deep (section 4).
5. Different populations: (b) pairs and (c-pop) sample other GP events than Q2's E clusters near OBS; the claim is about
   the segment base, so a population difference is a real limitation, not a technicality.
6. A constant offset (a) under-corrects if the deep tail is more biased; (b), the tail checks and (a-tail) bound this.
7. Segment assignment depends on epicentres; v2 found epicentre shifts of a few km at MFZ, which can move events
   between MFZ, GP and MTJ ((c-pop) uses the independent epicentres).
8. Isotherm models are Q2's (conductive; no hydrothermal cooling, no shear heating); MFZ uses the two-sided mean
   geotherm across a large age contrast (old-side variants reported, section 9.5); these choices are inherited, not
   tested here.
9. Twelve decisive runs per segment plus eight sequence-free runs lower the power: a real effect can come out
   INCONCLUSIVE. Accepted for a headline.
10. MT: few matched events, coarse depth grids, continental 1-D models offshore, centroid-hypocentre difference.
11. Competition: Ren, Lange & Grevemeyer (GEOMAR) report deep Gorda clusters to about 40 km along the Mendocino
    transform from the same OBS data (EGU 2025; paper listed as under review); a published version may anticipate the
    observation; Niksejel & Zhang may also publish.
12. Niksejel shows only 4 Gorda Ridge events by own epicentre against thousands in v6.1: its completeness or spatial
    selection differs from ours in ways not documented.
13. Monte Carlo sampling at thresholds (Q2 lesson): handled by the 10,000-draw rule.
14. Gardner-Knopoff windows are long for M 6.8 (905 days); the sequence-free GP sample may be small. Accepted: a
    thermal-limit headline must hold outside the sequence.

## 17. Everything already seen (by anyone) that could bias the test
- Q2 (all of report_q2.html, groups/answers tables): GP +9.0 / +11.3 km and MFZ +12.2 / +15.6 km below the HSC / GDH1
  800 C isotherms; MFZ +17.8 (two-sided) vs +10.8 km (old side) below HSC 600 C; lit_med GP +5.9, MFZ +9.1 km; Lange
  depths put Blanco's base at the 600-800 C isotherms; ours minus Lange about +3 km at Blanco (A-B +3.17, p10 -1.31, p90
  +9.87; A-C +1.01, p10 -2.59, p90 +11.16 km); Gorda Depression paired +9.6 km (n 23); external-data job: 95-96 % of
  deep GP/MFZ events below the half-space 600 C isotherm; Q2 status log: Gorda plate p90 about 26 km bsf.
- Depth-literature comparison of 2026-11-24 (depth_literature.html, catalog B4, before v6.1): Gorda interior B4 median
  22 km bsf, 8-12 km below the thermal limit, +3 to +6 km for events with an OBS within 10 km; depth grows with
  station distance in every Gorda subarea; B4 minus ANSS +6.5 km in Gorda (215 matches); Mendocino B4 minus NCSN +3.4
  km overall, +8.8 km offshore (219), +4.0 km in the eastern MFZ repeater zone; literature numbers quoted there
  (Rollins & Stein 2010 large events median 14.6 km; Choy & McGarr; Ren et al. 2025 EGU).
- Plate boundaries v2 (pbv2_bias.py, 2026-11-27): Niksejel, Gong, Liu, Lange and Zhou epicentres compared with ours
  (across-strike shifts, own MFZ axis positions; bias_tests.csv: Niksejel vs v6.1 at MFZ 304 pairs, across-strike
  median -2.2 km, horizontal 5.1 km). Epicentres only; no depths.
- This stage: the first data rows of each file (Niksejel 4 rows at 48.3-49.0 N; Gong 4 rows near the coast at
  40.3-40.8 N, 123.5-124.7 W; Liu S1/S2/S3 first 3 rows, S2 rows are 2016 MFZ-area events; Lange first 6 rows at
  Blanco and the 10 malformed rows without their depth field). No depth of any GP or MFZ test-unit event of an
  independent catalog was looked at.
- This stage: all inventory counts, time spans, match counts, station-distance counts, selection diagnostics,
  mainshock list and sequence-window counts in inventory/*.csv, and the coverage map. The choice of P_all for (b), of
  the P_E -> P_abc fallback for (a), of (geom) on the independent population, of the 40-event minimum, of the 5 s /
  25 km tolerance and of the GK windows was made after seeing these counts (not after any depth value).
- The PI's and coordinator's expectations in D-B118 and the gate brief, and the reviewer's notes (which outcome is most
  likely, which sources are expected to help).

## 18. Novelty and literature (web scan 2026-11-30; full citations, DOI where verified)
Source of the 800 C threshold and the oceanic intraplate depth limit:
- Wiens, D. A., & Stein, S. (1983). Age dependence of oceanic intraplate seismicity and implications for lithospheric
  evolution. J. Geophys. Res., 88(B8), 6455-6468 (oceanic intraplate earthquake depths bounded by about the 700-800 C
  isotherm). Whether this compilation includes Gorda events was not checked; the report states this.
- Chen, W.-P., & Molnar, P. (1983). Focal depths of intracontinental and intraplate earthquakes and their implications
  for the thermal and mechanical properties of the lithosphere. J. Geophys. Res., 88(B5), 4183-4214 (same; not checked
  for Gorda events).
Deep Gorda and Mendocino seismicity was reported before:
- Choy, G. L., & McGarr, A. (2002). Strike-slip earthquakes in the oceanic lithosphere: observations of exceptionally
  high apparent stress. Geophys. J. Int., 150(2), 506-523. doi:10.1046/j.1365-246X.2002.01720.x. Gorda high-apparent-
  stress events in the upper mantle at 7-29 km (broadband depths, below the sea bottom), two at 26 and 29 km. In a plate
  younger than 10 Myr these already lie below a conductive 800 C isotherm: deep large Gorda events are not new.
- Wei, M., & McGuire, J. J. (2014). The Mw 6.5 offshore Northern California earthquake of 10 January 2010: Ordinary
  stress drop on a high-strength fault. Geophys. Res. Lett., 41, 6367-6373. doi:10.1002/2014GL061043.
- Ren, Y., Lange, D., & Grevemeyer, I. (2025). Intraplate deformation and mantle shear zones in the Gorda plate driven
  by the northward migration of the Mendocino triple junction. EGU General Assembly 2025, EGU25-17345.
  doi:10.5194/egusphere-egu25-17345. Same CI OBS data, PickBlue picks, 14,057 events; deep clusters to about 40 km
  along the Mendocino transform; no isotherms. A web search on 2026-11-30 finds only the abstract, no paper.
- Pollitz (2025). Rupture process of the Mw 7.0 December 5, 2024 offshore Cape Mendocino earthquake. Geophys. Res.
  Lett. doi:10.1029/2025GL115613 (author list not verified).
- Rollins, J. C., & Stein, R. S. (2010). J. Geophys. Res., 115, B12306. doi:10.1029/2009JB007117.
- Smith, S. W., Knapp, J. S., & McPherson, R. C. (1993). J. Geophys. Res., 98(B5), 8153-8171. doi:10.1029/93JB00026.
- VanderBeek, B. P., & Toomey, D. R. (2019). J. Geophys. Res., 124, 8565-8583. doi:10.1029/2019JB017707.
Seismicity at or below 600-900 C elsewhere:
- Yu, Z., et al. (2021). Sci. Adv., 7(15), eabf3388. doi:10.1126/sciadv.abf3388 (Romanche, 700-900 C mantle).
- Leptokaropoulos, K., et al. (2023). Nat. Commun. doi:10.1038/s41467-023-41403-6.
- Kuna, V. M., Nabelek, J. L., & Braunmiller, J. (2019). Nat. Geosci., 12, 138-142. doi:10.1038/s41561-018-0287-1.
- Lange, D., Ren, Y., & Grevemeyer, I. (2026). J. Geophys. Res. Solid Earth, 131(5), e2025JB031584.
  doi:10.1029/2025JB031584.
- McKenzie, D., Jackson, J., & Priestley, K. (2005). Earth Planet. Sci. Lett., 233, 337-349.
Verdict on novelty (to be restated in the report with the result): deep (mantle) seismicity in the Gorda plate and
along the Mendocino transform is not new (Choy & McGarr 2002; Wei & McGuire 2014; Ren et al. 2025; Pollitz 2025), and
large Gorda events already lie below a conductive 800 C isotherm (Choy & McGarr 2002). The new part would be the
microseismic base of GP and MFZ, with cooling-model variants and independent-depth checks, below the 800 C isotherm
that Wiens & Stein (1983) and Chen & Molnar (1983) identify as the oceanic limit. Highest risk: Ren, Lange & Grevemeyer
with the same OBS data.
