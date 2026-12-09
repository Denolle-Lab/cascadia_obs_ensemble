# Pre-registration: F2a stage 2 (tile t10_45 relocated on the corrected OBS station leg)

DRAFT/TEST RUN: the region config is not signed off. Nothing here is a product; every arm is a candidate (A5).

This file is registered when it is committed to git before any result file of stage 2 exists and before any
location on the corrected grids (gate M7). Sections 1 to 8 are not edited after that commit; every change and every
output that was not registered goes in section 9. It holds no number derived from the v6.3 picks or locations except
the event count (163).

- Study id: 20261208-depth-fix. Stage: F2a stage 2 (relocation agent). Plan card: plans/F2a_stage2_relocate.yaml,
  ledger EL-149 (go-with-notes; experiment_key catalog-build/obs-station-leg/nll-tile-fix, run 2 of that key: what
  changed is the corrected grids of stage 1, EL-147). Stage 1 plan EL-125. Verifiers of stage 1: VF2a, EL-148.
- Drafted at: 2026-12-09 02:40 PST (from `date`). Includes the three additions of the study lead from verifier VN1a-A
  (EL-150, received 02:38 PST, before this file was committed): matcher path, grid-level pile-up metric and reading
  rule, two-root rule for near-OBS S-P.
- Region config: not signed off (draft/test run only, CONSTITUTION rule 12).
- Ledger notes carried: LEDGER_LOOP (run 2 of the key; what changed is the corrected grids); F2 (nine PI doubts on
  offshore depth and station terms: this stage is the region-by-region comparison with published studies and
  independent catalogs; nothing is built on it); F6 (failed blocking gate: the production grids fail G6 at the OBS;
  a diagnosis that traces the cause may run; nothing is registered, uploaded or built on it).
- Privacy: the v6.3 picks, associations and locations (I. McBrearty, unpublished) and everything derived from them stay
  in the private run folder (F/F2a/stage2 under the study folder, and /wd4/mdenolle_depthfix/F/F2a/stage2).

## 1. Question

Does removing the station-leg forward error at the tile OBS (F2a stage 1) change the OBS terms and the depths of the
163 events of production tile t10_45, and by how much, against v6.3, the network 1D baseline and the matched
independent references, once the effect of the pick set is separated from the effect of the operator?

## 2. Hypotheses and discriminating predictions

| id | hypothesis | prediction if true | prediction under the alternatives | observable |
|---|---|---|---|---|
| Hc | the production station-leg error acts as a per-station constant at the tile events, which station terms absorb | with refitted terms, abs(median(H2_T - C1_T)) < 1 km; at the OBS, S term change (new - old) about d, the F2a old-minus-new time of that station (R3) | Hd: > 2 km; Hp: the pick-set effect dominates | S1 on H2_T - C1_T; S3 |
| Hd | the depth-dependent part of the error matters | abs(median(H2_T - C1_T)) > 2 km | Hc: < 1 km | S1 |
| Hp | the pick-set change (all picks to the 11 corrected stations only) moves depths more than the operator change | abs(median(C1 - C0)) > abs(median(H2 - C1)) at the same term state | Hc, Hd: the operator effect is at least as large | S1 on both pairs (R2) |

Origin (addendum A2): Hc and Hd are the card's prediction (EL-149, from EL-125 and EL-147). The F2a per-station
old-minus-new times (F2a_notes.md section 4, computed at the v6.3 it2 hypocentres) were seen before registration;
they are used only as the comparison column of R3 and are not copied here. Label: known before registration.

## 3. Data and units fixed in advance

**Event set.** The 163 events of production tile t10_45: /wd4/mdenolle_v63_v052/run/v63/plan/obs/t10_45.obs (md5
04a5ba45e793566af8c63ee6b4daaa11), job t10_45 of the production plan. Fixed for every arm. Every event gets one row in
every arm (LOCATED, REJECTED with its boundary code, or NO_ROW with the reason, e.g. fewer than 5 usable phases).

**Corrected stations (11).** J61A.7D, J61C.7D, J63A.7D, J63B.7D, J63C.7D, J68A.7D, J68C.7D, J69C.7D, KEMF.NV, NCHR.NV,
OZB.CN.

**Recipe common to every NLLoc arm.** The production v6.3 recipe, called through the production code
(workflow/10_tomography/b4_v6_reloc.py cmd_nll / cmd_lss on a root holding only this tile): NLLoc md5
784273841910f10a66a46b37cc6ce35d, EDT_OT_WT (LOCMETH EDT_OT_WT 9999.0 5 ...), LOCGAU 0.2 0.0, no LOCGAU2, oct-tree
(LOCSEARCH OCT 6 6 9 0.02 40000 2000 0 1), LOCGRID 66 66 86 -283.0 396.0 -5.0 1.0 1.0 1.0 (the tile box),
LOCTOPO_SURFACE /wd1/mdenolle_data/reloc_v5/topo/topo_15s_cons_merged_eft.bin 0 (md5 aaf46fe4321b016c9f993c404d12ce22),
minimum 5 phases, at most 6 processes, nice 15.

**Arms.**

| arm | grids read for the 11 corrected stations | grids for every other station | picks | phase |
|---|---|---|---|---|
| C0 | production v0.5.2 base (tile links: fine 1 km or wide 2 km; manifest md5 24889b5846bbe1fa7c06b25b7e4a998e) | production base | all | 2a |
| C1 | production base | (none needed) | only the 11 corrected stations | 2a |
| H1 "mixed operators" | corrected 'hung', 0.25 km nodes only | production base | all | 2b |
| H2 | corrected 'hung', 0.25 km nodes only | (none needed) | only the 11 corrected stations | 2b |
| G2 | corrected 'gap', 0.25 km nodes only | (none needed) | only the 11 corrected stations | 2b |

Each arm runs at it0 (no terms; label = arm name) and with the term chain (label = arm name + "_T", the it2 pass).
Corrected grids: hung /wd4/mdenolle_depthfix/F/F2a/hung/real/dx0.25_d2/<sta>/out/0.25km/ (OZB.CN under dx0.25_d0);
gap /wd4/mdenolle_depthfix/F/F2a/real/dx0.25_d2/<sta>/out/0.25km/; md5 per grid as recorded in each station's
info.json and in F/F2a/manifest.json (md5 4d38bd5557104039d6a7cda992686e7a); phase 2b checks every file against them
before reading. The 0.5 km and 1 km node grids beside them fail G6 and are never read. Phase 2b starts only after the
study lead confirms that both VF2a verifiers (EL-148) passed.

**Term chain (the production one that took v6.3 from it0 to it2).** Loc2ssst (md5
bcebbbd5e39549272fcf9eeaf29eb0fe) two passes, CharDist 9999 km then 16 km, LSPHSTAT 0.6 6 300.0 1.0 2.0 30.0,
WeightFloor 1e-7, LSGRID spacing b4_v6_ssst.lsgrid_km, accumulated corrections, D-B128 path scaling, no zero-mean, no
damping; it1 and it2 located on the corrected grids of g0 and g1. Input events: the arm's own 163-event tile only
("tile-only chain"). Reason: the production halo (events of the tiles within 50 km) cannot be relocated on the
corrected grids, which exist only on this tile box, and its picks belong to the full pick set. The Loc2ssst output
grid keeps the input grid's own nodes: 1 km on the tile box for production grids (as production), 0.25 km for the
corrected grids (the only spacing that passes G6). Control C0_Thalo (section 6) runs the chain with the production
halo inputs for C0 only.

**Depth units and datum.** Depth = true depth (Earth-flattening undone), km below sea level, positive down;
bsf = depth - seafloor depth, seafloor = the merged solid surface at the arm's own epicentre (b4_catalog.surface_km);
flattened depth z' is kept for the pile-up metric. Times in s; term changes new - old.

**References (score only; never used to fit).** Pairs are fixed once by matching each reference to the v6.3 nll3d
catalog (catalog_b4_v6.3.csv) epicentres and times with I. McBrearty's bipartite matcher (D-B171) at
/wd1/mdenolle_data/paper_plan/tools/event_matching/event_matching.py (private; md5
063a92c88a6b7c0ae4b846b37750d935), match_catalogs(distance='epicentral', temporal_win=10 s, spatial_win=50 km), as N1a
(n1a_select.py), so every arm is scored on the same pairs. Only pairs whose v6.3 event is one of the 163 count.
- Hutchinson 2023 (Nootka; Table A2; bsl): all pairs, and the seaward subset (reference seafloor below -2 km, N1a rule).
- Morton 2023 (ds01; ERZ <= 10 km; events at exactly 7.00 km excluded as fixed trial depth). Two readings carried for
  each pair (LD2, morton2023_datum.md): depth as given (station-surface datum) and depth + water depth under the
  controlling stations (bsl estimate; here the seafloor depth of the merged surface at the Morton epicentre). Scored by
  Morton model region (SI Fig. S8 as read in LD2); a pair whose region cannot be assigned is listed, not pooled.
- ComCat (data/datasets_anss/anss_2010-15.csv; bsl): events with a fixed default depth (exactly 10.00 or 35.00 km
  with no depth error) are excluded and counted.
- ComCat moment-tensor centroids (data/focal/comcat_mt.csv, mt_depth; centroid, not hypocentre): scored separately.
- Spikes: for every reference, any depth value (to 0.01 km) held by 3 or more of its matched pairs is reported, and
  that reference is scored with and without those pairs (N1a-D9 rule).
- Near-OBS S-P: used only if at least 5 events have a picked OBS within 5 km of their C0 it0 epicentre. If used, both
  roots per event are computed (the deep root and the shallow root 0.35-1.5 km bsf that a sediment-interface
  refraction allows, VN1a-A), ambiguous events (both roots fit) are flagged, the score uses the unambiguous events and
  the ambiguous ones are reported separately. Otherwise NOT COMPUTABLE with the count.
- Every reference with fewer than 5 pairs among the events compared: pairs listed one by one, no verdict.
- Comparison columns, not references: v6.3 it0 and it2 (production hyps of t10_45) and the final v6.3 catalog row.

**Network 1D baseline (arm N1D).** No D-B157 arm holds tile t10_45 (sets/events.csv and arms_c/assign.csv of
/wd4/mdenolle_v62/sens have 0 rows for it). Built here with `seismo locate1d swap-test` on the same picks: the PNSN
model that the D-B157 rule assigns (Hypoinverse node weights of Stone et al. 2018 ds04/ds05 at the C0 it0 epicentre,
largest weight; Vs = Vp/1.78), datum = model surface with every station on it (Hypoinverse CRH convention, D-B157),
depth grid 0-60 km below the surface at 0.25 km, epicentre box +-20 km at 1 km around the C0 it0 epicentre,
--flatten, L2 misfit with origin time fitted (the tool's method, not EDT), pick weights 1/err^2 from the obs file.
Depth bsl = depth below the surface + seafloor depth at the N1D epicentre. Swap partner in the same call: the v0.5.2
column at the tile centre (x -245.5, y 433.5 km) from its seafloor down, same datum (model-controlled flag:
the tool's |dz| > 3 km at equal misfit). Events whose best depth is at the grid edge are counted, never moved.

**Flags where G6 is not established on the corrected grids** (F2a_notes.md, "what does not pass"), per event and arm,
at the arm's own hypocentre: F_shallow = a pick at a corrected station and bsf < 0.5 km; F_J69C = a J69C.7D pick,
epicentre within 12 km of J69C.7D and bsf < 2 km. Flags never move or drop events; every score is given on all events
and on the unflagged ones.

## 4. Statistics (registered)

Shared-event rule: a comparison of two arms (or of the arms scored together against one reference) uses only the
events LOCATED in every arm of that comparison; the n is given. Each arm is also described on its own located events.
Intervals: event-level bootstrap 95 % (2,000 resamples, seed 1, sl2_decide.med_ci). The tile is one 25 km block, so
the interval is optimistic (no block bootstrap possible); every table says so.

- S1 depth change per arm pair: dz = depth(A) - depth(B), median, quartiles, interval, n, share deeper. Pairs: C1-C0,
  H1-C0, H2-C1, G2-H2, H2-H1, each at it0 and _T; X_T - X for every arm (term effect); every arm - v6.3 it0, - v6.3
  it2, - N1D.
- S2 term per station-phase: the mean accumulated SSST correction T_g1(x) - T_base(x) read with the production
  trilinear rule at the it2 hypocentres over the station-phase's arrivals of LOCATED events (n), and the median it0
  and it2 residual (production static-term rule = median it0 residual).
- S3 term change (G7 table): for each corrected station-phase, old term (C0_T or C1_T) and new term (H1_T or H2_T),
  dterm = new - old, the F2a old-minus-new time d (median over picked events, F/F2a/old_minus_new_hung.csv md5
  e37df84b15df80ea1449eda08aac722c; gap: old_minus_new_gap.csv md5 55913e13f04f9028ff834083a6d7cd3f) and dterm - d.
- S4 matched-reference offsets: per reference and arm, median of (arm depth - reference depth), quartiles, interval,
  n; per pair change of the absolute offset between arms (R4).
- S5 physical bounds per arm: located; at or above the seafloor (bsf <= 0); above the NLLoc floor (h_floor < 0);
  floor-pinned (h_floor < 1.5 smallest oct-tree node z); deeper than CP-NE-2 (22 km bsl; pass <= 10 %, hard <= 20 %);
  rejected at the bottom or a lateral face.
- S6 rows accounted per arm: events in, rows by status, NO_ROW with reason; arrivals given (obs) against used
  (NLLoc "will be used") per event and in total; for C1, H2, G2 the count of events with fewer than 5 picks at the
  11 stations (cannot be located), reported, not dropped silently.
- S7 grid-level pile-up per arm (VN1a-A): share of located events with flattened depth z' within 0.1 km of a
  whole-km level (even spread 0.20), share within 0.025 km of a 0.25 km level (even spread 0.20), and the histogram of
  z' in 0.25 km bins.
- S8 flags: counts of F_shallow and F_J69C per arm.
- S9 C0 gate and C0_Thalo reproduction: per event status, dz', dh, dt against v6.3 it0 (C0) and v6.3 it2 (C0_Thalo).

Code: workflow/13_depth_fix/station_leg/sl2_*.py on branch study/depth-fix; decision functions in sl2_decide.py
(md5 at registration b38a990b69578806c889507d2601061b; must not change after registration).

## 5. Decision table (reading rules; thresholds fixed now)

| rule | condition | verdict |
|---|---|---|
| R0 C0 gate (blocking) | C0 it0 against v6.3 it0: same status for every event; abs(dz) and dh <= 0.01 km for every event located in both | pass: continue; fail: stop and hand back |
| R1 operator size, on H2_T - C1_T (and at it0 on H2 - C1) | n < 10 shared | NOT COMPUTABLE |
| | abs(median) < 1 km | SMALL (Hc's prediction met); on production grids below the readability level (R5) |
| | 1-2 km | INTERMEDIATE (inconclusive) |
| | > 2 km | LARGE: the depth-dependent part matters; the production grids need the fix before any catalog work (Hd) |
| | interval in one class | 'resolved', else 'unresolved' |
| R2 applicability | abs(median(C1 - C0)) > abs(median(H2 - C1)) at the same term state | the exclusion arm cannot be read as an operator effect; the operator effect is then read only from H1 - C0, labelled "mixed operators" |
| R3 terms (G7) | per corrected station-phase with >= 10 term arrivals in both arms: abs(dterm - d) <= max(0.10 s, 0.25 abs(d)) | ABOUT_D (the old term carried the operator error), else NOT_ABOUT_D; fewer arrivals: NOT COMPUTABLE |
| R4 references (A8) | per reference with >= 5 pairs: interval of median(abs(new offset) - abs(old offset)) below 0 / above 0 / straddles 0 | TOWARD / AWAY / NOT_RESOLVED; a step that moves AWAY from any reference is reported as such (catalog-build A8 stop for any build) |
| R5 readability (VN1a-A) | per-event depth changes below about 1 km between arms that read production 1 km grids for the controlling stations | not readable on the production grids (depths pile up at grid levels): reported as "below the production-grid readability level", never as "no change" |
| R6 physical bounds (A1) | any event at or above the seafloor or above the floor in an arm that had none in C0 | stop that arm, trace the computation, report; never clamp |
| R7 network 1D (A6) | the corrected or production arm is worse than N1D against a reference by more than the interval | reported against gate network_1d_baseline (advisory here: tile diagnosis) |

## 6. Controls

- R0 C0 gate (blocking, before anything else is scored).
- C0_Thalo: C0's tile hyps plus the production halo hyps (v6.3 it0/hyp and it1/hyp of the halo tiles listed in production
  g0/g1 setup.json) through the same chain; states how closely C0 with terms reproduces v6.3 it2 (S9). Advisory.
- Pick-set control C1 (separates the pick-set effect from the operator effect, R2).
- Column-definition control G2 against H2 (phase 2b).
- Network 1D arm N1D and the swap test against the v0.5.2 tile column.
- Physical bounds (S5) and pile-up (S7) on every arm.
- Depth reliability on C0 and C0_T where cheap: `seismo depth above-surface`, `seismo depth no-clamp`,
  `seismo depth station-trend`; nearest-station jackknife with NLLoc on C0 it0 (drop the nearest picked station).

## 7. Power from counts

At most 163 events, one 25 km block (n_eff for spatial blocking = 1: every interval is event-level and optimistic).
The number of events located with only the 11 corrected stations' picks is not known before C1 runs; R1 and R2 are
NOT COMPUTABLE below 10 shared events. Synthetic study through sl2_decide.py (checks/synthetic/, before any real
data; 200 replicates, two seed bases, heavy-tailed t3 scatter): every verdict of R1-R4 is reachable at the real sizes;
at n = 163 with no planted change the LARGE verdict never occurred; verdict classes agree between seed bases within
0.06 in share, the 'resolved' qualifier within 0.15 (at n = 20).

## 8. Registered outputs (machine-readable)

```yaml registered
study: "20261208-depth-fix/F2a-stage2"
question: "Does the corrected OBS station leg change the OBS terms and the tile t10_45 depths, separating pick set from operator?"
registered_at: "2026-12-09T02:41:13-08:00"
registered_outputs:
  - path: checks/c0_gate.json
    statistic: S9
  - path: checks/rows_accounted.csv
    statistic: S6
  - path: tables/depth_change_pairs.csv
    statistic: S1
  - path: tables/terms_by_station.csv
    statistic: S2
  - path: tables/term_change_g7.csv
    statistic: S3
  - path: tables/reference_scores.csv
    statistic: S4
  - path: tables/physical_bounds.csv
    statistic: S5
  - path: tables/pileup.csv
    statistic: S7
  - path: tables/flags.csv
    statistic: S8
  - path: tables/c0_thalo_vs_v63_it2.csv
    statistic: S9
  - tables/n1d_baseline.csv
  - tables/per_event_depths.csv
  - tables/decisions.json
```

## 9. Deviations log

```yaml deviations
deviations:
  - id: DEV-001
    date: "2026-12-09 02:40 PST"
    kind: deviation
    change: "No three independent reviews before the registering commit (preregister skill step 5): this agent has no reviewer to call. The study lead's three additions from VN1a-A (EL-150) are included. Review is left to the stage-2 verifiers."
    reason: "no reviewer available in this session"
    affects: [all]
post_hoc_outputs: []
```

## A. Addendum

A1 frozen inputs: event set obs (md5 above); production grids (manifest md5 above); corrected grids (info.json md5);
F2a old-minus-new tables (md5 above); reference files as listed in section 3 (md5 in manifest.json of stage 2);
decision code sl2_decide.py (md5 above).
A3 claim inputs: depths and epicentres of the arms; term values; no magnitudes; no velocity claim.
A4 systematic-bias control: every depth is model-controlled until shown otherwise; no absolute depth is claimed from
any arm; scores against references are descriptive of this tile.
A6 reviews: none before the commit (DEV-001).
