# S1 rules: scoring the B3 depth arms against independent references (written before any relocated arm exists)

Interpretation agent of the depth-fix study, stage S1, plan EL-266, under PI decision D-B180 (2026-12-11 05:58 PST).
Drafted 2026-12-11 from 07:13 PST (from `date`); registration time below and in the commit. DRAFT/TEST RUN: the region
config has `signed_off: null`, so nothing scored here is a product. Rules only: no pick, hypocentre, count or other
value of the collaborator's unpublished catalog is in this file; counts, power tables and results stay in the private
run folder (S1/). The rule accepts no catalog: acceptance stays with catalog-validate G2 and the literature priors.

## 1. Question

Does the Bayesian minimum 1-D relocation move offshore depths closer to the independent references than v6.3, at
Nootka-Explorer seaward and at Blanco, side by side with the network 1-D arm? A real depth-velocity trade-off is
reported as posterior width (W), not tested away. Only differences larger than the location error count.

## 2. Arms and comparison rows

- **V**: v6.3 (v0.5.2 3-D model plus SSST, the full pick set); depth in km below sea level (bsl), error sigma z
  (NonLinLoc).
- **C-full**, **C-250**: network 1-D arm, J1 (Stone 2018 ds03), D-B157 arm C recipe; the full pick set, and the picks
  within 250 km.
- **B**: Bayesian relocation, picks within 250 km, NonLinLoc in 50-200 posterior draws (a 1-D column plus station terms
  per draw). Per event: median depth over the draws where it is LOCATED, q05 and q95 of those depths. An event counts
  as located in B when it is LOCATED in at least half of the draws and in at least 25 draws. If B3 reports its two
  seeds as distinct posteriors, each seed is scored and a word that differs between seeds is "seed-dependent".
- Rows per tile (X against Y): **B vs V** (headline), **C-250 vs V**, **C-full vs V**, **B vs C-250** (same picks: the
  Bayesian column against the published network column), **C-250 vs C-full** (the pick cut alone).
- Reading fixed now: a gain of B over V is credited to the Bayesian column only when B vs C-250 also improves; when
  B vs C-250 is "no change" and C-250 vs V improves, it is credited to a 1-D column with picks within 250 km.

## 3. Data fixed now

- **Events**: the I1 relocation sets. Scored set = events located in V, C-full, C-250 and B (common set). Events not
  located in an arm are counted per arm with the reason; V's measures on those events are printed beside.
- **Pairs**: the I1 matches (the project bipartite event matcher, epicentral, 10 s / 50 km; D-B171 as amended by
  PQ19), made on v6.3 times and epicentres and frozen: the same pairs score the 4 arms.
- **References** (depths converted to km bsl before scoring):

| reference | tile | role | datum reading 1 (I1) | datum reading 2 |
|---|---|---|---|---|
| Hutchinson 2023, OSF Table A2 | Nootka | verdict | bsl (stated) | n/a |
| Lange 2026, absolute (Zenodo 16879726) | Blanco | verdict | bsl (inferred) | bsf: add the water depth at the reference epicentre |
| near-OBS S-P (OBS with P and S within 5 km) | Blanco | verdict | bsl, computed (below) | n/a |
| Ren 2023, Data Set S1 | Blanco | reported (Lange's VELEST family) | bsf (inferred) | bsl |
| Morton 2023 (Zenodo 7877487); ComCat | both | context, no direction | Morton: not stated; ComCat: per network | the other datum |

  Not in this rule: Kuna 2020 (no digital catalogue), Merrill 2022 hypocentres (not on disk), Zhou 2024 (on disk, not
  matched). Nootka has 1 usable independent reference, Hutchinson (VB-09), and no near-OBS S-P reference at the 5 km
  rule (I1). Adding a reference before any score is an amendment (A7); after a score, post hoc.
- **S-P depth**: the observed S-P time at the nearest OBS (I1 table), inverted for source depth below that OBS in two
  fixed published columns, the Kuna column (equal to v0.5.2's Blanco top, so V's row is labelled "shared column") and
  Ren's VELEST column, with an exact layered code (VN1a-A's va04_sp_exact or `seismo forward reference`), the sensor at
  its metadata depth and the epicentral distance from the v6.3 epicentre. The roots over 0-30 km below the seafloor are
  listed per event; an event with 2 or more roots is ambiguous. P4 uses the unambiguous events in the Kuna
  column; ambiguous events (deep and shallowest root) and the Ren column are reported.
- **Judges first** (EL-151 rule): before any arm, Lange against S-P (both columns, both Lange readings) and Lange
  against Ren on common events, median difference with its interval.
- **PQ50**: the 5 measures of a tile in 2 readings: (a) the full matched set; (b) without references above the merged
  production surface, with ez > 5 km (Hutchinson read in km, Lange, ComCat), ERZ > 10 km (Morton), not an earthquake,
  or (ComCat) a round depth or a missing or zero depth error. NCCP = 0 and the nc model datum stay in both readings.
  Flag counts are reported.
- **Strata** (reported; no word): Nootka, land-P share s = land P picks / P picks with weight > 0 in the v6.3
  association, land-P-dominated when s > 0.5 (D-B178), and Hutchinson pairs inside or outside Hutchinson's 200 x 200 km
  box centred on 49.25 N, 127.75 W. Blanco, BB200 vertical dead (origin from 2013-09-01T00:00Z) or before, and nearest
  picked OBS at 15 km or less, 15-30 km, beyond 30 km. A stratum with fewer than 20 pairs prints counts only.
- **Blocks**: 25 km cells of the v6.3 epicentre, the same cells for the 4 arms; S-P blocks are the OBS. n_eff =
  `seismo stats block-n --length-km 25` (S-P: the number of OBS). Paired block bootstrap, 2,000 resamples, seeds
  20261211, 20261212, 20261213. A measure is computable with at least 20 pairs and n_eff of 10 or more.

## 4. Measures (3-5 per tile; code: s1_measures.py, section A5)

e_i = max(1 km, e_X, e_Y), the per-event size that counts; e = sigma z for V and C, (q95 - q05) / 3.29 for B. Closer:
|z_Y - z_ref| - |z_X - z_ref| > e_i; farther: the same below -e_i. Width of an arm: q05-q95 for B, z +/- 1.645 sigma z
for V and C.

| id | tile | measure | role | X moves toward the reference when |
|---|---|---|---|---|
| P1 | Nootka | Hutchinson pairs: share closer minus share farther | verdict | the 95 % interval lies above 0 |
| P2 | Nootka | share of Hutchinson pairs more than 10 km from the reference (deeper and shallower printed) | check | X - Y interval below 0 |
| P3 | Nootka | median of z - z_ref, with 1.4826 MAD and 95 % interval | check | abs(median) drops by more than max(1 km, median e_i), interval above 0 |
| P4 | Nootka | share of pairs with the reference inside the arm's width (deeper and shallower printed) | reported | n/a: a wider interval raises it without moving a depth |
| P5 | Nootka | unmatched: share of common-set events (v6.3 epicentre in Hutchinson's box, time in its catalogue span) deeper than 22 km bsl (CP-NE-2: pass 10 %, hard 20 %); the share of Hutchinson's in-box events under more than 1.5 km of water printed beside | check | X - Y interval below 0 |
| P1 | Blanco | Lange pairs: share closer minus share farther | verdict | interval above 0 |
| P2 | Blanco | median of z - z_Lange, 1.4826 MAD, interval (Ren beside) | check | as Nootka P3 |
| P3 | Blanco | share of Lange pairs inside the arm's width | reported | n/a |
| P4 | Blanco | S-P events (unambiguous, Kuna column): share closer minus share farther; median of z - z_SP printed | verdict | interval above 0 |
| P5 | Blanco | share of common-set events deeper than 16 km below the seafloor (CP-BL-2: pass 5 %, hard 10 %), merged surface at the arm's epicentre; it describes the set, which over-samples Lange-matched events, not the region | check | X - Y interval below 0 |
| W | both | B only: median and p90 of q95 - q05; share of events wider than 10 km | reported | n/a |

## 5. Decision table (per tile, per row X vs Y)

A direction counts when the three seeds agree. Measures that are not computable are left out and named.

| word | condition |
|---|---|
| improves | one or more verdict measures toward; no verdict or check measure away |
| worsens | one or more verdict measures away; no verdict or check measure toward |
| no change | no verdict measure moves (check measures that move are printed beside the word) |
| mixed | otherwise, with each measure's direction (expected at Blanco if X moves toward Lange and away from S-P) |
| not computable | no verdict measure computable |

Readings: the word is computed under (a) and (b) and, for Lange, under both datums. When the 2-4 readings give 1 word,
that is the word; otherwise the word is "reference-dependent", followed by the word of each reading. Physical
bounds: per arm, the count above the merged surface and beyond the tile bound (P5 limits) is printed. A depth above
the surface is a computation error: kept, counted, and sent to the relocation stage as a ticket; the word is printed
with that count.

## 6. Figure, verifier test, cost

- **One figure per tile** (private run folder): one panel per verdict reference (Nootka: Hutchinson; Blanco: Lange and
  S-P in the Kuna column); reference depth (x) against arm depth (y), km bsl, equal axes, depth down, 1:1 line and
  +/-10 km band; V grey circles, C-250 open squares, B dots with q05-q95 bars; PQ50 rows hollow; land-P-dominated
  (Nootka) outlined; BB200-dead (Blanco) triangles; DRAFT/TEST and n in the title.
- **Verifier test (one, new)**: P1 and P4 of rows B vs V and B vs C-250 on matched events outside the B3 chain set
  (events whose picks did not shape the column). It holds if the direction matches the full set or is not computable;
  a different direction makes the word "chain events only".
- Cost: scoring under 0.5 core-h; no relocation.

## 7. Power from counts (S1/power/power_P1.csv; synthetic catalogs through s1_measures.py)

Null catalogs: improves or worsens in 0-9 % of catalogs per direction, highest with 10-15 uneven blocks. Improves and
worsens are reached at both tiles when 10-20 % of pairs move; the S-P measure is the weakest (it has the fewest
blocks). Mixed is reached when two powered verdict measures move in opposite directions. P3 and P5 were not simulated.

## 8. Registered outputs

```yaml registered
study: "depth-fix S1: B3 depth scoring (D-B180)"
question: "Does the Bayesian minimum 1-D relocation move Nootka-Explorer seaward and Blanco depths closer to independent references than v6.3, beside the network 1-D arm?"
registered_at: "2026-12-11T07:15:56-08:00"
registered_outputs:
  - path: results/s1_judges.csv
  - path: results/s1_measures.csv
    statistic: P1-P5, W
  - path: results/s1_verdicts.csv
    statistic: words per tile and row
  - figs/s1_nootka.png
  - figs/s1_blanco.png
  - path: verify/s1_heldout.csv
    statistic: verifier test
```

## 9. Deviations log

```yaml deviations
deviations:
  - id: DEV-001
    written_at: '2026-12-11T07:41:17-0800'
    by: study lead
    before_first_score: true
    state_at_writing: 'no C or B arm exists; R1a has written only its G6 and recovery tables; no measure has been computed on any arm'
    change: 'Lange datum. Reading 1 stays bsl, now on the basis of the paper figures (Lange 2026 Fig. 2c p. 8, Sect. 5.3 p. 12; file floor of 3.0 km with 299 of 13,503 events at 3.0 km; S1b, ledger EL-271). Reading 2 (bsf) is demoted to a reported sensitivity: the word uses reading 1 and the bsf word is printed beside it; it no longer makes a word reference-dependent.'
    why: 'S1b read the datum from the source; the bsf reading contradicts the paper figures.'
  - id: DEV-002
    written_at: '2026-12-11T07:41:17-0800'
    by: study lead
    before_first_score: true
    change: 'Hutchinson ez unit. Table A2 ez is in metres (supplement and thesis captions; relative-relocation output layout; S1b, EL-271). PQ50 reading (b) for Hutchinson applies ez > 5 km to ez in metres (ez > 5,000 m) and keeps the above-surface flag; the km reading of section 3 is withdrawn. Flag counts are reported for both unit readings.'
    why: 'The km reading removed 52 of 113 Nootka pairs on a unit error.'
  - id: DEV-003
    written_at: '2026-12-11T07:41:17-0800'
    by: study lead
    before_first_score: true
    change: 'No reference added. Zhou 2024 (Zenodo 12569791; datum not stated, 22.7 % of depths shallower than 3 km, processing undocumented, same X9 stations as Lange) and Journeau 2026 (Zenodo 18501127; paper unread, datum not stated) stay out of the scoring; Kuna 2020 has no public catalogue. Ren 2023 datum reading 1 (bsf) is now stated in the source (S1b).'
    why: 'Datum and processing unknown; adding them would need both datum readings and an unread paper.'
  - id: DEV-004
    written_at: '2026-12-11T13:09:53-0800'
    by: study lead
    before_first_score: true
    state_at_writing: 'no B3 chain and no C arm exists; no measure computed'
    change: 'Scope of step 1 (D-B181, PI 2026-12-11 12:59): Blanco only; Nootka waits. Scored set: the Blanco B3 chain events (picks within 250 km). Arms: V (v6.3 as is); C-250 (J1, the R1a 1-D recipe, the same events and picks, one static P and S station-term pass over the set; the it0 run is printed beside); B (the chain events own joint posterior depths from the 4 B3 seeds, km bsl: median, q05 and q95 of the pooled draws; each seed also scored, and a word that differs between seeds is seed-dependent). C-full is not run. Rows: B vs V (headline), B vs C-250, C-250 vs V. Measures, readings, decision table and figure as registered, Blanco rows only; one figure. The verifier test of section 6 does not run (D-B181: the seed spread is the check).'
    why: 'D-B181 sets step 1 at Blanco on the chain events own posterior depths, with no separate verifier.'
  - id: DEV-005
    written_at: '2026-12-11T13:09:53-0800'
    by: study lead
    before_first_score: true
    change: 'Seed-spread stop rule (D-B181), evaluated before any measure: per chain event, s_i = range of the 4 seeds posterior median depths and e_i = max(1 km, (q95 - q05) / 3.29 of the pooled draws). If s_i > e_i for more than 10 % of the chain events, stop and report without scoring. Printed beside: the seeds spread of Vp and Vs at 0-20 km below the seafloor and of the station terms.'
    why: 'The L1 trap moved 13 of 50 synthetic events (26 %) beyond their location error between starts and 0 of 50 between ladders with the same start.'
  - id: DEV-006
    written_at: '2026-12-11T13:09:53-0800'
    by: study lead
    before_first_score: true
    change: 'Step 2 trigger (D-B181): the Blanco set is relocated in 50 posterior draws only if row B vs V is improves and row B vs C-250 is improves. If B vs V is improves and B vs C-250 is no change, the report says a 1-D column with the same picks does as well, and step 2 goes to the PI.'
    why: 'A gain of B over V is credited to the Bayesian column only when B vs C-250 also improves (section 2).'
  - id: DEV-007
    written_at: '2026-12-12T17:15:03-0800'
    by: study lead
    before_first_score: true
    change: 'After the DEV-005 stop fired at Blanco (ledger EL-280), the PI chose option A (ledger EL-282): arm B is not scored, rows B vs V and B vs C-250 are not computed, and the DEV-006 trigger cannot fire. Row C-250 vs V only, on the Blanco B3 chain events; scored set = chain events located in V and in C-250, events not located in C-250 counted with the reason. Measures P1-P5 (W does not apply), readings, decision table and seeds as registered; it0 printed beside as in DEV-004. The figure shows V and C-250 only. Section 2 reading without the B rows: an improves word says that J1 with the picks within 250 km and one static term pass moves depths toward the references, and says nothing about a Bayesian column.'
    why: 'DEV-005 forbids scoring B; the PI asked for the network 1-D arm alone. Known before this deviation: R1b summaries of C-250 (medians against v6.3, seafloor pinning, the effect of the terms); no measure against a reference had been computed for any arm.'
post_hoc_outputs: []
```

## A. Catalog-interpretation addendum

- **A1 Frozen inputs** (sha256, first 16 hex): I1 nootka references_matched fec512a5b5842235, references_pairs_long
  a100fbdc1356b01d, relocation_set 5e044308cfcbb541; I1 blanco references_matched 3d1f79a2e0275623,
  references_pairs_long 72ab696380d22d14, relocation_set b76737ab41239b0a, sp_nearest_obs 803938ca6815245b;
  I1/tables/provenance_references.csv e5e1f4b58ae87d6d (reference files with their sha256). V's acceptance: fails
  CP-NE-2 and CP-BL-2 (N1a); B and C: not built. Segment files: not used.
- **A2 Origin**: H1 (B closer) from D-B180 and D-B173 (b). Known before registration: N1a revision 1 and VN1a-B scored
  the production SSST arm of the v6.3 recipe and other v0.5.2 arms against Hutchinson, Lange, Ren and S-P, with the
  unmatched Hutchinson test and the judge disagreement at Blanco; the rule writer read those values. No B or C value
  exists.
- **A3 Claim inputs**: epicentre and time (pairs, blocks, strata), depth (scored; no depth gate passed, so a word is
  agreement with a reference, not structure), external references. Lange's datum reading moves its depths by the water
  depth, near the size of the judge disagreement: handled by the datum readings of section 5.
- **A4 Bias controls**: the network 1-D arm and the two pick sets; PQ50 and datum readings; the Kuna and Ren columns.
  The depth-sensitivity propagation (C5) does not apply: this rule measures the offsets it would use.
- **A5 Synthetic study**: s1_measures.py aa180810598c700b (pure functions; the scorer imports it unchanged),
  s1_power.py 304c041b29c2d4d6, power_P1.csv f5ef3f38eaf533ee (P1, P2 and the decision table; section 7).
- **A6 Reviews**: no fresh reviewers before the commit; D-B180 sets one verifier pass at the end (V1) and this agent
  spawns no agent. The statistics question (can the test reject either hypothesis at the real sizes) is answered by A5.
- **A7 Amendments**: 7 before the first score (DEV-001 to DEV-007, section 9). A change before the first score is a deviation (section 9, with the time from `date`);
  after it, post hoc. Results sit outside git: the order check compares this file's commit time with the result files'
  times.
