# S3 rules: the network 1-D arm against v6.3 on the full Blanco relocation set (written before the run)

Study lead of the depth-fix study, stage S3, under PI decision D-B189 (2026-12-13 06:18 PST, option B). Written
2026-12-13 from 06:21 PST (from `date`); the commit time registers it. DRAFT/TEST RUN: the region config has
`signed_off: null`, so nothing scored here is a product. Rules only: no pick, hypocentre, count or other value of the
collaborator's unpublished catalog is in this file. The rule accepts no catalog. It reuses RULES_S1 (git f1bfb035 with
DEV-001 to DEV-007) wherever this file says nothing else.

## 1. Question

On the full Blanco relocation set, does the network 1-D arm move depths closer to Lange 2026 (and to the near-OBS
S-P depths, where computable) than v6.3, by more than the location error? Each Lange datum reading is scored on its
own; the datum check running in parallel (stage LD, D-B189 option A) decides afterwards which reading applies.

## 2. Arms, events, pairs

- **V**: v6.3 as is (km below sea level, sigma z from NonLinLoc).
- **C-250-full**: J1 (Stone 2018 ds03) with the R1a 1-D NonLinLoc recipe and the R1b driver (git dc22a1e7): picks
  within 250 km of the v6.3 epicentre (the I1 cut), it0, then one static P and S station-term pass computed over this
  set (mean it0 residual, n >= 5, LOCDELAY with the Q9 sign). The it0 depths are printed beside, with no word.
- **Events**: the I1 Blanco relocation set. Scored set = events located in both arms. Events not located in
  C-250-full are counted with the reason (R1b-D3: a REJECTED event counts as not located; fewer than 5 picks within
  250 km = skipped), and V's measures on them are printed beside.
- **Pairs**: the frozen I1 matches (sha256 as RULES_S1 A1). The same pairs score both arms.

## 3. References and readings

- **Lange 2026** (Zenodo 16879726), two readings scored side by side, each with its own word: **bsl** (depth as filed)
  and **bsf** (add the water depth of the merged surface at the reference epicentre). Neither reading is preferred
  here; there is no "reference-dependent" merge across them.
- **Near-OBS S-P** in the Kuna column (unambiguous events; RULES_S1 section 3 and the S2 code, git aeb26f0e). Ren
  column and ambiguous events reported.
- **PQ50** readings (a) and (b) as RULES_S1 with DEV-002. When (a) and (b) give different words within one datum
  reading, the word for that datum reading is "PQ50-dependent", followed by both words.
- Ren 2023 reported beside P2; Morton and ComCat not used.

## 4. Measures and description

e_i = max(1 km, sigma z of V, sigma z of C-250-full). Closer: |z_V - z_ref| - |z_C - z_ref| > e_i; farther: the same
below -e_i.

| id | measure | role | C moves toward the reference when |
|---|---|---|---|
| P1 | Lange pairs: share closer minus share farther | verdict | the 95 % interval lies above 0 |
| P2 | median of z - z_Lange per arm, its difference in absolute value, 1.4826 MAD | check | the gain exceeds max(1 km, median e_i) and its interval lies above 0 |
| P4 | S-P events: share closer minus share farther | verdict | the 95 % interval lies above 0 |
| P5 | share of the scored set deeper than 16 km below the seafloor (merged surface at the arm's epicentre) | check | the C minus V interval lies below 0 |

- Intervals only (D-B187): every measure is given as a point value with its 95 % interval from a paired block
  bootstrap (25 km cells of the v6.3 epicentre; S-P blocks are the OBS), 2,000 resamples, seeds 20261211, 20261212,
  20261213. No p-value is computed or reported. A direction counts when the three seeds agree.
- Computable: at least 20 pairs and n_eff of 10 or more (`seismo stats block-n --length-km 25`; S-P: number of OBS).
- Words per datum reading: the RULES_S1 section 5 decision table (improves / worsens / no change / mixed / not
  computable).
- Strata printed, with no word: BB200 vertical dead (origin from 2013-09-01T00:00Z) or before; nearest picked OBS at
  15 km or less, 15-30 km, beyond 30 km; S2 chain events or not.
- Physical bounds: per arm, the count above the merged surface (a computation error: kept, counted, ticketed) and
  beyond 16 km below the seafloor is printed.

## 5. Sanity check (one; not a gate)

For the S2 chain events in this set whose pick list within 250 km is identical to the R1b pick list, the it0 depth of
C-250-full must equal R1b's it0 depth within 0.1 km (same grids, recipe and picks, before any station term). Events
with a different pick list are counted and left out. If more than 2 % of the identical-pick events differ by more
than 0.1 km, the run stops before the term pass and the cause is reported.

## 6. Figure, cost, outputs

- One figure, S2 style: panels Lange bsl, Lange bsf, and S-P (Kuna column) when P4 is computable; reference depth (x)
  against arm depth (y), km bsl, equal axes, depth down, 1:1 line and +/-10 km band; V grey, C-250-full blue (small
  marks, transparency allowed); DRAFT/TEST and n in the title.
- Cost: about 13 core-h for the two location passes; at most 16 processes at nice 15; the run stops and reports at
  25 core-h.
- Outputs (private run folder S3/): results/s3_measures.csv, results/s3_verdicts.csv, results/s3_counts.csv,
  results/s3_sanity.csv, figs/s3_blanco_full.png, NOTES_S3.md.

## 7. Known before this rule

The S2 result on 476 scored chain events: row C-250 vs V gave no change in the bsl reading (P1 net +0.16, interval
including 0; P2 gain 4.30 km against 4.37 km) and worsens in the bsf reading; the judges differ by 4.0 km (bsl) and
0.6 km (bsf) between Lange and S-P on the relocation set. No C-250-full location exists. The study lead wrote this
rule after reading those results; it does not change any RULES_S1 measure or threshold, except that the two Lange
readings are scored on an equal footing and PQ50 readings that disagree give a "PQ50-dependent" word.

## 8. Deviations (before the first score)

- **DEV-S3-001** (written 2026-12-13T06:41:42-0800 by the study lead, before the first score; S3 was in its it0 pass and no S3 measure
  existed). Stage LD (ledger EL-297) found that the Lange 2026 absolute file has 299 events at exactly 3.0 km, the
  top of the authors' search grid: those depths are bounds, not values. P1 and P2 are also printed without the Lange
  pairs whose reference depth equals 3.0 km, in both datum readings, as a reported sensitivity with its own word
  beside the registered word. The registered words, measures and thresholds do not change. Known at this time: the
  LD verdict (Lange depths below sea level, an inference with high confidence) and the S2 results; no C-250-full
  location or measure.

## 9. PI decision after the results (D-B196; recorded after the run)

- Recorded 2026-12-13 16:17 PST by the study lead (commit 153ef5d9 at 16:17:46). After the S-P reference test (D-B192, RULES_SP), the PI retired
  the Kuna-column near-OBS S-P measure (P4) as a depth judge at Blanco (D-B196, 2026-12-13 16:16 PST).
- The registered "worsens" in the below-sea-level reading rested on P4 alone; under D-B196 it does not stand. S3
  reads "no direction against Lange" on the Lange pair measure P1, in the below-sea-level reading adopted in
  D-B189 A.
- The registered words, measures, tables and figure stay as computed; the seafloor-reading row stays printed as
  computed. This is a PI decision after the result, recorded in the decision log (rule A5), not a deviation before
  the score.
