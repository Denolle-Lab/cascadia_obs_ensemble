# SP rules: does the near-OBS S-P reference at Blanco agree with Lange 2026 once S delays and Vp/Vs are changed? (written before the run)

Study lead of the depth-fix study, stage SP, under PI decision D-B192 (2026-12-13 08:21 PST, EL-299 option A; ledger
EL-300). Written 2026-12-13 from 08:26 PST (from `date`); the commit time registers it. DRAFT/TEST RUN: the region
config has `signed_off: null`, so nothing computed here is a product. Rules only: no pick, hypocentre, count or other
value of the collaborator's unpublished catalog is in this file. This rule accepts no catalog and changes no catalog.
It reuses RULES_S1 section 3 and RULES_S3 (git 236ab3f5, DEV-S3-001 a760d0ae) wherever this file says nothing else.

## 1. Question

Under the S3 setup, the near-OBS S-P depths at Blanco sit about 4 km below Lange 2026 read below sea level (bsl).
The LD stage named two causes that need no datum change: uncorrected station S delays in the raw S-P times, and the
crustal Vp/Vs of the Kuna column. Does the gap close when either or both are changed?

## 2. Events and references

- **Events**: the S3 near-OBS S-P set (within 5 km of the nearest OBS with P and S, distance from the v6.3 epicentre,
  S2/S3 code git aeb26f0e and acbed32e) with a frozen Lange match (I1 matches, as RULES_S3 section 2).
- **Lange 2026**: bsl (the LD verdict, EL-297). The bsf reading is printed in one table row per arm, with no word.
- **Unambiguous events only** carry a word (one root over 0-30 km below the OBS on 0.01 km). Each arm uses its own
  unambiguous set; the count per arm and the result on the events unambiguous in the 8 arms A0 to A3(2.5) are printed beside.
- **Lange floor pairs** (Lange depth exactly 3.0 km, the grid top; DEV-S3-001, LD): the word uses the floor pairs too; the
  result without the floor pairs is printed beside.

## 3. Arms

Inputs fixed now:
- **Delays d_S, d_P per OBS**: read from Lange 2026 SI Fig. S2 ("station delay times for the absolute catalog", 1-D
  model; symbol size scaled to +-0.5 s) by the literature agent before any arm A1 or A3 is computed, each with a
  reading uncertainty. The corrected time is tSP - (d_S - d_P). An OBS with no readable delay drops from A1 and A3;
  its events are counted.
- **Crustal Vp/Vs r**: the two Kuna crustal layers (1.5-7.0 km below the OBS, now 1.85) get Vs = Vp / r with Vp kept;
  the top layer (0-1.5 km) and the mantle are unchanged. r = 2.0, 2.25, 2.5 (the D-B192 range).

| arm | column | S-P time | role |
|---|---|---|---|
| A0 | Kuna as S3 | raw | baseline; the sanity check (section 6) |
| A1 | Kuna as S3 | delay removed | verdict word |
| A2(r) | Kuna, crustal Vp/Vs r | raw | verdict word for each r |
| A3(r) | Kuna, crustal Vp/Vs r | delay removed | verdict word for each r |
| R1 | Ren (Lange's own column) | delay removed | reported: Lange's own setup |
| R2 | Kuna P column only | tP = tSP / (q - 1), q = the OBS's (ts - tp)/tp read from Lange Fig. 10 | reported |

Known before this rule and printed with the result:
- Lange Fig. 10 plots (ts - tp)/tp from raw onsets and origin times, so q - 1 is a path average from the source to
  the OBS, sediment included. Lange's tomographic crustal Vp/Vs (Fig. 9b) lies at about 1.75-1.95. A crustal r of
  2.0-2.5 is above that, so A2 tests the D-B192 range, not Lange's crust, and A3 counts the sediment twice: once in
  the delays and once in r.
- The Kuna column's own path average (ts - tp)/tp at the A0 depths, per OBS, is printed beside Lange Fig. 10's value
  for the same OBS (where Fig. 10 has one).
- Lange's delays are relative to their 1-D model (Ren's column, top layer Vs 1.74 km/s); the Kuna top layer has
  Vs 1.56 km/s, so A1 and A3 may over-correct by the vertical S time difference of the two top layers. Printed.
- Our own S3 static terms (C-250-full) at the same OBS, S minus P, each relative to its mean over the OBS used, are
  printed beside Lange's d_S - d_P relative to the same mean. They check the digitising; they are not an arm.
- A1 and A3 use Lange's delays, and the Kuna column is v6.3's Blanco top (AP-16). Agreement after a change shows the
  two judges can be reconciled; it does not make S-P a judge that is independent of Lange or of v6.3.

## 4. Measure

g = z_Lange,bsl - z_SP per event (km). Per arm: the median of g, its 95 % interval from an OBS-block bootstrap
(2,000 resamples, seeds 20261211, 20261212, 20261213; a word holds when the three seeds agree), the number of
events and OBS, and the share of events with |g| <= max(1 km, Lange ez). Intervals only (D-B187): no p-value is
computed or reported. Per-OBS medians are printed. For A1, the median of g with the delays moved by their reading
uncertainty (the OBS with a delay up together, then down together) is printed beside, with no word.

## 5. Words (per verdict arm, checked in this order)

| word | condition |
|---|---|
| not computable | fewer than 20 events or fewer than 5 OBS |
| closes | the interval contains 0 and abs(median g) <= 1.0 km |
| overshoots | the interval lies above 0 and median g > +1.0 km (S-P shallower than Lange) |
| narrows | abs(median g) <= half of abs(median g of A0) |
| does not close | otherwise |

What the words mean, fixed now:
- A1 closes: the uncorrected S delays explain the gap, in Lange's delay frame.
- A1 does not close but A2(r) or A3(r) closes: the gap closes only with a crustal Vp/Vs above Lange's own tomography;
  for A3 the sediment is counted twice. Read as "not explained by values Lange's model supports".
- 0 of the 7 verdict arms closes or narrows: the two named causes do not explain the gap. S-P stays out of the
  verdict judges at Blanco until another cause is found.
- Whatever the words: section 3, last item.

## 6. Sanity check (one; not a gate)

A0 must reproduce the S3 Kuna-unambiguous Lange-minus-S-P row of the S3 judge table (R/S3/results/s3_judges.csv,
bsl): the same event count and the same median to 0.01 km. If it does not, stop and report; no other arm is read.
The va04 exact-time check against S2's independent code (S2 section 0) runs on each new column as part of the code,
as in S2 and S3.

## 7. Figure

One figure the PI can check: (a) map of the Blanco OBS used, their events (v6.3 epicentres) and the transform trace;
(b) along-transform section: distance along the transform against depth below sea level, with the seafloor, the OBS
sensors, the Lange bsl depths, and the S-P depths of A0, A1 and A3(2.25); (c) median g with its interval per arm.
The figure stays in the run folder (v6.3 epicentres are private).

## 8. Limits

Cost cap: 4 processes, nice 15, stop at 1 core-h. Nothing is registered, uploaded or published. Per-event files go to
the private folder on /wd4; git gets code and this rule only.

## 9. Deviations (before the first measure)

- **DEV-SP-001** (written 2026-12-13 from 08:36 PST, from `date`, by the relocation agent of stage SP, before any SP
  measure: no arm root, g, median or interval existed. Known at this time: this rule, the S3 results and judge table,
  the va04 forward check on the five columns used (75 of 75 within 1 ms, sources off every interface), and the Lange
  2026 Fig. 10 caption and section 6.3. The literature tables did not exist yet.) Clarifications; no registered word,
  threshold, arm or reference changes.
  1. **R2 ratio.** Lange Fig. 10 plots F = (ts - tp)/tp (caption; section 6.3: "modified Wadati plot"). Read
     literally, "q = (ts - tp)/tp" in tP = tSP / (q - 1) gives q - 1 = F - 1, near zero or negative for path-average
     vp/vs near 2: not a travel time. R2 uses q = 1 + F (the path-average vp/vs, as the section 3 item "q - 1 is a
     path average" states), so tP = tSP / F. If the literature table gives vp/vs, F = vp/vs - 1.
  2. **Seeds.** An interval condition (closes, overshoots) holds only when it holds for each of the three seeds; the
     conditions are then checked in the section 5 order. This is the RULES_S1 rule that a direction counts only when
     the seeds agree (s1_measures.direction_across_seeds). Each seed's word is printed.
  3. **Interval.** The S3 judge-table bootstrap (s3_score.boot_median, imported unchanged): OBS drawn with
     replacement, median of the pooled events, 2.5 and 97.5 percentiles; each seed's bounds and the envelope over the
     three seeds are printed.
  4. **"median g of A0"** in "narrows" is the A0 row: Kuna column, raw S-P, A0's unambiguous events, floor pairs
     included, bsl.
  5. **Delay uncertainty** for the A1 +- rows: the reading uncertainty of d_S - d_P given by the literature table; if
     it gives only u_S and u_P, sqrt(u_S^2 + u_P^2). Every OBS with a delay moves by +u together, then by -u together.
  6. **Event set.** The S3 S-P rows with a frozen Lange match; rows without a Lange match are counted, not inverted.
     Per arm, events with no root on 0-30 km (time outside the curve) and events whose OBS has no literature value are
     counted, not used.
  7. **bsf row.** Lange filed depth plus the water depth of the merged surface at the Lange epicentre (as RULES_S3;
     the I1 column of the merged surface).
  8. **Digitising cross-check.** Our S3 static terms with term_set true; S term minus P term per OBS; the OBS used are
     those with unambiguous A1 events; each series minus its own mean over those OBS.
  9. **Premise item.** (ts - tp)/tp of the Kuna column at each A0-unambiguous event's root and distance; per-OBS
     median; also on the events that match Fig. 10's selection (epicentral distance under 4 km, Lange depth over 5 km).

## 10. PI decision after the results (D-B196; recorded after the run; no registered word changes)

- Recorded 2026-12-13 16:17 PST by the study lead (commit 153ef5d9 at 16:17:46). On 2026-12-13 at 16:16 PST the PI chose option A of the result
  note ("yes, retire the S-P judge at Blanco"); the main session entered it as D-B196.
- The near-OBS S-P depths in the Kuna column (v6.3's Blanco top) are retired as a depth judge at Blanco. Lange 2026,
  read below sea level (D-B189 A), is the only depth judge there.
- The words of sections 5 and 6 and the result tables stay as computed; no measure or threshold changes. They
  describe this reference test and judge no catalog at Blanco.
- Reasons, from the result note and its addendum: the reference uses v6.3's own column, so it is not independent of
  v6.3; the published station delays do not apply to near-station S-P; its agreement with Lange depends on the
  Lange datum reading.
- The other two options (ask the authors; an S-P reference built from the published ratios) were not chosen. No
  compute and no catalog change follow from this decision.
