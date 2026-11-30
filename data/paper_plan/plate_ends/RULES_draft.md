# Plate ends (D-B119 study 1): DRAFT rules

**DRAFT. NOT REGISTERED.** These rules are written for the PI to read, change or reject. Nothing below has been
computed. The scoping study only counted events, stations, catalog overlaps and inputs. A rule becomes binding only after
the PI approves it and it is committed and pushed before any test statistic is computed.

Branch science/plate-ends. Scoping report: /wd1/mdenolle_data/paper_plan/plate_ends/scoping.html. Counts quoted here
come from data/paper_plan/plate_ends/inv_*.csv (plate_ends_inventory.py).

## 1. Why the question had to be reframed

The PI asked to compare the Gorda plate with the Endeavour side of the Juan de Fuca (JdF) plate. Scoping shows this
cannot be done as a depth test:

- **Our depths:** catalog v6.1 flags every northern event's depth as `unconstrained`. The only exceptions are 18 events
  in the JdF plate interior north of 46.5 N (N-JP), none of them tier A-B.
  - The depth-reliable set E (the Q2 rule) has 0 events in every northern unit.
  - Tier A-B events with sig_z <= 3 km: N-JP 5, Explorer/Nootka 7, Endeavour axis 6.
- **Seismicity:** the JdF plate interior next to Endeavour has very few earthquakes.
  - v6.1, 2010-2016: 232 events, 13 of them tier A-B.
  - NRCan, 1985-2026: 204 events.
  - GCMT (M >= 4.6), 1976-2026: 2 events.
  - ComCat moment tensors: 5 events.
- **Other catalogs in the north:**
  - Krauss et al. (2023) covers the ridge axis. Every depth outside the Endeavour box is fixed, and it overlaps v6.1 only
    from July to December 2016.
  - NRCan, ISC and ComCat fix 71-100 % of northern depths.
  - ISC-EHB has 1 event in N-JP.
  - Niksejel & Zhang (2026) list 50 N-JP events with depths, mostly 2013-2014. They use the same OBS data, document no
    velocity model, and only 1 lies within 15 km of an operating OBS. They can be a descriptive check only.

The young plate in the north that deforms internally, like Gorda, is the Explorer plate with the Nootka fault zone
(N-EXP). In 2010-2016 it has 1,140 v6.1 events. Over the long-term catalogs it has:

| source | events |
|---|---|
| NRCan, 1985-2026 | 9,959 |
| GCMT | 57 |
| ComCat moment tensors (agency us) | 209 |
| ISC-EHB | 133 |

But N-EXP is 70-100 km from the nearest station used by v6.1, so its v6.1 depths are unconstrained too.

The draft test therefore compares the two deforming ends of the JdF system: Gorda against Explorer/Nootka. It uses
depths from waveform modelling that do not depend on our OBS geometry. The JdF plate interior (N-JP and the central
control C-JP) is described, not tested.

## 2. Hypotheses and predictions

- **H1, common conductive limit.** In both fragments the waveform centroid depths sit at or above the 800 °C conductive
  isotherm of their plate age. Gorda's microseismic excess (Q2) would then be a depth artefact. Predicted outcome:
  SHARED-WITHIN.
- **H2, Gorda-specific deep failure.** Pacific compression (Wang et al. 1997) and high stress (Choy & McGarr 2002)
  make Gorda break deeper than its isotherm, but not Explorer/Nootka. Predicted outcome: GORDA-ONLY.
  - Co-prediction, descriptive: Gorda P axes N-S. Explorer/Nootka strike-slip with stress varying along the margin
    (Littel et al. 2023).
- **H3, young-fragment rule.** Wherever a young fragment breaks internally, failure reaches below 800 °C. Predicted
  outcome: SHARED-DEEP.
  - It is strongest where heat flow says the plate is conductive. On the JdF eastern flank, Davis et al. (1999) find
    heat flow matches boundary-layer cooling more than about 20 km past the sediment onlap.
- **H4, depth artefact from station geometry.** Microseismic depths deepen with distance to the nearest station, and
  waveform centroids show no excess.
  - Predicted outcome: SHARED-WITHIN plus a positive trend in control D4 (section 7).
- **H5, the conductive age model does not apply.** Predicted outcome: deep centroids where heat flow (or Vs) shows a
  colder plate. The north has a heat-flow constraint; Gorda has 7 GHFDB sites in the plate box. The test can therefore
  separate H3 from H5 only in the north.

## 3. Data (fixed before any depth is read)

- **Primary depths:** ComCat moment tensors (the wt_figs2 comcat_mt.csv table, refetched with every product on the
  registration day), agency **us** only, so that both ends use the same method. Products are taken in the order Mwr,
  Mww, Mwb, Mwc, one per event.
  - Default depths are removed by a spike rule fixed now: any depth value (0.1 km resolution) that holds at least 5 % of
    all us products in both boxes and at least 5 times the median count of its neighbours within 2 km. Values 10.0,
    11.5, 12.0 and 15.0 km are expected to be flagged; the rule decides.
- **Secondary:**
  - GCMT centroids with free depth. The NDK files must be fetched for the depth-type flag, because the psmeca output on
    disk has none.
  - ISC-EHB hypocentres with DEPFIX false and DEPQUAL L1 or L2.
- **Tertiary, south only:** NC TMTS/TDMT products, as robustness.
- **Units:**
  - **South:** Gorda plate interior (GP) and Mendocino fault zone (MFZ), as in the Gorda gate (PB_AXES v2, segments
    md5 cc5e6918).
  - **North:** N-EXP split into three parts:
    - (a) a Nootka band within 20 km of a Nootka fault zone trace digitised from Hutchinson et al. (2019), Fig. 1, before
      any count;
    - (b) the Explorer plate interior: the rest of N-EXP south of 50.5 N, west of the trench and more than 15 km from the
      Explorer ridge and Sovanco traces;
    - (c) north of 50.5 N (Queen Charlotte triple junction side): excluded.
  - Controls, descriptive only: N-JP, C-JP, N-EN, N-EXR, N-SOV, S-GR.
- **Thermal:** the registered Q2 models, HSC (Tm 1350 °C) and GDH1, with Seton et al. (2020) age at the ComCat
  epicentre.
  - Primary isotherm: 800 °C. Secondary: 600 °C.
  - Where the grid has no age within 10 km, the event is dropped and counted. Explorer has 14 % of v6.1 epicentres
    without age.
  - **MFZ** and **(a) Nootka band:** the two-sided mean geotherm and the old-side geotherm are both reported.
- **Depth datum:** ComCat depth is read as below sea level (R1) and as below the seafloor (R2). Both readings are
  decisive, as in the Gorda gate.

## 4. Primary statistic

For each unit, b_MT = median over events of (z_centroid - z800(age)). Its interval comes from an event bootstrap with
blocks. Each Gardner-Knopoff sequence of a ComCat M >= 5 mainshock is one block, and every other event is its own block.
K = 10,000 draws, seed 2026113031.

Categories, as in the Gorda gate:

- **BELOW:** P(b_MT > 3 km) >= 0.95 and the 2.5th percentile > 0, for both HSC and GDH1.
- **WITHIN:** median draw <= 3 km for either model.
- **MARGINAL:** otherwise.

## 5. Decision table (two ends)

| Gorda (GP; MFZ reported) | Explorer interior (b) | outcome | reading |
|---|---|---|---|
| BELOW | BELOW | SHARED-DEEP | supports H3; the young-plate claim generalises beyond one sequence and one plate |
| BELOW | WITHIN | GORDA-ONLY | supports H2; Gorda-specific deep failure |
| WITHIN | WITHIN | SHARED-WITHIN | supports H1/H4; the Q2 Gorda excess is not seen in waveform depths |
| WITHIN | BELOW | NORTH-ONLY | unexpected; reported, no claim |
| any MARGINAL, or a kill below | | INCONCLUSIVE | no claim |

The Nootka band (a) and MFZ are reported as a second pair (boundary faults of the two fragments). They decide nothing.
Their geotherm is two-sided.

## 6. Kill conditions (stop; the test is not run or not claimed)

- **K1, power.** Fewer than 25 events with a non-default us depth in GP, or in the Explorer interior (b), after all
  cuts: UNDERPOWERED, stop.
  - Scoping counts before the split and before the spike rule: GP 29, MFZ 16, N-EXP 147 us events with a depth outside
    {10, 11.5, 12, 15, 33} km.
  - GP is therefore close to the limit. If GP is short, pooling GP+MFZ is a labelled variant, not the primary.
- **K2, depth precision.** For events with both a us centroid and an ISC-EHB free depth, a median absolute difference
  above 4 km means the centroid depths cannot support a 3 km tolerance: stop.
  - Scoping counts of such events: GP 9, MFZ 5, N-EXP 15.
  - If fewer than 15 pairs exist in total, K2 cannot be applied and the outcome is capped at INCONCLUSIVE.
  - No near-field OBS calibration exists: 0 us MT events match Lange et al. (2026) at Blanco, and 0 match Niksejel &
    Zhang events within 15 km of an OBS.
- **K3, age.** More than 20 % of a unit's events without an age: that unit is NOT COMPUTABLE.
- **K4, sequences.** If one sequence block holds more than half of a unit's events, the run with one event per block
  decides instead. If that run falls below K1, the outcome is UNDERPOWERED.

## 7. Controls (reported; a category change is labelled and not claimed)

- C1. Agency: the NC products for GP and MFZ.
- C2. GCMT free depths only.
- C3. ISC-EHB free depths only (L1-L2).
- C4. Magnitude bands Mw 4.0-4.9 and >= 5.0.
- C5. One event per Gardner-Knopoff block.
- C6. Reading R1 against R2.
- C7. The 600 °C isotherm; GDH1 alone.
- C8. Heat flow: a linear conductive geotherm from GHFDB sites within 25 km (the Q2 covariate), north and south.
- **Depth-bias checks** (the red flags of the Gorda gate):
  - **D1.** Residual (z_centroid - z800) against distance to the nearest land station of the us network, within each
    end. Flag if |rho| > 0.5. Median distance from v6.1 epicentres to the nearest land station: Explorer/Nootka 131 km,
    GP 99 km, MFZ 172 km.
  - **D2.** v6.1 depth minus MT centroid for matched events, by end and distance class. Descriptive. In the gate the
    Gorda offset was +20 to +23 km.
  - **D3.** v6.1 hypocentral distance to KEMF minus the KEMF single-station S-P range (Krauss et al. 2025), against
    distance to the nearest operating OBS. This is the only near-field check in the north.
    - Matched by origin time: N-EN 97, N-JR 231, N-JP 21 events.
    - It concerns the ridge axis, so it should be shared with study 2 (ridge styles), which diagnoses the Gorda Ridge
      axis D90.
  - **D4.** The same as D3, restricted to tier A-B: 18 events. Reported only.

## 8. Power from counts (no outcome used)

- **Primary.** With n1 = 29 (GP) and n2 of about 100 (Explorer interior, unknown until the split), the standard error
  of a difference in shares below the isotherm is about 0.10. Only differences of about 0.25 or more would be resolved.
  The decision uses medians, not shares; this is a guide only.
- **Precision.** us centroid depth steps are about 1 km. The model and method error is several km. K2 checks this.
- **b-value (not proposed as a test).** With b near 1, comparing two units at about 2 sigma needs:

  | b difference to resolve | events per unit above Mc |
  |---|---|
  | 0.3 | 89 |
  | 0.2 | 201 |

  - v6.1 events with M >= 2.5: N-EXP 171, N-JP 30, GP 256, MFZ 269.
  - Completeness at 70-100 km from the nearest station is unknown.
  - A b-value contrast in the north is therefore feasible only for N-EXP and only if Mc <= 2.5 there.
- **Microseismic depth test (Q2 type).** Not computable in the north: 0 bins of 0.5 deg with 20 or more set-E events.

## 9. What was seen during scoping (logged)

- Raw event and moment-tensor counts per unit. They show far fewer events in N-JP than in GP: v6.1 232 against 5,497;
  GCMT 2 against 39. These counts are not normalised by area, completeness or time. No rate statistic was computed.
- Monthly v6.1 counts per unit (timeline figure). Heat-flow site counts and their percentiles per unit, which are
  thermal inputs and were not compared with a model. Isotherm depths at the unit ages.
- Format checks printed some rows: Krauss v1/v2 header rows (axis depths), the first NRCan and ISC rows of Jan 2012,
  the GCMT 2012 rows of the north box, and the first 22 ISC-EHB north rows (1964-1978). None was assigned to a unit or
  compared with an isotherm.
- Literature (abstracts): Hutchinson et al. (2019) give Nootka depths of 15-20 km on the main faults and an oceanic Moho
  10-12 km below the seafloor. This is prior knowledge, not a result of this study.

## 10. Cost

- Registration and NFZ digitising: 0.5 day. Compute, verification and report: 1 day.
- D3/D4 (KEMF ranges): 0.5 day. It can be shared with study 2.
- A new northern microseismic catalog (NEPTUNE plus CI years 1 and 3) is not proposed: weeks of work. In 2010-2016 only
  5 N-JP events lie within 15 km of NC27.
