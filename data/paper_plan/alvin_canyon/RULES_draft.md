# DRAFT, NOT REGISTERED: Alvin Canyon fault and the central Oregon "seamount" cluster (D-B119 study 3)

Status: DRAFT for the PI. Not registered. No test statistic below has been computed.
Drafted: 2026-11-30 10:07 PST (clock). Branch `science/alvin-canyon`.
Frozen geometry: `alvin_geometry_frozen.json`, md5 `adff8270061bdf4f7967f1ede8204bd4` (first freeze committed f6ed2ffd at
09:58 PST; re-frozen 10:02 PST to drop a Kuril PB2002 segment from the map-only trench line; no statistic in between).
Catalog: v6.1, md5 `1cd909b59cb8493bc823ad60a07fbcde`. Per-event table: `alvin_zone_events.csv.gz`,
md5 `820e0238b4655b3981002fee57d73193`.

Registration needs: (1) PI approval of this draft, possibly amended; (2) the prerequisites P1-P3 run and their pass/fail
recorded; (3) this file committed with "REGISTERED" in the title and the commit hash written into DECISIONS.md by the
coordinator. Only then is any statistic in sections 4-6 computed.

## 1. Question

PI, 2026-11-30 09:32: "how the alvin canyon faults ends on the cluster that has always been assumed as being a subducted
seamount". The spatial coincidence was noticed before this draft. It is a post-hoc observation, not a test. In the frozen
geometry the S-zone centre lies 12.5 km from the mapped SE end of the Alvin Canyon fault (Qfault 797), on bearing 111
degrees, which is the fault's own strike direction (112 degrees). This coincidence is logged as prior information. The tests
below use properties nobody has looked at yet: depth relative to the plate interface, mechanisms, and internal geometry.

## 2. Hypotheses

- **H0 artefact.** The cluster is produced by detection or location geometry. Example: zone W, seen only by the OOI Hydrate
  Ridge stations (2014-2016), 2-5 km away.
- **H1 seamount megathrust patch** (Trehu et al. 2008, 2012). Events on the plate interface at or over a subducted
  seamount (M2).
- **H1b seamount-driven upper-plate fracturing** (Morton et al. 2018). Events above the interface, over or landward of a
  seamount that subducts without much slip on the interface.
- **H2 fault termination in the upper plate.** The Alvin Canyon left-lateral fault (or its unmapped continuation under
  the shelf) ends in the cluster. Events are in the upper plate along a WNW plane, with tip damage.
- **H3 slab tear.** The fault cuts the subducting plate (Goldfinger et al. 1992; Carbotte et al. 2024 "crustal tear")
  and the cluster is its down-dip continuation inside the slab.
- **H4 both.** The fault ends against the flank of the seamount. Two populations: WNW strike-slip near the tip, thrusts
  near the seamount.
- **H5 upper-plate load and Siletzia edge** (Trehu et al. 2023). Seismicity is set by upper-plate structure (Yachats
  dike complex, Siletzia seaward edge), unrelated to the fault or to a seamount.

## 3. Predictions (fixed now)

dz = z - z_interface (km, positive = below the interface). D = 3 km (interface band half-width).

| | depth (dz) | mechanisms | internal geometry | relation to trace / anomaly | timing |
|---|---|---|---|---|---|
| H0 | tracks station geometry; changes with network years | none specific | elongated toward or around one station | none | appears and disappears with stations |
| H1 | interface band, abs(dz) <= D | low-angle thrust, one plane dipping 5-30 deg E, slip near plate convergence (N60-95E) | plane parallel to the interface (dip 5-25 E) | footprint over M2 (within r + unc = 9 km) or its landward flank | mainshock-aftershock; repeaters possible |
| H1b | upper plate, dz < -D | mixed: steep thrusts, normal, strike-slip; no single plane family | diffuse 3-D cloud, aspect < 1.5 | over or landward of M2 | swarms |
| H2 | upper plate, dz < -D | strike-slip with a plane within 20 deg of 292 deg, dip >= 60, left-lateral; at the tip, thrusts SW and normal NE of the fault line | subvertical WNW plane, aspect >= 2, az within 20 deg of 292 deg | on the strike extension of the trace, beyond the SE tip | swarms, persistent |
| H3 | slab, dz > +D | strike-slip on a WNW subvertical plane (tear) or tear-related normal | subvertical WNW plane at slab depth | on the landward projection of the trace | persistent |
| H4 | bimodal: >= 30 % upper and >= 30 % interface band | strike-slip near the tip plus low-angle thrust near M2 | two populations | between the SE tip and the M2 flank | mixed |
| H5 | upper plate, dz < -D | reverse (E-W shortening) or variable | NNW to N-S trend (Yachats dikes, Siletzia edge), az 320-360 deg | follows the dike complex, not the trace | persistent |

b-value: no hypothesis gives a sharp prediction. Reported, never used for a verdict.

## 4. Prerequisites (run before registration; pass/fail recorded)

**P1 depth-bias bound at S (needed for T1).** The Gorda gate found our depths biased deep far from stations. At S the
nearest station is an OBS at about 18 km (J25A/C/D) in deployment years 2011, 2013, 2014 only. Three checks on the Q3
events of S (definition in 5.1), all blind to the interface:
- P1a S-P at the nearest OBS: depth from the J25 S-P time and the epicentre, with Vp/Vs 1.73-1.85 and the v0.4.2 Vp
  column. Reported as the median difference (v6.1 minus S-P depth) and its 90 % bootstrap CI.
- P1b model ensemble: relocate the Q3 events in 20 members of v0.4.2+ens.100 (same picks, same NonLinLoc set-up). Report
  the member spread of each event depth.
- P1c synthetic recovery: synthetic picks at the Q3 hypocentres shifted to fixed depths (8, 12, 16, 20, 24 km), the real
  station set and real pick noise, located as v6.1. Report the depth recovery bias.
- Bias estimate b = median of P1a (primary); P1b and P1c bound it.
- PASS if the 90 % CI of b is narrower than 3 km and P1b's median member spread is below 2 km. Otherwise T1 is not run
  (verdict INSUFFICIENT for depth).

**P2 relative relocation (needed for T3).** Waveform cross-correlation (P and S, 0.5 s windows, CC >= 0.7) for all S, N
and tip-zone events, then GrowClust3D in the v0.4.2 1-D column. PASS if >= 60 % of Q1 events of a zone are relocated
in one linked cluster and the median relative horizontal error is <= 0.5 km.

**P3 new mechanisms (needed for T2).** Only events without a published mechanism count. The 2004 (ComCat), 2012 and 2017
(Trehu et al. 2015, 2018) mechanisms are prior information and are excluded from the counts. Sources: first motions for
M >= 2 events in CI years (hand-picked on OBS and land stations, HASH, quality A-B only), regional moment tensors for
M >= 3. PASS if n >= 6 new mechanisms in S.

## 5. Tests

### 5.1 Quality subsets (fixed)
- Q1: tier A-C, not floor_limited, not five_phase.
- Q3: Q1 and sig_z <= 2 km. (S: 44 events; N: 19.)
- Q4: Q3 and an S pick within 25 km. (S: 32; N: 0.)

### 5.2 T1 (primary): depth class of S
Statistic: median of dz' = z - z_if(lon, lat) - b over Q3 events of S, for each of three interface models (Slab2,
McCrory 2012, Trehu 2023 V2 plate boundary; the last digitised, +-1.5 km). 90 % CI from 10,000 bootstrap resamples,
seed 2026113019.
Class: upper if CI < -D; interface if CI inside [-D, D]; slab if CI > D; else INCONCLUSIVE.
Verdict: the class shared by all three interface models. If they disagree: INCONCLUSIVE.
Guards:
- A "slab" class needs the 95th percentile of b below +2 km (a deep bias makes events look like slab; the power
  simulation shows a +3 km bias turns 40 % of interface truths into "slab").
- An "upper" class is robust to deep bias and needs no extra guard.
- H4 test inside T1: if >= 30 % of Q3 events fall in each of two layers, report "bimodal".
- Repeat on Q4. If Q3 and Q4 disagree, report both and use Q4 when n(Q4) >= 20; otherwise INCONCLUSIVE.
Kill: n(Q3) < 20 or P1 FAIL -> T1 INSUFFICIENT.

### 5.3 T3 (secondary): internal geometry of S
On the P2 relocations of Q1 events of S. Statistics: principal-axis azimuth and aspect ratio of the epicentres; best-fit
plane (strike, dip) of the hypocentres; 90 % bootstrap CIs.
Classes:
- aligned with the fault: aspect >= 2 and azimuth within 20 deg of 292/112 deg (H2, H3);
- interface-parallel: plane dip 5-25 deg toward 060-120 deg (H1);
- NNW: azimuth 320-360 deg, aspect >= 2 (H5);
- isotropic: aspect < 1.5 (H1b);
- else INCONCLUSIVE.
Kill: P2 FAIL -> T3 INSUFFICIENT. Absolute locations are never used for T3 (the power simulation calls a 10 km line
"isotropic" 91 % of the time with our horizontal errors).

### 5.4 T2 (secondary): mechanisms of S
Frohlich (1992) classes: thrust, normal, strike-slip, odd. Sub-tests:
- WNW strike-slip: one plane strike within 20 deg of 292/112 deg, dip >= 60 deg, rake within 30 deg of 0 (left-lateral on
  that plane);
- interface thrust: one plane dip 5-30 deg toward 060-120 deg, rake 60-120 deg.
Rule: a class is the majority if it holds >= 2/3 of n (n >= 6). Else MIXED (n >= 6) or INSUFFICIENT (n < 6).
Exploratory (no verdict weight unless n >= 12): tip quadrant test for H2 (thrust share SW of the trace's strike
extension > NE; normal share NE > SW; one-sided Fisher exact p < 0.1).

## 6. Decision table

| T1 depth | T3 geometry | T2 mechanisms | verdict |
|---|---|---|---|
| interface | interface-parallel or isotropic | interface thrust | H1 supported; H2, H3 not supported |
| upper | aligned | WNW strike-slip (or tip quadrant pattern) | H2 supported |
| upper | isotropic | mixed | H1b supported; H2 not supported |
| upper | NNW | reverse or mixed | H5 supported; H2 not supported |
| slab (guard passed) | aligned | WNW strike-slip | H3 supported |
| bimodal | two populations (aligned + interface-parallel) | strike-slip and thrust | H4 supported |
| any | any | any, with one test INCONCLUSIVE/INSUFFICIENT | supported only if the two other tests agree; else INCONCLUSIVE |

Kill conditions for the study: P1 FAIL and P2 FAIL -> stop; report the scoping result only. Fewer than 2 of 3 tests
runnable -> INCONCLUSIVE.

## 7. Controls

- **Interface model.** Three models; verdict needs agreement (5.2).
- **Catalog version.** Run T1 also on v4 depths (GraphDD) for the same events. Report the share of events that change
  layer. If > 50 % change layer, add the note "unstable" to the verdict.
- **Independent depths** (reported, not used for the verdict): v6.1 minus Morton et al. 2018 (94 S events matched),
  minus Niksejel & Zhang 2026 (51), minus PNSN/ComCat (22). Trehu et al. (2023) call the Morton and Stone depths
  unreliable and the PNSN depths too deep, so none of them is truth.
- **Replication, not control: N zone and the Daisy Bank fault.** N lies 24.6 km east of the SE end of the Daisy Bank
  fault (bearing 90 deg). The same T1-T3 rules applied to N with the Daisy Bank strike (297 deg) are a second test of the
  same idea. N has no S pick within 25 km (Q4 = 0), so N's T1 is expected to be INSUFFICIENT or weak.
- **Orientation false-alarm control.** T3 on synthetic isotropic clusters with the P2 error model: false "aligned" rate
  must be <= 10 %, else T3 INCONCLUSIVE.
- **Detection control.** W is excluded from the fault test (OOI-only detection, 2-5 km from HYS11-14, gap 297 deg, 51/143
  floor-limited). Reported separately as Hydrate Ridge micro-seismicity.
- **Time sampling.** Q3 of S is dominated by deployment year 2014 (26 of 44). Report T1 per deployment year where n >= 8.

## 8. Power from counts (synthetic; alvin_power.py, seed 2026113019)

- T1, S, Q3 (n = 44, median sig_z 0.92 km), no bias: true layer recovered 92-98 %. With +3 km bias: upper 48 %,
  interface 35 % (40 % misread as slab). With +5 km bias: upper 10 %, interface 5 %. The depth test lives or dies on P1.
- T1, N, Q3 (n = 19): 89-94 % without bias; same collapse with bias.
- T3 with absolute locations (S Q1 n = 146, median h_max 3.3 km): a 10 km line is called isotropic 91 %; a 20 km line
  "aligned" 24 %. With relative errors 0.3 km: 100 % correct for lines and disc. T3 needs P2.
- T2: n = 6 and true share 0.75 -> power 0.83 (false call 0.04); n = 10 -> 0.78; n = 15 -> 0.85. Today n(new) = 0.
  Candidates: 15 S events M >= 2 (2 tier A-B), 4 with M >= 3 in 2010-2016 (ComCat adds 2017 M3.9 and 2023 M3.1 near the
  tip, outside the v6.1 window).
- b-value: S has 76 events M >= 1.5 (sigma_b about 0.12): b = 0.8 and 1.2 separate at 2.5 sigma. Descriptive only.

## 9. Prior information known at drafting (logged)

- PI's observation of the spatial coincidence and the epicentre map (allowed).
- Literature, not our data: Trehu et al. (2008) low-angle thrusts for the 2004 M4.9 (S) and M4.7 (N) events, pP depths
  9-11 and 15-17 km; Trehu et al. (2023) say the S seismicity is "primarily within the upper plate" and the N cluster
  "on or near the plate boundary"; two regional MTs in S (2012, 2017) are thrusts steeper than 2004 (Trehu et al. 2015,
  2018); Morton et al. (2018) median depths 9.7 km (S) and 13.9 km (N), "most events shallower than the plate interface".
  These priors already lean against H1 and against pure WNW strike-slip. They are not counted in any test.
- ComCat M >= 3 epicentres (1970-2026) lie along the SE part of the Alvin Canyon trace and in S (map).
- Trehu et al. (2012) text says the southern cluster is "immediately west of M2"; their Figs. 1 and 3B draw M2 10-15 km
  west of the cluster. We use the figure position (44.335 N, 124.69 W, r = 5 km, +-4 km).

## 10. Accidental exposures

None of the forbidden statistics (depth relative to an interface, mechanism class tallies, orientation fits of S, N or W)
was computed. Track A's `dbscan_clusters_v61.csv` holds depth and axis-azimuth columns for one DBSCAN cluster that
contains 21 S events; those columns were not read. The v4 -> v6.1 depth changes (allowed) were computed: S median +3.6 km
(deeper), 10-90 % range -5.4 to +8.5 km.
