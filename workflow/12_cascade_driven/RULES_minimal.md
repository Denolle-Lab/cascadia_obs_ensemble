# Short rules: event labels and swarm share per segment (minimal design, D-B182)

Written 2026-12-12 17:21 PST by the v4b_ds study lead, after D-B181 (headline), D-B182 (adopt the audit's minimal
design, /wd1/mdenolle_data/paper_plan/audit_1211/AUDIT.md section 3) and D-B185 (S1 run on v4B stopped).
These rules replace RULES_catalog_tests.md for the v6.3 analysis where D-B182 says so. Descriptive: no decision table,
no multiple-testing family, no FRAGILE rule, no size-cell calibration. Every number is reported as a share with an
interval; no p-value decides anything. Region config not signed off: draft / test run.

Seen before these rules: v6.1 and v4B swarm shares from the v6.1 ZBZ code path (regional Mc; EL-035, EL-249), and the
T1 windows of the stopped S1 v4B run (raw, D-B185). v6.3 has not been labelled with this procedure.

## 1. Question
Is the share of swarm seismicity larger at hot plate boundaries (BL, GR; AX and MSH known magmatic systems, reported)
than at cold ones (GP, MFZ, MTJ, GS)? Segments, roles and windows as in s1_common.py (D-B115; W_s 2012-01-01 to
2015-09-01, AX 2014-11-01 to 2017-01-01). The cold side is worded "smaller shares, at most X %", never "pure cascades".

## 2. Catalogs and events
- Headline: v6.3 staging, /wd1/mdenolle_data/catalog_v6/v6.3_staging/catalog_b4_v6.3.csv (md5 5888164d), its
  epicentres, times and M (v6.3_converged).
- Catalog-version checks, same code: v6.1 (md5 1cd909b5); v4B places with v6.1 M (s1_v4b/input/v4B_s1_input.csv, md5
  fa0c8276, private). The 37 main-phase outputs of the stopped S1 v4B run are compared as raw windows only.
- Event set: s1_common.load_events (tiers A-C, flagged, P1 and not-earthquake events out; v4B: A3.2 pick rule).
  Segments by pb_common.assign_segments (axes v2, epicentral). No depth enters anything.

## 3. Completeness (Methods/supplement only)
- Station epochs and recording gaps: s1_epochs.py run on each catalog (RULES 3.3, unchanged). Events inside a gap or
  its tail are left out.
- Mc(s, e) = maximum curvature + 0.2 (s1_common.mc_maxc) over the open time of epoch e, if it holds >= 50 events with
  M; otherwise the segment's largest epoch value Mc_s. Label set L_s: events in W_s with M >= Mc(s, e). Events of the
  365 days before W_s with M >= Mc_s can be parents only.
- b by Aki-Utsu above Mc and b-positive (differences >= 0.2), per segment and per label, with a cluster-bootstrap interval.

## 4. Labels (Zaliapin & Ben-Zion nearest neighbour)
- s1_cluster.nearest_neighbour within each segment: epicentral, df 1.6, b 1.0, rmin 0.5 km.
- One threshold: s1_cluster.gmm_threshold on the pooled log10 eta of L_s over all segments except MSH. The
  per-segment thresholds are reported.
- Clusters: connected links below the threshold. Single events: background. Clusters of 2-4: multiplet. Clusters of
  >= 5: swarm or mainshock-aftershock by the project's 2-of-3 rule (workflow/06_analysis/v4_clusters_zbz.py,
  classify: M1 - M2 < 0.5; >= 20 % of events before the largest; mean leaf depth >= 2 with fewer than half of the
  events direct offspring of the largest). This rule is kept because the v6.1, v4B and D-B183 swarm lists use it;
  mean leaf depth >= 5 is the second rule (check 6e).
- Shares of L_s: background, multiplet, swarm, mainshock-aftershock. Interval: 2.5-97.5 % of 1,000 cluster-bootstrap
  draws (clusters and single events resampled as units; fixed seeds).
- Density-only level: 20 time shuffles (times permuted within each segment and epoch; places and magnitudes kept;
  same threshold). A swarm share at or below the 95th percentile of its shuffles is reported as "at the density-only
  level" (EXP-147, EL-251).

## 5. ETAS side (driven share)
- Per segment at Mc_s: s1_etas stationary fit (background constant within each epoch, 365-day memory, the hours after
  M >= 4.5 events excluded as in RULES 4.1) and the s1_tests.scan windows (1 h to 60 days).
- Excess windows: scan windows whose likelihood ratio exceeds the 95th percentile of the scan maximum over 99
  catalogs simulated from the fit and refitted (no sequential stop).
- Driven share: the summed fitted excess counts of the excess windows over n_target, with the sum of the windows'
  profile-likelihood 95 % bounds. Upper bound for every segment: the same sum of upper bounds over all 20 top windows
  with a positive ratio ("the cascade model leaves at most X % of events unexplained in any window of 1 h to 60 days").
- Agreement table: NND label against inside/outside an excess window, per segment.

## 6. Checks (each reported as the shares it gives; one supplement figure; no verdict rule)
a. Catalog version: v6.1 and v4B places (section 2); excess windows on v6.3 against the S1 v4B T1 windows.
b. Location jitter: 100 catalogs per segment, epicentres drawn from each event's error (s1_common.sigma_loc; v4B
   the A3.5 medians), at x 1 and x 2; threshold fixed.
c. Mc + 0.3 in every epoch. d. NND df 1.3 and 2.0; threshold +- 0.5. e. Second typing rule.
f. Events without magnitude added at Mc(s, e). g. Common Mc: the S1 Mc_C rule (s1_common.mc_table).
h. Matched degradation: AX, BL, MTJ and GS thinned to the largest Mc_s and jittered to the largest median location
   error among GR, GP and MFZ; 20 draws.
i. Permanent-station subset: MTJ, GS, AX and BL at M >= 2.6.
j. Synthetic accuracy: labels on s1_synth catalogs with planted bursts and fronts (S1-S3) and swarm-making cascades
   (S5), at the BL and GP sizes, 20 each: share of planted events labelled swarm, share of cascade events not.
k. Known answers: 2015-04-24 Axial eruption events labelled swarm and inside an excess window; the 2014-03-10 Mw 6.8
   Gorda plate sequence labelled mainshock-aftershock; recall of the 58 Blanco swarms of Kuna et al. (2019) SI
   table 2 (a listed swarm is found when a swarm-labelled BL event lies within 1 h of its first event).

## 7. Not here
Swarm migration and diffusivity: the main session (D-B183, D-B184, /wd1/mdenolle_data/paper_plan/swarm_reloc_1211/);
used, not redone. Absolute depth: none.

## 8. Outputs, privacy, compute
Outputs in /wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/minimal/ (private: v6.3 is
unpublished, v4B is McBrearty's). Git holds only code and these rules. At most 32 processes at nice 15. Estimate: about
15-25 core-h (labels and checks 5-8, ETAS side 8-15 for three catalogs); stop and report above 40.
