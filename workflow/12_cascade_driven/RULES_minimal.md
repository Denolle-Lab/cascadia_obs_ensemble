# Short rules: event labels and swarm share per segment (minimal design, D-B182, D-B187)

Written 2026-12-12 17:21 PST by the v4b_ds study lead, after D-B181 (headline), D-B182 (adopt the audit's minimal
design, /wd1/mdenolle_data/paper_plan/audit_1211/AUDIT.md section 3) and D-B185 (S1 run on v4B stopped).
Revised 2026-12-12 17:31 PST after D-B187 (PI, 17:28: "revok the p statistical significance that was taking over the
tasks"): no p-value, test, calibration, power or synthetic-size study, multiple-testing correction or p-based verdict.
The 95th-percentile window threshold (old section 5), the shuffle flag (old section 4) and the synthetic-accuracy study
(old check 6j) are removed.
These rules replace RULES_catalog_tests.md for the v6.3 analysis. Descriptive: every number is a share with an
interval. Region config not signed off: draft / test run.

Seen before these rules: v6.1 and v4B swarm shares from the v6.1 ZBZ code path (regional Mc; EL-035, EL-249), and the
T1 outputs of the stopped S1 v4B run (D-B185). v6.3 has not been labelled with this procedure.

## 1. Question
Is the share of swarm seismicity larger at hot plate boundaries (BL, GR; AX and MSH known magmatic systems, reported)
than at cold ones (GP, MFZ, MTJ, GS)? Segments, roles and windows as in s1_common.py (D-B115; W_s 2012-01-01 to
2015-09-01, AX 2014-11-01 to 2017-01-01). The cold side is worded "smaller shares, at most X %", never "pure cascades".

## 2. Catalogs and events
- Headline: v6.3 staging, /wd1/mdenolle_data/catalog_v6/v6.3_staging/catalog_b4_v6.3.csv (md5 5888164d), its
  epicentres, times and M (v6.3_converged).
- Catalog versions, same code: v6.1 (md5 1cd909b5); v4B places with v6.1 M (s1_v4b/input/v4B_s1_input.csv, md5
  fa0c8276, private).
- Event set: s1_common.load_events (tiers A-C, flagged, P1 and not-earthquake events out; v4B: A3.2 pick rule).
  Segments by pb_common.assign_segments (axes v2). No depth enters the labels or the shares.
- Correction 2026-12-12 17:36 PST, after stage A (post hoc): segment assignment is not purely epicentral for GS.
  Onshore events of region "Other onshore" south of 41.5 N go to GS when they lie deeper than Slab2 - 10 km and to OC
  otherwise (pb_common, SLAB_CRUST_KM). Check 7j reports GS without them.

## 3. Completeness (Methods/supplement only)
- Station epochs and recording gaps: s1_epochs.py run on each catalog (RULES 3.3, unchanged). Events inside a gap or
  its tail are left out.
- Mc(s, e) = maximum curvature + 0.2 (s1_common.mc_maxc) over the open time of epoch e, if it holds >= 50 events with
  M; otherwise the segment's largest epoch value Mc_s. Label set L_s: events in W_s with M >= Mc(s, e). Events of the
  365 days before W_s with M >= Mc_s can be parents only.
- b by Aki-Utsu above Mc and b-positive (differences >= 0.2), per segment and per label, with a cluster-bootstrap
  interval.

## 4. Labels (Zaliapin & Ben-Zion nearest neighbour)
- s1_cluster.nearest_neighbour within each segment: epicentral, df 1.6, b 1.0, rmin 0.5 km.
- One threshold: s1_cluster.gmm_threshold on the pooled log10 eta of L_s over all segments except MSH. The
  per-segment thresholds are reported.
- Clusters: connected links below the threshold. Single events: background. Clusters of 2-4: multiplet. Clusters of
  >= 5: swarm or mainshock-aftershock by the project's 2-of-3 rule (workflow/06_analysis/v4_clusters_zbz.py,
  classify: M1 - M2 < 0.5; >= 20 % of events before the largest; mean leaf depth >= 2 with fewer than half of the
  events direct offspring of the largest). This rule is kept because the v6.1, v4B and D-B183 swarm lists use it;
  mean leaf depth >= 5 is the second rule (check 6e).
- Shares of L_s: background, multiplet, swarm, mainshock-aftershock.
- Reference level, not a test: 20 time shuffles (times permuted within each segment and epoch; places and magnitudes
  kept; same threshold). The shuffled shares are reported as a median and a 2.5-97.5 % range beside the real share
  (EXP-147, EL-251: at a dense segment, shuffled times alone make clusters).

## 5. ETAS excess share
- Per segment at Mc_s, starting from the s1_etas stationary fit (background constant within each epoch, 365-day
  memory, the hours after M >= 4.5 events excluded as in RULES 4.1).
- Time-varying background: each target event's background weight w_i = mu(t_i) / lambda(t_i);
  mu(t) = sum_i w_i G(t - t_i; h_i), Gaussian, h_i = time to the 10th nearest event counted by background weight, at
  least 1 hour; K, alpha, c and p refitted with mu(t) fixed; repeat until the excess share moves by less than 0.001
  (at most 20 rounds).
- Constant level mu_0(e): the median of mu(t) over the open time of epoch e. Each event's probabilities: triggered
  phi_i / lambda_i; constant background min(mu(t_i), mu_0) / lambda_i; excess background
  max(0, mu(t_i) - mu_0) / lambda_i. ETAS excess share = the mean excess-background probability of the targets.
  Noise in mu(t) keeps it above zero without any forcing, so a cold-segment value reads as an upper bound.
- Agreement: the mean excess-background probability of swarm, mainshock-aftershock and background events per
  segment.
- One sanity check: one catalog per segment simulated from the stationary fit (no forcing) through the same
  estimator; its excess share is reported beside the real one.
- The stationary ETAS parameters and branching ratios of the 37 main-phase outputs of the stopped S1 v4B run are tabled
  beside the v6.3, v6.1 and v4B fits (exploratory; their p-values are not reported, D-B187).

## 6. Intervals (D-B187), side by side, never pooled
- Bootstrap: labels, 2.5-97.5 % of 1,000 cluster-bootstrap draws (clusters and single events resampled as units;
  fixed seeds). ETAS, 2.5-97.5 % of 50 catalogs simulated from the fitted model (background times drawn from mu(t),
  offspring by s1_etas.simulate) and refitted the same way, on v6.3.
- Location jitter (labels only; the ETAS model is temporal): 2.5-97.5 % of 100 catalogs per segment with epicentres
  drawn from each event's error (s1_common.sigma_loc; v4B the A3.5 medians), threshold fixed; x 2 reported as a check.
- Catalog version: the range over v6.3, v6.1 and v4B places.

## 7. Checks on v6.3 (each reported as the shares it gives; one supplement figure; no verdict rule)
c. Mc + 0.3 in every epoch. d. NND df 1.3 and 2.0; threshold +- 0.5. e. Second typing rule.
f. Events without magnitude added at Mc(s, e). g. Common Mc: the S1 Mc_C rule (s1_common.mc_table).
h. Matched degradation: AX, BL, MTJ and GS thinned to the largest Mc_s and jittered to the largest median location
   error among GR, GP and MFZ; 20 draws.
i. Permanent-station subset: MTJ, GS, AX and BL at M >= 2.6.
j. GS without its "Other onshore" events (epicentral GS; section 2 correction).
k. Known answers: 2015-04-24 Axial eruption events labelled swarm and their excess-background probability; the
   2014-03-10 Mw 6.8 Gorda plate sequence labelled mainshock-aftershock; recall of the 58 Blanco swarms of Kuna et al.
   (2019) SI table 2 (a listed swarm is found when a swarm-labelled BL event lies within 1 h of its first event).

## 8. Not here
Swarm migration and diffusivity: the main session (D-B183, D-B184, /wd1/mdenolle_data/paper_plan/swarm_reloc_1211/);
used, not redone. Absolute depth: none. No p-value, test or synthetic-size study (D-B187).

## 9. Outputs, privacy, compute
Outputs in /wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/minimal/ (private: v6.3 is
unpublished, v4B is McBrearty's). Git holds only code and these rules. At most 32 processes at nice 15. Estimate: about
15-25 core-h (labels, jitter and checks 5-8, ETAS side with its 50-catalog bootstrap 10-15); stop and report above 40.

## 10. Amendments after seeing the data (post hoc)
Written 2026-12-15 14:34 PST by the v4b_ds study lead (label corrected from 14:36: the commit d8de54cd is 14:34:08).
- D-B205 (PI, 2026-12-15 13:30 PST): v4B places + v4B M (McBrearty's magnitudes, s1_v4b/input_v4BM) is the primary arm
  for the swarm share. v4B places + v6.1 M, v6.3 and v6.1 are catalog-version checks. Checks 7c-7j run on the primary
  arm.
- D-B206 (PI, 2026-12-15 14:32 PST). Chosen after the D-B205 run showed that on v4B M the pooled threshold no longer fits
  the offshore segments: at BL the shuffled level reached the real share, and clusters chained over 166 km.
  - Threshold: each segment's own s1_cluster.gmm_threshold on its L_s log10 eta (thr_segment) replaces the pooled one.
    n and the threshold are printed per segment. Segments with n_L < 100 are flagged as unstable, not dropped.
  - Link cut: a parent-child link longer than 10 km (epicentral) is removed before clusters are formed, whatever its
    eta. The child then roots its own cluster with the links below it. If it has none, it is a single (background) event.
  - Both typing rules, the tree metrics, the shares, the cluster bootstrap and the 20 time shuffles are computed on the
    cut links. Shuffled catalogs use the real catalog's per-segment threshold and the same cut.
  - Shown beside it: the pooled threshold with the same cut, and the section 4 result (pooled, no cut). All four arms.
  - Known answers (7k) are read before any share is quoted. Whether the cut splits the Gorda 2014 aftershock zone is
    reported as a property of the rule; the cut stays at 10 km. Kuna 2019 recall counts the swarms that keep >= 3
    labelled events.
- D-B207 (PI, 2026-12-15 15:00 PST; amends D-B206). Written 2026-12-15 15:01 PST by the v4b_ds study lead.
  - "Segment" in D-B206 meant an identified cluster, not a plate-boundary segment. Q-P (pooled or per-plate-segment
    threshold) is open again. Both threshold variants are run side by side and neither is called the answer.
  - Link cut: a parent-child link is kept when its epicentral distance is at most max(10 km, L(M_parent)), where
    log10 L = -2.44 + 0.59 M_parent. L is the subsurface rupture length of Wells and Coppersmith (1994), all
    mechanisms, doi:10.1785/BSSA0840040974: about 6 km at M 5.5 and 37 km at M 6.8, so it exceeds 10 km only above
    M 5.83. M is the arm's own magnitude. On the v6.1-M arms the median offshore M sits about 0.8 low, but at
    the large-event end the order reverses: for 5 of the 8 large events tabulated in EL-319, v4B M is 0.25-0.82
    lower than v6.1 M, so L is longer on the v6.1-M arms there.
  - The D-B206 flat-10-km result is kept as the comparison.
  - Labels per cluster are unchanged: swarm or mainshock-aftershock by both typing rules; singles are background;
    multiplets (2-4 events) stay their own class.
- D-B208 (PI, 2026-12-15 15:23 PST, "yes, accept all four"; answers Q-P, Q-T and Q-E). Written 2026-12-15 15:25 PST by the v4b_ds
  study lead.
  - Primary configuration: v4B places + McBrearty M; each plate-boundary segment's own threshold; link cut
    max(10 km, L(M_parent)); both typing rules side by side, none chosen. v4B places + v6.1 M, v6.3 and v6.1 are run
    the same way as catalog-version checks. The pooled-threshold result goes to the supplement. No ETAS share; the
    Methods note records it as a cross-check that failed its known answer.
  - Persistent source: the steady 2014 stream near Fortuna (February-October 2014, about 40.59 N, 124.09 W). It is
    identified on each arm as the GS clusters with >= 10 labelled events, a median epicentre within 5 km of
    40.59 N, 124.09 W, and a first event between 2014-02-01 and 2014-10-31. Its events are labelled "persistent
    source", neither swarm nor mainshock-aftershock. GS is reported with them (as their own share) and without them
    (removed from L_s). Their IDs and n are listed per arm.
  - Listing rule, written before the list is made; listed, not relabelled. A cluster of the same kind has:
    - n_L >= 10 and a duration of at least 60 days;
    - no dominating large event: fewer than 25 % of its events within 2 days after any of its events with
      M >= Mmax - 0.5;
    - a roughly steady rate: the largest gap between its cumulative event count (as a fraction) and a constant rate
      over its duration is at most 0.2. This is a descriptive distance, not a test.
    The table gives one line per cluster, with both numbers, on every arm. It also gives the same numbers for the
    Fortuna clusters, whether or not they meet the rule.
- D-B210 (PI, 2026-12-15 16:30 PST, "yes, treat the Fortuna stream as one unit"; amends the D-B208 persistent-source
  rule). Written 2026-12-15 16:31 PST by the v4b_ds study lead, before any D-B210 label or share was computed.
  - The Fortuna stream is one unit: every labelled event (set L) whose epicentre lies within 5.0 km (great-circle,
    R = 6371 km) of 40.59 N, 124.09 W and whose origin time falls from 2014-02-01T00:00:00 to 2015-01-31T23:59:59.999
    UTC inclusive is "persistent source" under rule 1 and rule 2, whatever its cluster, type or earlier label.
  - Every other event keeps its D-B208 label, role, cluster ID and cluster type. A D-B208 persistent-source event
    outside the box goes back to its D-B207 label (the D-B208 cluster rule is replaced, not added to); clusters cut
    by the box keep their type for the members outside it.
  - Shares, bootstrap (1,000 draws, D-B208 seeds) and the carried D-B207 shuffled level as in D-B208; GS is reported
    with the unit (own share) and without it (removed from L_s); box events outside GS are listed and relabelled the
    same way, and any segment row that changes is named.
- D-B223 (PI, 2026-12-18 15:53 PST, "yes, move those 121 events and rerun the swarm shares"). Written 2026-12-18 15:57 PST by the main
  session, before any D-B223 label or share was computed.
  - Cause: the Mendocino test of pb_common.assign_segments used the nearest trace of any transform class south of 41 N.
    The short Gorda Ridge offset at 41.05 N is one, so ridge events at 40.92-41.00 N, 47-56 km from the Mendocino
    transform, were labelled MFZ.
  - Rule: MFZ = within 15 km of the Mendocino transform's own trace (sections MFZ* of the adopted axes), south of 41 N.
    Every other test, its order and its distance stay as they were. Applied to all catalog events on the four arms.
    PB_MFZ_RULE=any_otf gives the earlier segments.
  - Labelled events that move on the primary arm: 109 of the 121 counted on 2026-12-18. The other 12 lie 9-12.5 km from
    the west end of the Mendocino trace and stay MFZ; none is a swarm event under either typing rule.
  - Station epochs and gaps are rebuilt on each arm with the new segments; clustering, per-segment thresholds, link cut,
    typing rules, 1,000 draws, seeds and 20 shuffles as in D-B207/D-B208; Fortuna box as in D-B210.
  - One check: on the earlier labels the new script gives FINAL_DB210/final_shares.csv, and segments other than MFZ and
    GR keep their D-B210 values.
