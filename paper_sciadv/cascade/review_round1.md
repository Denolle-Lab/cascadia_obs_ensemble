---
title: "Review round 1 of the bullet manuscript (D-B129)"
subtitle: "Three fresh reviewers read only manuscript_bullets.md and figure_plan.md of commit 79a80614 (2026-12-05)."
---

# Who reviewed

- R1, a skeptical seismologist (catalog statistics, ETAS, oceanic transforms): asked for the main objections and what
  would make them reject the paper even if S1 comes out as hoped.
- R2, a Science Advances handling editor: asked "what is the one result", whether it is a Science Advances paper, and
  what each fallback is worth.
- R3, a consistency checker: tags, numbers, pending bullets that leak an outcome, jargon, citation placement (56
  items).
- Each reviewer got the draft only, no reports or code.

# How each point was handled

- **Adopted**: changed in manuscript_bullets.md or figure_plan.md (revision of 2026-12-05).
- **Proposed**: the change would alter the registered S1 rules (RULES_catalog_tests.md, commit 04bfadd0 and amendment
  A1), the decision record or the scope of the paper, so the paper stream cannot make it. It goes to the PI (open
  questions in status_paper.md) and, if the PI agrees, to the rules stream as an amendment before the real-data run.
- **Already in the rules**: the registered rules already do it; the outline now says so.
- **Declined**: with the reason.

# R1, skeptical seismologist

## 1. A low-alpha cascade and forcing cannot be told apart; the calm fit biases T2-T4

- Already in the rules: T1 refits alpha for the real catalog and for every null catalog (RULES 4.2); alpha and the
  branching ratio are reported (RULES 5); the synthetic study measures false alarms on swarm-making cascades with
  alpha 1.0-1.2 and no forcing (scenario S5) and the dependence of T2-T4 on T1 (RULES 12.1, 12.3).
- Adopted: Results 2 says the magnitude-shuffle result points to a difference in alpha or in forcing; Results 5 says
  T2-T4 depend on T1 and are not independent evidence; Discussion "Cascade with low alpha, or forcing?" states the
  limit and its cost in power.
- Proposed (changes RULES): a second T1 run with alpha bounded by aftershock-calibrated values; per segment, the
  lowest alpha at which a pure cascade still fits; DRIVEN defined as "not a cascade with alpha >= X".

## 2. Catalog misfit can make DRIVEN windows; S1-syn plants forcing only in clean catalogs

- Already in the rules: station epochs, recording gaps, short-term incompleteness and K16 (events without
  magnitude) (RULES 3.2, 3.3, 3.7); cascade-only synthetic catalogs with Omori misfit, short-term incompleteness and
  detection steps between epochs (scenarios S4, S6, S7; RULES 12.1).
- Adopted: [known] bullet that the uniform Mc 2.15 equals GR's own Mc (no margin); Discussion lists the artefacts
  that mimic bursts; the T1 window bullet now asks for station epoch and the daily share of events without magnitude.
- Proposed (changes RULES): a DRIVEN window must persist at Mc + 0.5 and Mc + 1 and must not coincide with a change
  in station count or noise; the cascade-only scenarios the study lacks (station loss within an epoch, missing
  magnitudes in bursts, alpha varying along strike, the ML-Mw break); bursts injected into the real GP and MFZ
  catalogs. RULES 12.4 freezes the scenarios at commit 0804c68a, so any addition needs a new amendment and a rerun.

## 3. Sample size: BL has five times more events; GP is one sequence

- Adopted: [known] bullet that one sequence dominates only GP (61 % of its Q1 events, the 2014 Mw 6.8), against
  5-11 % at the other cold segments and 6-7 % at BL and GR (CHK); the excess share with its interval is listed as a
  pending per-segment result.
- Proposed (changes RULES): BL subsampled in time blocks to the cold sizes, spread of calls reported.

## 4. Hot/cold labels contradict the evidence; GP and GS are not boundaries; n = 2; the hot segments are coupled

- Adopted: Reading key defines hot and cold as names of settings, says temperature is not measured, and says GP and
  GS are not boundaries; the abstract and Results use "spreading-related" and "swarm-poor"; process titles offered;
  [known] bullet that a Blanco sequence began 35 hours after the Gorda plate Mw 6.8 (RULES 3.8).
- Adopted: a geometry check (median epicentral distance to the nearest picked station: BL 23.6, GR 23.0, MTJ 11.5,
  GS 17.7, GP 32.2, MFZ 44.4 km; CHK, depth-free). It shows the station geometry does not line up with the groups.
  R1's "close-station share" uses v6.1 depths, so the outline uses the depth-free distance instead.
- Already in the rules: each segment is also run at its own Mc (RULES 3.4). JR stays below the 200-event floor at
  its own Mc (169 events), so it is not lifted; EN, EXR and SOV have fewer than 60.
- Proposed: the group names for the final text (PI decision; D-B115 names the groups hot and cold).

## 5. Not confirmatory

- Adopted: the registration bullet now reads "before any test statistic was computed on real data; the swarm split
  that set the groups had been seen" and is tagged [known] *RULES*; Limits says S1 is not out of sample.
- Proposed (scope): replication with the same rules on independent data (NOAA hydroacoustic catalogs, OOI cabled
  catalogs at Axial and Endeavour, NCSN for the Mendocino segments, the land-only years 2010-2011 and 2016 of this
  catalog).

## 6. Steady forcing excluded from "driven" without saying so

- Adopted: the Introduction defines "driven" as transient forcing on 1 hour to 60 days; [pending S1] bullet for the
  background share (one minus branching ratio) per segment as a descriptive measure of steady forcing; Discussion
  "Creep without swarms" says what "cascade" means at a cold segment.

## 7. T3 biased toward DRIVEN at the segments with large location errors; ML-Mw from European data

- Already in the rules: null sequences carry each segment's location errors and sizes are corrected for them (RULES
  4.3, 7).
- Adopted: Results 5 says T3 can support H-driven only and may become descriptive (rule 12.4); Limits names the
  European ML-Mw relation and ML saturation.
- Proposed: ML-Mw residuals by group for the tensor events, as a known number (needs a short computation; not done
  here).

## 8. The Axial known answer is too easy; forecasting untested

- Already in the rules: AX is also reported without January-June 2015 (RULES 10.4); the outline now says so in
  Results 4.
- Adopted: forecasting bullets are (Interpretation) and say S1 does not test forecast skill; the abstract's last
  bullet is worded by the verdict.
- Proposed (changes RULES): a degraded known answer (AX at Mc 2.15, picks only from stations beyond 20 km, without
  January-June 2015, must still be DRIVEN); a pseudo-prospective forecast test (information gain of ETAS plus a
  transient over ETAS on a held-out 2015).

## 9. Novelty overstated; missing precedents

- Adopted: the gap bullet now names the design only (simultaneous recording by one array, one magnitude scale, one
  clustering, registration, a known answer in the data) and "two hot and four cold segments are testable".
- Adopted, resolved by DOI and cited: Holtkamp & Brudzinski 2011, Nishikawa & Ide 2017, Reverso et al. 2015,
  Kisslinger & Jones 1991, Page et al. 2016, Dascher-Cousineau et al. 2020, Bohnenstiehl et al. 2002, Boettcher &
  Jordan 2004 (now also for low aftershock productivity).
- Not added: Mogi 1963 (no DOI); the Dziak and Fox hydroacoustic papers (no specific paper named; the PI can add
  DOIs to extra_dois.txt).
- Adopted: the Introduction says a Blanco excess and a Mendocino deficit would repeat earlier studies.

## R1 smaller points

- EXP check passes on UNDETERMINED; "T1 or T2" gives the title two chances: proposed (changes RULES 9.5 and 10.5).
- The Blanco-Mendocino pair is imperfect (older Pacific side, transpression, next to the triple junction, partly
  land-recorded): adopted in Discussion "Temperature or setting?".
- Ross2020 is fluid diffusion: adopted (moved to fluid pressure).
- Who reported 0.1-1 against 2-10 MPa: the RULES literature notes give it to Roland & McGuire 2009, so the outline
  keeps that attribution, worded "about ten times lower", and drops Lohman 2007 from that bullet. To check against
  the paper itself before submission.
- Zaliapin & Ben-Zion used ETAS synthetics: adopted ("the reference is ETAS synthetics, not each region's own fitted
  model").
- "3 of 47 resolvable swarms migrate" argues against widespread fronts; D90 diffusivity may be an artefact: adopted
  (migration moved to supplement Text S13 as a count only; the diffusivity is no longer quoted).
- Location errors are formal errors in a biased model: adopted (Results 1 says "formal").
- S0-Q1 rerun as a gate for the title: adopted (Results 2, last bullet).
- "None lies above the ground or seafloor": adopted (removed; the v6.2 criterion is a count with criterion zero).
- 18 of 18 runs use the same recordings: adopted (said in the bullet).
- Time-shuffle null for every segment: adopted (Results 2 lists the excess for all nine hot and cold segments and
  which pass the 95th percentile).
- Quote excess over the time-shuffle null, not raw shares: adopted in Results 2; the abstract keeps the uniform-Mc
  shares (R2's request) because the null excess is per segment, not per group.
- Q1 test names collide with S1's T1-T4: adopted (the outline no longer uses Q1 test labels).
- Transformed-time residuals in a main figure: adopted (figure plan Fig. 3).

# R2, Science Advances editor

## The one result

- R2: as it stands, the one result is the descriptive split, which repeats Zaliapin & Ben-Zion 2016 inside one
  catalog; the best realistic outcome is "the two testable spreading-related segments are driven, the four
  swarm-poor ones are not", with temperature and setting still confounded.
- Adopted: Discussion "The one result" now starts from that fallback as the plan of record.

## Ranked objections

- 1, temperature in the title: adopted as an open question (title options in the outline); the working title stays
  until the PI decides, because it is the PI's (D-B121) and RULES 10.5 governs it.
- 2, abstract without stakes: adopted (forecast stakes first; uniform-Mc numbers 23.5 % against 1.5 %; "the split
  follows the boundary setting").
- 3, hot half rests on one test at two segments: adopted (claims named by segment; Axial without January-June 2015;
  synthetic power at BL and GR sizes; "exclude 5 % forced events" tagged as dependent on power).
- 4, fallback-to-journal mapping: recorded here for the PI; the outline's fallback titles follow RULES 10.5.
  - SUPPORTS BOTH with the transform pair: Science Advances, if a forecast consequence is shown.
  - SUPPORTS BOTH without the pair or the Explorer check: borderline; Science Advances only with a forecast test,
    else GRL.
  - One hypothesis only: GRL or JGR Solid Earth.
  - MIXED, NEITHER, REVERSED: Seismica (catalog plus a registered framework with a null result), or BSSA/SRL.
- 5, forecasting asserted: adopted (interpretation only; a forecast test proposed to the PI).
- 6, "every boundary type" oversold; megathrust absent: adopted ("two hot and four cold segments are testable";
  [known] bullet on the megathrust segments' counts and why they are in neither group).
- 7, too long, too many figures: adopted (mechanism and depth moved out of Results; figure plan cut to four main
  figures plus an optional fifth).
- 8, "what is new" will not land: adopted (design-only gap bullet; the steady against episodic creep hypothesis is now
  in the Discussion before the temperature section).
  - Not adopted: a hazard bullet on the northern California coast. The paper has no hazard result; the PI may add one.

## R2 smaller points

- Segment codes, D-B numbers and stage labels out of the main text: adopted as a rule in the Reading key ("the final
  text uses names, not codes"); the outline keeps codes because it is a working document.
- MSH out of the abstract's hot list: adopted.
- Say early that the claim rests on BL and GR: adopted (Introduction "Gap and design").
- Teaser with a number and a consequence: adopted as the pending teaser's requirement.
- "Creep without swarms" before "Temperature or setting?": adopted.
- T3 likely descriptive: adopted (Results 5 and Limits).
- Terms for general readers: adopted (Reading key "Terms"; codes and verdict labels marked for removal in the text).

# R3, consistency checker (56 items)

- Adopted, 50 items, including:
  - Inconclusive results now say "inconclusive" everywhere (items 1-3); registration retagged [known] (4, 5); "at the
    same time" softened and dated 2011-2015 with a citation for the deployment and 2012-2015 for the S1 window (6,
    18).
  - The 35-hour fact has its own [known] bullet (8); "would repeat published results" moved to the Introduction (9);
    PLAN added as a source code (10); D-B147 marked as proposed (11); one tag per item (12); v6.1 depth results
    removed from Results (14).
  - Numbers: the 727-event count dropped (15); 2,097 named as v5.1 families with 7 + 18 + 2 (16, 17); "34 control
    runs (K1-K18 with their variants)" (19); JP named with EXP (20); T2 testable segments named (21); "21 segments"
    from the b table instead of "19 on plate boundaries" (29); the magnitude-shuffle values checked in
    nulls_units.csv (GP 56.5 %, MFZ 12.5 %, MTJ 13.2 %, GS 11.5 %) and worded as swarm shares (30); T2 floor, Mc for
    "Mc + 1.5" and AX/EXP counts at 2.15 given (31).
  - Leaks: forecasting worded by verdict (33, 34); "test which forcing" (35); BL and GR named (36); acceptance
    criteria as counts (37); figure plan Fig. 3C and Fig. 5 wording (38, 39); Vp/Vs prediction marked
    (Interpretation) (40).
  - Wording: terms defined in the Reading key (41); D90 used only for depth in figure captions, no diffusivity quoted
    (42); stage codes declared distinct from supplement numbers (43); "stability" (44); hyphens fixed (45); "put more
    earthquakes in swarms" (46); "event density explains half" at Axial (47); depth section removed (48);
    "segments" for the cold group (49); multi-claim bullets split (50).
  - Citations: Ross2020, BenZion2006, Lohman2007, ETAS and static stress split (51-54); NonLinLoc (Lomax2000), the
    Cascadia Initiative (Toomey2014), the Axial eruption (Wilcock2016) cited (55).
- Not changed, with reason:
  - 32, "141 v4 fault surfaces": the figure plan item is removed with the v4 figures.
  - 55, Aki-Utsu and Holm: no DOI for Aki 1965 or Holm 1979 (listed as unresolved); the "independent OBS catalog" is
    named (Niksejel & Zhang 2026, no DOI).
  - 56, keys Group2024, BESAG1991 and Lomax2021 (a 2022 paper): kept as build_bib.py generated them, because keys are
    never typed by hand.
- Moved to the PI: 11 (adopt D-B147 or not).

# Points for the PI from this round

- Title and group names (R1 4, R2 1).
- Rule changes before the real-data run (R1 1, 2, 3, 8, smaller 1): alpha-bounded null; persistence of DRIVEN windows
  at higher Mc and away from station changes; misfit scenarios in the synthetic study; BL subsampling; bursts injected
  into real cold catalogs; degraded Axial check; DRIVEN required at EXP for temperature wording; correction for the
  "T1 or T2" double chance.
- Scope: independent-data replication (R1 5); a pseudo-prospective forecast test (R1 8, R2 5).
- Target journal by verdict (R2 4).
