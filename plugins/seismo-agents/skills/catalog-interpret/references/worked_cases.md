# Worked cases from the Cascadia OBS ensemble (2026-09 to 2026-12)

Each case gives the question, what happened, the node of tree E that stops or fixes it, and the rule. Numbers come from
the project's own catalogs (v5.x to v6.1) and decisions, through the public experiment ledger.

## 1. The depth-limit headline (failed)

- Question: what limits the depth of offshore earthquakes, temperature or composition? (D-B115, Q2).
- What happened: on v6.1, plate-interior seismicity sat 9-12 km below the 800 C conductive isotherm (D-B118). Read as
  a hot brittle base, it implied brittle-base temperatures of 1064-1321 C (EXP-157). The result was "robust under
  every control", but every control was a choice made on the same biased depths. The seismicity base was also compared
  with the 7.5 km/s level of the model that located the events, where that model was the start model (EXP-158). The
  verdict flipped with the Monte Carlo seed, 14 of 20 seeds against 6 of 20 (EXP-159). A depth-bias control was added
  only after registration (EXP-160).
- Nodes: E4 (convert to temperature: impossible), E5 (circular velocity level), E6 (register the depth-bias control),
  E8 (propagate the measured offsets), E3 (depth gate not passed).
- Rule: before any depth-limit claim, convert D90 to temperature with a cooling model; beyond the brittle limit by
  more than the thermal-model uncertainty, stop and audit the depths.

## 2. The swarm-share split (survived)

- Question: what sets how a plate boundary releases slip, swarms or mainshock-aftershock sequences? (D-B115, Q1).
- What happened: nearest-neighbour clustering with epicentral distance gave a swarm share of 18-29 % at hot
  boundaries against 0.7-2.8 % at cold ones (D-B121). It survived every catalog change because it needs no depth
  (EXP-161). Two weaknesses: the split repeats a published global classification (Zaliapin & Ben-Zion 2016,
  doi:10.1093/gji/ggw300), and the thermal control was registered with its numbers already known and only a handful
  of segments, so it is descriptive (EXP-162).
- Nodes: E1 (novelty first), E3 (depth-free lead), E6 (state the origin of each hypothesis).
- Rule: when depths are not validated, lead with epicentre- and time-based statistics, with network-change and Mc
  checks, and keep depth as a supporting result in validated subsets.

## 3. Rules for the cascade-against-driven tests (practice to copy)

- What happened (D-B123, D-B127): three fresh reviewers found that one test as drafted could not reject either
  hypothesis (EXP-176). Synthetic null catalogs found two code bugs that raised a false-positive rate from 0.06 to 0.25
  (EXP-177). The controls had skipped their own calibration; fixing that cost about 20 h of compute, accepted by the
  PI (EXP-178). The power study showed the cascade hypothesis could not be supported at the real sizes: a cold segment
  of 250-460 events needed p >= 0.87-0.95 (EXP-179). A rule change after an interim look at the synthetics was
  disclosed with both versions kept (EXP-180). Real data waited for an accepted catalog that did not arrive (EXP-175).
- Nodes: E6, E7, E9.
- Rule: rules are ready only when independent reviewers and a synthetic study through the exact code show every
  verdict is reachable at the real sample size (EXP-174).

## 4. The Gorda depth gate (worked as a kill switch, late)

- What happened: M >= 4 depths sat 19.6-23.0 km below moment-tensor centroids, and the offsets split by
  nearest-station distance: near-station events near zero, far events far off (EXP-169). That pattern is a location
  bias and should have sent the work to the location chain at once. The same study wrote "no local catalog exists"
  while an independent OBS catalog was arriving on disk (EXP-156).
- Nodes: E3 (depth gate), E8 (offsets by nearest-station class), E1 (search before writing "no reference").
- Rule: in every depth comparison, split offsets by nearest-station distance and tier; a near-zero near-station offset
  with a large far-station offset kills the claim and opens a location-chain ticket.

## 5. Four scoping outcomes (cheap and right)

- Plate ends: NO-GO, none of the 232 interior events had a reliable depth (EXP-171).
- Ridge styles: one segment well covered; moved to external catalogs, and found a catalog error on the way (EXP-172).
- A fault-end cluster: paused; a 3 km depth error would flip the verdict (EXP-173).
- Blanco bends: PASS unreachable by design, and the idea was already published (EXP-170).
- Node: E2. Rule: inventory first (events per tier, depth-reliable count, stations per zone and year, external
  catalogs); decide GO or NO-GO before writing rules.

## 6. Fault surfaces (unstable, and implausible offshore)

- What happened: sequential plane fitting assigned most events, but only 42 of 130 non-strand surfaces survived
  detection reruns, subsampling and perturbation; geometry and membership changed across versions (EXP-140). Offshore
  surfaces at 30-60 km and a swarm 30 km below the slab top were depth artefacts that quality flags called "ok"
  (EXP-151). A dip rule had to be applied after every reassignment step (EXP-136).
- Nodes: E4, E8, E9.
- Rule: fit fault surfaces only on a frozen, depth-accepted catalog; report a surface only if it survives reruns, an
  80 % subsample and perturbation by the event errors; label the rest exploratory.

## 7. Migration, precursors and links (caught at the figure check)

- A "10 km/day migration" was an artefact (EXP-137); a transform precursor did not survive station operation and Mc
  per period (EXP-138); a foreshock link rested on one low-quality event whose error exceeded the link (EXP-148).
  Migration stays provisional without a waveform double-difference catalog (EXP-141).
- Nodes: E8, E10 (re-draw every claim from the data before writing it).

## 8. In-situ Vp/Vs as a fluid indicator (looped three times)

- Tried three times without a feasibility pilot; 27 usable families in the end (EXP-143).
- Nodes: E0, E7. Rule: pilot three families (S windows free of P energy, slope dilution from differential-time errors,
  families per group) before planning.

## 9. Chasing catalog versions and framings (looped)

- Interpretation chased six catalog states in 16 days and about eight paper framings in 14 days (EXP-204, EXP-203). A
  full program of builder-verifier pairs on v5.1 refuted 16 of 88 claims and was superseded by v6.0 the next day
  (EXP-145). Headline figures were drafted before the gate verdict (EXP-168).
- Nodes: E9, E10, stop rules.
- Rule: interpretation starts only on a catalog version whose acceptance passed; until then only depth-free,
  version-robust descriptive work, and every catalog-derived number marked pending.

## 10. b-values between settings (unresolved)

- b per segment did not split hot from cold, and the per-region ML-Mw check required by D-B041 was not produced
  (EXP-144). A b change between two catalog versions, suggested by unpaired numbers, was refuted by a paired bootstrap
  (EXP-150).
- Nodes: E3 (magnitude gate), E8.
- Rule: compare b only with a paired or block bootstrap at a common Mc, after a per-region ML-Mw table on matched
  events.
