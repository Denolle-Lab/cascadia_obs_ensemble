# Catalog build: steps in detail

This file expands the steps of `../SKILL.md`. Each step gives why it exists, what to do, what to
write, when to stop, and the evidence. Evidence ids:

- `EXP-nnn`: experiment ledger of the source project (Cascadia OBS ensemble, 2026-08 to 2026-12),
  public-safe version, shipped as `knowledge/ledger_public.jsonl`. Each entry holds a title,
  outcome, lesson and agent rule; older ids (CB-, DS-, MT-, TB- ...) are in its `aliases` field.
- `AP-nn`: recurring anti-patterns of that project.
- `D-Bnnn`: its decision log. "Proposed" means the decision was never adopted by the PI.
- "Source project" numbers are examples of size, not thresholds for a new region.

Thresholds marked "(proposed)" were never tested as rules. Record each one you use in
`gates.yaml` as your choice, with the reason.

The setting the lessons come from: sparse ocean-bottom seismometers (OBS) offshore, dense land
networks onshore, deep-learning picks, a graph-neural-network associator, NonLinLoc in a 3D model
assembled from community and published columns, station terms, and joint tomography. Most rules
are general; the offshore depth rules matter most wherever stations are far from the events
compared with the focal depth.

---

## A0. Plan before any run

**Why.** Rounds that did not start by checking what had been tried re-argued the previous round:
a tile pilot ran four times in 17 hours (EXP-123), a model build needed seven fixes in a day
(EXP-125), an ensemble ran three times before its mean model was checked (EXP-092). Versions
were registered below their own targets and built upon, because nobody had said in advance which
gates block (EXP-058). Known defects with no owner stayed open for weeks (EXP-080, EXP-097,
EXP-212).

**Do.**
1. Search the project record (`project-memory` skill) and the experiment ledgers
   (`experiment-ledger` skill): the question, the method, the parameter and every version string,
   in a few phrasings. Read each hit at its source. Log the result in the
   build plan, with ids.
2. Fill `templates/build_plan.md`:
   - the question and what answer would change the next decision;
   - earlier runs of the same arm, and what is different now;
   - the discriminating prediction: what you expect, and what result would make you stop;
   - the cheapest check that could change the decision, run first (AP-17). Example: a
     network-catalog-against-centroid comparison took minutes and showed the offshore bias that
     weeks of relocation and tomography had not (EXP-030);
   - compute estimate, measured at the production worker count with peak memory (EXP-273);
   - the rerun counter for this arm (start at 0).
3. Fill `templates/gates.yaml`: every gate of steps A1-A11 and of validation, blocking or
   advisory, with threshold, reference and source. Blocking is the default. A failed blocking gate
   is never turned into a "stated limitation" without a PI decision (EXP-058, EXP-262).
4. Fill `templates/defect_register.csv` with every known defect, workaround and follow-up: owner,
   the constraint behind it, the products that depend on it, the trigger that reopens it and the
   test that closes it. A step that depends on an open item does not start (EXP-097, AP-09).
5. Reference inventory: list every external reference already on disk or public (network
   catalogs, moment-tensor centroids, local OBS catalogs with data releases, published depth
   ranges and velocity columns with their datums). Put each into `chain_scorecard.csv` as a
   column before the first relocation (EXP-030, EXP-049).
6. Engineering hygiene for every step (each item failed at least once):
   - launch long chains from a frozen copy of the code; never edit a script a running job reads
     (EXP-259);
   - run tests with production roots read-only, and pass the output root as one explicit
     argument (EXP-248);
   - benchmark and accuracy-test on worst-case samples (far-arrival-heavy chunks, all
     station-phases, longest paths) and report max and p99 next to medians (EXP-228);
   - name the iteration and output file of every solver diagnostic, and check in the code which
     file holds each solved parameter (EXP-231);
   - every guard or assertion gets a negative test that feeds the bad input and expects a
     non-zero exit; identify grids and models by content hash, not by path (EXP-243);
   - after every join or subset, print a membership summary and assert it matches the label
     (EXP-242).

**Write.** `build_plan.md`, `gates.yaml`, `defect_register.csv`, the scorecard header,
`manifest.json` (`seismo provenance manifest start`).

**Stop if.** The same experiment is in the record and nothing material changed; no gate is
declared blocking; the cheapest decisive check has not run.

---

## A1. Account for every row

**Why.** Rows vanished without a message at every stage: a pick merge left out millions of picks
(EXP-026); 63 of 65 western OBS were never picked (EXP-003); a probability filter would drop
17.1 M picks whose probability column was empty (EXP-199); a tile grid box dropped 6.75 % of
arrivals (EXP-010); five-pick events were skipped by a six-phase minimum and kept their old
positions (EXP-017); whole networks were missing for months and were found later as "missing
earthquakes" (EXP-033); a balancing rule removed whole regions from a data set twice (EXP-079).

**Do.**
1. `checks/stage_counts.csv` (template): for every merge, filter, association and location step,
   the count in and out per sub-region and station class (land, OBS, network), with the reason for
   every drop.
2. Station coverage: stations with data in the archive for the period against stations with picks
   (`checks/station_coverage.csv`).
3. Pick density per network per month (`checks/pick_density.csv`).
4. Before any filter on a column, its null count by source or version.
5. Reconcile a merged pick table against the per-station-day picker outputs; check that no output
   file was still open when it was merged (EXP-026).
6. Station inventory: rebuild derived inventories from the exact pick set in use; every station
   with picks has metadata (and, for amplitudes, a response valid at each pick time) (EXP-275).

**Stop if.** A station with more than a few days of data has zero picks (EXP-003); a network
month falls below 10 % of its median without a known outage (EXP-033); a filter column is more
than 1 % null and the filter would drop those rows (EXP-199); a merged table differs from its
sources for any station-day (EXP-026); a region or station class loses all of its rows, or more
than half, without a written reason (AP-15).

---

## A2. Pick timing and picker sanity

**Why.** Whole-day reads with merging accumulate sample-rate error, so analog channels gave picks
up to about 0.5 s off by the end of a day; the fix was to time each pick from its own record's
header (EXP-019; D-B072, D-B075). Free-running OBS clocks drift; location residuals absorb part
of the drift, so it is found best in differential-time residual trends (EXP-023; D-B090).
Fragmented station-days produce false picks at data joins (EXP-006), and the same artefact sat in
older pick sets (EXP-007). Two OBS pickers agreed on few picks and differed by a common 0.1 s
(EXP-032). A picker trained on the target network cannot be evaluated on it (EXP-004).

**Do.**
1. Day-merge drift: compare record headers with day start plus sample count for every
   channel-day; re-read a sample of picks from short windows around the pick.
2. Re-time only when the co-located test confirms the headers: regress pick differences against
   GPS-timed neighbours on the correction; the slope must go to about zero (methods matrix P13,
   co-located slope test).
3. Clock scan: per OBS, the trend of cross-correlation differential-time residuals over time;
   candidate epochs go to a person, who confirms each one. Correct and flag picks; never drop
   them (D-B090).
4. Fragment scan: picks per station-day against fragments per day; flag days above the station's
   99th percentile of pick rate that coincide with fragmented data. Apply any new artefact rule to
   every older pick set too (EXP-006, EXP-007).
5. OBS picker check: compare with a second picker on a sample (match rate within 0.5 s, median
   time difference) (EXP-032). Check whether a candidate picker's training set includes the
   target networks (EXP-004).
6. Every deferred clock epoch or timing item goes into the defect register with an owner and a
   gate. In the source project, 129 deferred epochs were never applied (decision tree A2).

**Write.** `checks/timing_headers.csv`, `checks/colocated_slope.csv`, `checks/clock_epochs.csv`
(with a `confirmed_by` column), `checks/fragment_days.csv`, `checks/picker_compare.csv`.

**Stop if.** A channel-day differs from its record headers by 5 ms or more and is not re-timed
(D-B075 rule); a short-read sample differs from the day-trace pick by more than one sample
(EXP-019); an OBS residual trend exceeds 1 ms/day without review (EXP-023); a second picker
differs by more than 0.05 s in median, or matches fewer than 50 % of picks (EXP-032), until
reported to the PI.

---

## A3. Audit the incoming association catalog

**Why.** An incoming association catalog had events above the surface. They were first treated
as a display datum, then traced to an association locator with no free surface (EXP-035;
D-B055). Its depths were then replaced on that invariant alone, without scoring the old and the
new depths offshore against external references (EXP-036). Large network events were missing
from it (EXP-037). Its code commit, configuration and model were never recorded (EXP-197). An
audit that only listed impossible values did not block anything (EXP-034).

**Do.**
1. `seismo catalog normalize` with the producer's depth datum; unknown stays unknown and is read
   both ways (CONSTITUTION B7). `seismo catalog summary`.
2. Provenance file: code commit, configuration, velocity model, depth datum, environment. If any
   is unknown, ask the producer through the PI before building on it (EXP-197, EXP-232).
3. Physical possibility: travel times positive, depths below the solid surface
   (`seismo depth above-surface`), sigma finite (EXP-034).
4. Dates: every pick after its origin and on a consistent date (decision tree A3; methods matrix
   P12, association checks).
5. Completeness: match every network event of M >= 4.5 in the region and period by time and
   distance; trace each miss (to missing picks, a network gap or the associator) (EXP-037,
   EXP-033).
6. Far-pick screen: events built from far phases only (for example Pn picks hundreds of km away)
   are likely mis-associations (methods matrix P12).
7. Keep the incoming catalog as a reference arm in every later scorecard (EXP-232).

**Write.** `checks/association_audit.csv`, `checks/large_event_match.csv`,
`inputs/provenance_incoming.yaml`.

**Stop if.** Any physically impossible value (block release; report counts) (EXP-034, EXP-035);
any large network event missing without a written reason (EXP-037); provenance unknown
(EXP-197). Before replacing its depths, the replacement must beat it on external references in
every sub-region (EXP-036).

---

## A4. Gate the location model

**Why.** The offshore start model was built with a continental Vp(Vs) rule, a Vp/Vs floor and a
generic young-ocean 1D, and was never compared column by column with published oceanic structure:
no slow sediment top, no oceanic Moho under one plate, and a top about 1 km/s too fast elsewhere
(EXP-076; D-B005, D-B119, D-B122, D-B159). Every catalog was then located in it, because the
tomography did not resolve those nodes and returned the start there (EXP-099). The first 3D
relocation in that model made most of the offshore deepening (EXP-011). Where published local 1D
location models were used, depths matched local catalogs (decision tree A4). The v0 plugin audit
checks only the Moho and the mantle, so it would pass a fast top (EXP-124).

**Do.**
1. Sample the exact grids the locator will read under every sub-region and tectonic unit. For
   each column, measured from the seafloor: vertical one-way P and S times to 10 km below the
   seafloor; the depth where Vp first reaches 7.5 km/s (Moho proxy); Vp at 10 km below the
   seafloor; Vp and Vp/Vs in the top 0.5-1 km (diagnostic only). (Literature-priors protocol,
   section 5; `literature-priors` skill.)
2. Compare with published local location and refraction models from full texts (datum settled for
   each), the region's prior registry (`seismo priors profile`) and a global reference
   (CRUST1.0). Use the union of published values where several exist.
3. `seismo model audit`: equals-start mask, unresolved nodes, share of hypocentres in them, Moho
   and mantle against the registry.
4. Slow top: compare the model's vertical S delay under each OBS with the observed S static or
   Ps-P delay. A literature slow top must still match each station's delay; one corrected model
   fixed one region and deepened another because its S delay was about twice what the data allow
   (EXP-127).
5. For each reference study, list its stations; where they are not in your pick set, label that
   sub-region model-controlled (EXP-072).
6. Quick-look slices (fixed depth below sea level and below the seafloor, and sections) shown to
   the PI before the model feeds anything (decision tree C2).
7. Where the model failed, hand to the tomography agent (tree C). Do not relocate offshore events
   in a model that failed this step.

**Write.** `checks/model_columns.csv` (per sub-region: metric, model value, published window,
verdict), `checks/model_audit.json`, `checks/reference_stations.csv`, the quick-look figures.

**Stop if.** A continental Vp(Vs) rule or a Vp/Vs floor is applied to oceanic crust; a generic
ocean 1D is used where a local model exists; a column has no slow top, no Moho at the published
depth (no Vp of 7.5 km/s above 20 km under an oceanic plate), or mantle Vp below the published
range (EXP-076). Default windows (`literature-priors` protocol, proposed): vertical times within
15 % (hard 30 %); Moho proxy within 2.5 km (hard 5 km); mantle Vp within 0.3 km/s below the
reference (hard 0.6 km/s).

---

## A5. Check the forward times

**Why.** The inversion code's ray tracer stopped bending once segments were shorter than 10 km
(an upstream default). In a model with a slow top it made times too slow, up to about 0.13 s for
P and 0.71 s for S in the source project. The cause was written down on day one, judged constant
per station in a smooth model, and absorbed into per-station corrections; it then biased every
later run of that code, and every test that used the same code (resolution, ensemble calibration,
null truth, start tests) was blind to it (EXP-081, EXP-084, EXP-091; D-B028, D-B162). An
independent eikonal code found it in one night (EXP-128). Production location grids were 1.5-2 %
too slow, and the depth effect on the catalog already built with them was never measured
(EXP-080). Negative travel times appeared next to stations in 101 of 1,392 grids from an
extrapolation formula, and later in station-corrected grids (EXP-116; D-B052, D-B128).
Point-sampled thin slow layers gave large S errors four times in different tools (EXP-094).
Grids that stopped at 80 km pinned intraslab events at the bottom (EXP-018). A model-error
setting pulled events toward short paths, which synthetic perfect data exposed (EXP-016).

**Do** (for every new model, grid, code build or model class):
1. Exact reference: `seismo locate1d tt` (or TauP) on 1D columns cut from the production model,
   including its thin layers. A smooth-model check is not enough (EXP-081).
2. Independent code: a second code of a different family (eikonal against ray bending) on the
   production model and real station-event paths, P and S, binned by distance. Report median,
   p95, p99 and max per bin (EXP-228).
3. Refinement: grid spacing h against h/2.
4. Vertical times through each station's column: continuous model against the code's
   representation; node values averaged in slowness over each cell, never point-sampled
   (D-B160; EXP-094).
5. Station elevation against the model surface at every station (EXP-067).
6. Assert no negative node and times increasing with distance in every grid written, raw and
   station-corrected (D-B128; EXP-116).
7. Grid extent: bottom deeper than the deepest expected seismicity and the slab, with margin
   (EXP-018); events at grid faces are flagged.
8. Synthetic perfect data: relocate synthetic events with exact times in the production template
   (EXP-016).
9. Read the code once for hard bounds, clips, implicit types, FORMAT widths and defaults; list
   them in the defect register (EXP-093, EXP-283).
10. Numerical noise floor: rerun with a negligible perturbation (for example 1e-6 s on the
    picks) and flag events that move more than 1 km under it (EXP-118).

**Write.** `checks/forward/forward_check.json` and `checks/forward/forward_check_bins.csv` (from
`seismo forward compare --out-dir <run>/checks/forward`: code, phase, distance bin, n, median, p95,
max, plus the residuals; `seismo validate collect` maps the FORWARD_* checks to gate B2),
`checks/vertical_times.csv`, `checks/station_surface.csv`, `checks/negative_nodes.csv`,
`checks/synthetic_relocation.csv`, `checks/noise_floor.csv`.

**Stop if.** The median difference exceeds 0.02 s (P) or 0.035 s (S), or the 95th percentile
exceeds 0.05 s (P) or 0.0875 s (S) (D-B015, proposed; S = P x 1.75; EXP-296); the difference trends with distance (a code or grid error, never a
station constant: EXP-084); any negative node (EXP-116); station-surface mismatch over 0.3 km
(EXP-067); any event within 5 km of the grid bottom (EXP-018); any synthetic event above the
surface or a median synthetic depth error over one grid cell (EXP-016).

Keep in mind: the independent forward check is only as fine as its own grid (one eikonal code
was 0.1 s slow for S at 0.5 km spacing), so it detects errors larger than its own (methods
matrix P14).

---

## A6. Absolute location, with baseline arms

**Why.** In one model, three locators agreed on depth in paired medians; changing the model moved
depths by kilometres (EXP-131). The network 1D models beat every 3D column on offshore
moment-tensor centroids, while failing onshore and at a local site, and agreed with centroids
partly by construction (EXP-064, EXP-065). The locator read the topography by nearest node, so
the above-surface count disagreed with an independent surface lookup (EXP-015). A depth pile-up at
3 km was integer-km grid nodes (EXP-146). Equal-misfit solutions differed by about 10 km offshore
(EXP-095). At a sparse onshore site three plausible models gave median depths of -1.0, 8.1 and
16.7 km at the same RMS, and the lesson was scoped to that site instead of applied offshore
(EXP-040).

**Do.**
1. Arms on the same events and recipe:
   - production: the gated model (A4) with checked grids (A5);
   - baseline: the regional network 1D model(s) (D-B157);
   - reference: the incoming catalog's hypocentres (A3).
   Add a local seafloor-referenced 1D column per sub-region where published.
2. Settings that worked in the source project (decision tree A6): a global-search locator with
   origin time removed from the likelihood (NonLinLoc EDT, oct-tree); a constant model error
   (0.2 s there) without a distance-dependent term that pulls events toward short paths
   (D-B069; EXP-016); a conservative topography floor from the best available surface (D-B056,
   D-B068); the locator's minimum phase count equal to the associator's (D-B066; EXP-017); a deep
   pass below the model box with a global model (D-B067); all far stations kept, far-only events
   flagged (D-B012, D-B074).
3. Arrivals given against arrivals used per event (EXP-010).
4. Above-surface: reproduce the locator's own surface interpolation, then
   `seismo depth above-surface` (bilinear) and `seismo depth no-clamp`. If the counts differ, fix
   the input surface, not the events (EXP-015). Also report the share of events pinned at the
   floor (proposed: pass at 1 % or less, hard at 3 %; `literature-priors` protocol S1).
5. Depth histogram at bins finer than the grid spacing; test for spikes on grid nodes (EXP-146).
6. Where no station with an S pick lies within about 1.5 focal depths (CONSTITUTION B5), run
   `seismo locate1d swap-test` on a
   sample: depth spread at equal misfit means model control (EXP-040, EXP-062).
7. First row of the chain scorecard (A8).

**Write.** The located catalog per arm (canonical table with `raw_depth_km`),
`checks/arrival_accounting.csv`, `checks/above_surface.json`, `checks/depth_spikes.csv`,
`checks/swap_test.json`, scorecard rows.

**Stop if.** More than 1 % of arrivals vanish without a recorded reason (EXP-010); any event
above the surface (trace in this order: surface lookup, model-error setting, station elevations
and near-surface velocities; never clamp) (D-B055, D-B056); the production arm is farther from
the references offshore than the network 1D arm by more than its stated uncertainty (EXP-065); a
grid-node spike is present and not explained.

---

## A7. Station terms

**Why.** The term common to an event's S arrivals is nearly the same unknown as its depth
(r = -0.94); SSST passes drifted events 0.2-0.5 km deeper in most regions while held-out
relative fit improved. The schedule was chosen four times, three of them on relative fit,
before an absolute depth test (EXP-024; D-B100, D-B103). Near the OBS, terms moved depth by up
to about 2 km (EXP-025). Negative OBS S terms grew with distance: a path misfit from the model,
parked as a known limit for two weeks (EXP-087; D-B020). Station-corrected grids held thousands
of negative nodes (D-B128). Free iterated terms without a zero-mean constraint kept moving depth
(methods matrix P06, ADLoc terms).

**Do.**
1. Constrain terms to zero mean per network.
2. Per pass: median depth change per sub-region; depths with and without terms; terms regressed
   on distance and depth; the size of the common S term; negative-node count in the corrected
   grids.
3. Score each schedule on relative fit and on absolute depth at reference sites, under a rule
   written before the runs (D-B103).
4. OBS S statics: from near events only, and rebuilt for each model; a model that adds a slow top
   double-counts the delay unless the statics are recomputed (D-B020, D-B155).

**Write.** `checks/station_terms_passes.csv`, `checks/terms_vs_distance.csv`,
`checks/depth_with_without_terms.csv`.

**Stop if.** Depth moves in one direction for two passes in a row, or the absolute score at
reference sites stops improving (proposed; decision tree F); terms trend with distance; depth with
and without terms differs by more than the target accuracy (EXP-025). Then the near-surface
model is wrong: hand to the tomography agent (tree C) instead of adding passes.

---

## A8. Chain-step scorecard; runs that iterate or start from another catalog

**Why.** A per-step table against fixed references, possible from the first relocation, located
most of the offshore deepening at the first 3D location step when it was finally built, in
17 minutes (EXP-042). Before that, each catalog was compared with its parent and with
onshore-dominated network medians (EXP-061), so a shared bias was invisible (EXP-050). An
aggregate offset of about +1 km hid failing segments of +3.8 to +9.6 km (EXP-055). A joint
inversion matched its start catalog only because its velocities absorbed an origin-time error
(EXP-126; D-B161). A start test with a one-sided start bug looked convergent (EXP-130). Beyond
about 20 km from a picked OBS, depth returned to its start (EXP-070).

**Do.**
1. `checks/chain_scorecard.csv` (template): one row per step (incoming catalog, first
   relocation, each model version, each station-term pass, relative relocation) on the same
   events and the same references.
2. References (vet each first; `catalog-validate` skill): event-paired local OBS catalogs; near-station
   S-P depths (within about 5 km of a station; valid only as far as the assumed S delay under it,
   EXP-067); moment-tensor centroids (vetted for default depths and agency bias; one reference
   among several, EXP-060, EXP-066); the network catalog; published depth bounds. Settle each
   reference's datum (EXP-045). Check independence: different stations, pickers and model
   (EXP-043).
3. Stratify: sub-region and segment; nearest-station distance (within 15 km, beyond 30 km);
   quality tier; magnitude. Report median and 90th percentile with the matched population.
4. A model-provenance boundary crossing a region with the same stations on both sides is a natural
   experiment: compare the two sides (EXP-054).
5. Runs that start from another catalog's hypocentres or origin times (D-B161):
   - refit origin times to your picks in your own model first;
   - test a velocity-fixed first set before joint sets;
   - two-sided start test: the same data from starts moved 5 km down and 5 km up; check the
     realised start distribution before reading convergence (EXP-130);
   - reject a joint result with Vp above about 7 km/s within 3 km of the seafloor or Vp/Vs below
     sqrt(2) (EXP-126);
   - flag events whose depth returns to the start as start-controlled (EXP-070).
6. When depths miss the references, run one-change arms (each correction alone) and report each
   effect with block-bootstrap intervals before combining them (EXP-132).

**Write.** `checks/chain_scorecard.csv`, `checks/start_test.csv`, `checks/origin_refit.csv`.

**Stop if.** A step moves any metric away from the references by more than its uncertainty
(EXP-042); a version moves more than 3 km farther from a reference than its parent (proposed,
hard at 6 km; `literature-priors` protocol); a sub-region with many events has no reference
(EXP-061; fewer than 10 reference events means "unvalidated", proposed). Repair the first step
that moves away before building on it.

---

## A9. Relative relocation

**Why.** The relative stage looped through four designs before a test of whether it adds
information (EXP-013). Catalog differential times carry the same pick errors and did not sharpen
any cluster; a whole-catalog run made S fit worse and put 869 events above the surface in a code
without a topography bound (EXP-114, EXP-293). A three-code comparison first started each code from
positions computed with all stations, which rewarded the code that stayed closest to its start
(EXP-117). No code recovered the depth of a synthetic planar swarm from catalog differential
times; one code changed with a 90 m input shift (EXP-110). Self-paired differential times pulled
events 10-31 km (EXP-120). A region-wide rule rested on one cluster (EXP-022).

**Do.**
1. Build waveform cross-correlation differential times first; exclude picks that cannot be
   re-timed and networks missing from the waveform store (methods matrix P03).
2. Remove self-pairs and assert none remain (`seismo stats self-pairs`).
3. Test on clusters before the whole catalog: held-out stations, every start recomputed without
   them; compare against the absolute locator alone.
4. Synthetic swarm of known geometry on the real station geometry, through each candidate code;
   reject codes that change with sub-100 m input shifts (EXP-110).
5. Check phase weights against measured residual ratios (EXP-114).
6. After the run: centroid shift per cluster against the absolute frame, above-surface count,
   held-out fit.

**Write.** `checks/dtcc_summary.csv`, `checks/heldout_test.csv`, `checks/synthetic_swarm.csv`,
`checks/centroid_shift.csv`.

**Stop if.** No held-out gain over the absolute locator (skip the stage); a start used the
held-out stations (the comparison is invalid); any event above the surface; a cluster centroid
moved more than its absolute uncertainty. Relative relocation cannot remove a depth bias shared
by a cluster: never cite it as a depth fix (methods matrix P01, relative codes).

---

## A10. Derived columns and flags

**Why.** Magnitudes were carried over from an earlier catalog's hypocentres until a rule tied them
to each catalog's own (EXP-253). A magnitude station-term inversion had stopped unconverged and
moved one region's magnitudes by -0.68 (EXP-002). Amplitudes were measured on hydrophones and
channels without responses (EXP-001, EXP-275). Blasts and an analog test pulse entered completeness
and clustering until flagged (EXP-039). Float formats rounded coordinates and event ids
(EXP-196). A boolean cast turned missing values into True (EXP-254). Tiers and formal errors come
from the same model as the depths (EXP-038).

**Do.**
1. Magnitudes (characterization agent): recompute on this catalog's hypocentres and record the
   hypocentre version in the magnitude table; assert convergence of every iterative solve;
   channel list per station with a response valid at each pick time.
2. Event-type flags: known explosions and quarry blasts, instrument test pulses.
3. Depth flags: far-only; floor-limited; start-controlled (A8); model-controlled
   (`seismo depth model-controlled`: no station within about 1.5 focal depths); jackknife-unstable
   (`seismo locate1d jackknife`; unstable if the depth moves more than max(2 km, 2 sigma_z)
   without the nearest station, proposed D-B139). The jackknife cannot see an offset shared by
   all stations, so a stable flag is not a depth-accuracy claim (decision tree B4).
4. Keep every event; add tier and flag columns and let analyses filter (EXP-012).
5. Write the catalog, read it back and compare ids and coordinates with the values in memory
   (EXP-196); count NaN before any boolean cast (EXP-254).

**Write.** The canonical catalog with flag columns (DESIGN.md 3.4), `checks/flags_summary.csv`,
`checks/readback.json`.

**Stop if.** A flag moved or dropped an event; the magnitude table's hypocentre version differs
from the catalog's; a solver did not converge; the read-back differs.

---

## A11. Bundle and hand off

**Why.** Pinned inputs and md5s let a version be rebuilt byte for byte (EXP-292). A lineage table
with counts after each step explained later differences (EXP-195). Pick sets and catalogs with
near-identical version labels confused notes and prompts (EXP-209). Upstream fixes left
downstream products stale until the PI noticed (EXP-256). Four versions that failed their
acceptance target were registered and built upon; one later failed offshore by 17 km on a check
that was not in its acceptance (EXP-058, EXP-041).

**Do.**
1. Bundle: catalog, the picks it was located with, surface, model and grid hashes, the recipe,
   the scorecard and the build checks.
2. md5 of every input and output; rebuild once from the bundle and compare.
3. Lineage row: inputs, filters and the count after each step.
4. Name: check that the label is not used by a pick set, a model or another catalog.
5. `seismo provenance manifest` (finish), `seismo provenance downstream <superseded input>` for
   every input that was replaced, `seismo provenance licence-scan` before anything enters git,
   `seismo battery run <run_dir> --config <region.yaml>`.
6. Status `candidate`. Hand to `catalog-validate` (tree B: physics, code, origin, start,
   references, chain, skeptic) and to `depth-reliability`. A verifier that runs a new test reviews it; builders do
   not certify their own work (EXP-238, EXP-244).

**Write.** The bundle, `lineage.csv` row, `manifest.json`, `checks.json`, the filled
`build_checks.csv`, and the hand-off note: what passed, what failed, what is flagged, open items
in the defect register.

**Stop if.** The rebuild md5 differs; the name collides; any blocking gate failed (the version
stays a candidate; no registration, upload, figure or downstream build without a PI decision)
(EXP-058).

---

## F. Stop and escalate (loop-breaker)

Run these checks before every run and at every step.

| trigger | what to do | evidence |
|---|---|---|
| Same experiment already in the record, nothing material changed | do not rerun; state the new discriminating prediction or escalate | EXP-123; AP-10 |
| Two reruns did not change the decision (proposed limit) | stop; take the record to the PI | AP-10 |
| Second PI doubt about the same quantity | stop building; compare that quantity with published studies and independent catalogs per sub-region; trace the cause | EXP-047; AP-19 |
| Third amendment of one decision | write the shared-cause hypothesis and test it first | EXP-098 |
| Several variants miss one reference by about the same amount | look for the shared component (forward code, corrections, start model, the reference itself); arms that share code are not independent confirmations | EXP-066, EXP-129 |
| Three or more sub-regions fail one check in the same direction | stop regional patches; trace the shared inputs | EXP-046; AP-06 |
| A benchmark missed in three versions; a fix that improves one benchmark and worsens another | stop tuning to it; ask whether the metric can see the larger error; escalate with both numbers | EXP-052, EXP-113; AP-11 |
| A failed blocking gate, an impossible value (above the surface, below the brittle limit, negative node), or a workaround whose constraint changed | escalate at once | EXP-211, EXP-212, EXP-116 |
| Large compute (more than about one core-day) before the product passed external checks | run the cheapest decisive check first | EXP-092; AP-17 |
| A root cause named before a fix-and-rescore test | keep it a candidate; list at least four candidates with the signature each predicts by station distance and magnitude; fix and score each on the population that carries the bias | EXP-267, EXP-064, EXP-073; AP-13 |
| A signal seen again (for example depth growing with nearest-station distance) | it is not a new finding; treat it as a stop | EXP-044 |

Escalation note (one page): one question; the options with evidence and cost of each; a
recommendation that names the external checks behind it; irreversible choices marked; the ledger
or record entry it creates. In the source project about 92 % of the PI's multiple-choice answers
took the recommended option, so a weak recommendation decides the outcome (EXP-233, EXP-260).
Agents propose; only the PI adopts decisions (EXP-223).

## What this tree closed (do not reopen without new evidence)

| closed branch | why | instead | evidence |
|---|---|---|---|
| Per-station corrections for a forward-code error | hid a distance-dependent error; went stale when the model changed | fix the code, rebuild every correction | EXP-084 |
| Station-term recipes chosen on relative fit | blind to a common depth shift | relative fit plus absolute depth, rule written first | EXP-024, EXP-250 |
| Relative relocation on catalog differential times | no sharpening | cross-correlation times first | EXP-114 |
| Frame transfer of an older catalog's geometry | not a relocation; no travel times recomputed | relocate | EXP-014 |
| Replacing an upstream catalog on one invariant | old and new depths were never scored offshore | score both on external references | EXP-036 |
| Register now, fix in the next version | failed catalogs were built upon | blocking gates with a PI exception | EXP-058 |
| Regional patches after a literature flag | left the shared cause for days | shared-cause search | EXP-046 |
