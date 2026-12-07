# Framing a question that a catalog can test

A good catalog question names an observable the catalog measures reliably, a prediction that differs between the
competing hypotheses, enough independent units to tell them apart, and a reference or null that is not built from the
same data. Most failed interpretations in the Cascadia work broke the first condition: they needed absolute offshore
depths that the catalog did not have (EXP-142, EXP-157).

## 1. Checklist for a question (fill in `scoping.md` before any statistic)

| item | what to write | stop if |
|---|---|---|
| observable | the catalog quantity (swarm share, rate, b, D90, migration speed, ...) and its inputs (epicentre, time, depth, magnitude, velocity) | it needs an input whose gate has not passed (E3) |
| hypotheses | at least two, each with a prediction the other does not make | the predictions do not differ on the observable |
| unit of analysis | events, sequences, families, segments, spatial blocks | fewer than about 10 independent units for a confirmatory test (RULES template, section 5) |
| scale | target feature size against location error and model resolution at that place | the feature is smaller than the error or the resolved cell (EXP-153, EXP-148) |
| counts | events per unit, tier and deployment period above Mc | power below the target at the real counts (section 3) |
| reachability | can each hypothesis reach SUPPORTS with these counts? | a verdict branch is unreachable (EXP-179, EXP-170) |
| reference or null | independent catalog, published constraint, shuffled catalog, null truth | the only reference shares the model, stations or labels (circularity.md) |
| origin | where the hypothesis came from; which numbers were seen | numbers seen: the test is "known before registration", not confirmatory (EXP-162) |
| novelty | closest prior results, with resolved DOIs | the answer is published (EXP-170, EXP-190) |
| depth flip | for depth-relative discriminants, the depth error that flips the verdict | it is below the validated depth error (EXP-173) |

## 2. Prefer depth-free observables when depths are not validated

Statistics built on epicentres and times survived every catalog change in Cascadia; depth-based ones did not
(EXP-161, EXP-142). Lead with them, and keep depth as a supporting result in validated subsets (D-B121).

Depth-free or depth-light diagnostics, with their status in this project (methods matrix, problems P08-P11):

| diagnostic | inputs | status here | notes |
|---|---|---|---|
| nearest-neighbour clustering with epicentral distance (Zaliapin & Ben-Zion 2013, doi:10.1002/jgrb.50179) | epicentre, time, magnitude | suited | needs a shuffled-catalog control before a bimodality claim (EXP-147); depends on the ML scale, Mc and blast removal |
| the same with hypocentral distance | adds depth | partly | carries the depth bias into the links |
| swarm share per segment | epicentre, time, magnitude | suited (survived every version) | the split repeats a published classification (Zaliapin & Ben-Zion 2016, doi:10.1093/gji/ggw300; EXP-161) |
| forced fraction from a non-stationary ETAS (Kumazawa & Ogata 2013, doi:10.1002/2013JB010259) | time, magnitude, epicentre | partly: synthetic power study only | the background-rate statistic had no power and was dropped before real data (EXP-176) |
| foreshock excess over ETAS simulations (McGuire et al. 2005 design, doi:10.1038/nature03377) | time, magnitude, epicentre | partly: synthetic power only | power 0.51 at 20 % forcing in the S1 design (methods matrix P09) |
| magnitude-time structure (Bath difference; Bath 1965, doi:10.1016/0040-1951(65)90003-X) | time, magnitude | partly: synthetic power only | magnitude scale must be stable within the segment |
| effective stress drop of sequences (Fischer & Hainzl 2017, doi:10.1785/0120170035) | magnitude, cluster volume | partly: synthetic power only | the volume needs relative locations; fix the magnitude-to-moment conversion in the rules (D-B123) |
| swarm migration permutation test | epicentre, time | partly | only from relative relocations; 3 of 47 resolvable swarms migrate in v6.1, an earlier migration was an artefact (EXP-137, EXP-141) |
| rate change or precursor | time, magnitude | failed once | overlay station operation and Mc per period first (EXP-138) |
| b per segment | magnitude | partly | descriptive unless the per-region ML-Mw check passed (D-B041, D-B124; EXP-144) |
| fault planes from seismicity | hypocentres | partly | report a surface only if it survives reruns, an 80 % subsample and perturbation by event errors; 42 of 130 non-strand surfaces did (EXP-140) |

Full method verdicts: the plugin's methods matrix (skill `method-selection`).

## 3. Power from counts (minutes, before any statistic)

These are minimum-detectable-effect bounds from counts only. They are allowed before registration because they use no
test statistic (skill `preregister`, step 3). The calibrated study comes in E6.

- **Proportions** (for example the share of swarm-like sequences). Units are sequences or clusters, not events.
  Per group, n is about (z_a/2 + z_b)^2 [p1(1 - p1) + p2(1 - p2)] / (p1 - p2)^2. With a two-sided 5 % test and 80 %
  power, (1.96 + 0.84)^2 = 7.84; telling 20 % from 2 % needs about 44 sequences per group.
- **b-values.** The maximum-likelihood b has a standard error of about b / sqrt(N) for N events above Mc; report the
  Shi & Bolt (1982, doi:10.1785/BSSA0720051677) error. To detect a difference of 0.1 between two segments at b near 1
  with 80 % power, each segment needs about 2 x 7.84 x (1 / 0.1)^2, roughly 1,600 events above a common Mc. This is
  why b per segment stayed descriptive here (D-B124).
- **Correlations across segments.** With n segments, a Pearson r must exceed the critical value for n - 2 degrees of
  freedom: about 0.71 for 8 segments at 5 %. A strong-looking correlation over a handful of segments can have a block
  interval that crosses zero (EXP-162).
- **Clustered data.** Events in one sequence are not independent. Use sequences, families or spatial blocks as units,
  and report the effective number of blocks (`seismo stats block-n`; rule C2). A rules file marks a test inconclusive
  when fewer than 10 blocks remain.
- **Best achievable effect.** Compute the statistic under the most favourable assignment of the labels you will
  test. If even that cannot reach the PASS threshold, the test cannot pass: do not run it (EXP-170).
- **Depth flip.** For a discriminant such as "above or below the slab interface", shift all depths by a grid of
  offsets (`interpret_tools.py depth-sensitivity --shifts`) and find the smallest shift that changes the verdict.
  Compare it with the validated depth error of that sub-region. If it is smaller, do not run the test (EXP-173).

## 4. NO-GO and reframing: what the scoping step caught

| study | what scoping found | outcome | id |
|---|---|---|---|
| plate ends (two young plates compared) | none of the 232 interior events had a reliable depth | NO-GO as posed | EXP-171 |
| ridge styles (three ridge segments) | only one segment well covered | moved to external catalogs; found a catalog error on the way | EXP-172 |
| a fault-end cluster | post-hoc coincidence; a 3 km depth error flips the verdict | paused with a staged plan | EXP-173 |
| Blanco bends | PASS unreachable by design; the idea was published | inconclusive; should not have run | EXP-170 |
| tidal stress meter | power estimate per region only | dropped without a test | EXP-152 |
| in-situ Vp/Vs for fluids | 27 usable families | not testable; tried three times without a pilot | EXP-143 |
| cascade against driven (two hypotheses) | the cascade side cannot be supported at the real sizes | one-sided: report "not rejected" | EXP-179 |

Lesson: a coverage inventory and a power estimate find untestable hypotheses cheaply; some were found only after
registration (EXP-166).

## 5. Reframing rules

- Change the claim, not the threshold (Tree E7).
- Frame structure claims at the scale the model resolves: 40 km cells cannot speak to fault-zone properties
  (EXP-153).
- Plan relative relocation from cross-correlation times before any migration, diffusion or rupture-plane claim
  (EXP-141, EXP-139).
- Before a rate-change or precursor claim on a temporary network, overlay station operation and Mc per period
  (EXP-138); report each segment's observation window and the share of events from its busiest year (EXP-182).
- Propose framings only when their lead claim is depth-free or rests on validated depths (EXP-203). When proposing
  directions to the PI, attach a quick power estimate and the main confound of each (EXP-152).
- Heavy follow-on science (stress drops, triggering, time-lapse Vp/Vs) waits for catalog acceptance, with a go gate
  per stage (EXP-183).
