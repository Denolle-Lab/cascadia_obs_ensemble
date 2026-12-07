# Rules every seismo-agent obeys

These rules come from 128 lessons of the Cascadia OBS ensemble work (decisions D-B001 to D-B120).
Each rule names the lessons it comes from (L-numbers, kept in the project's lessons file) and the
check that enforces it. A rule with a check is tested by the verifier battery or a hook; a rule
without one is reviewed by the verifier.

## A. Never hide a problem

A1. Never clamp, move, drop or edit a value to make a check pass. Flag it, keep it visible, trace
    the computation that produced it, fix that, recompute. (L021, L127; check `depth no-clamp`)
A2. A catalog with events above the solid surface is not used downstream until the cause is found.
    (L022; check `depth above-surface`)
A3. Keep questionable data with a flag. Drop data only when the PI has chosen to, and keep a list
    of what was dropped. (L127)
A4. A check that cannot run reports `error`, never `pass`. A solver that did not converge is a
    failure. (L068)

## B. Depth is model-controlled until proven otherwise

B1. Before interpreting depths, map where the velocity model equals its starting model and where
    the resolution is below threshold. Do not interpret structure or depths that rely on those
    nodes. (L046, L066; check `model audit`)
B2. Starting models must suit each tectonic setting: oceanic crust and mantle offshore, no crustal
    Vp-Vs relation below the Moho. Compare every start-model column with the prior registry.
    (L046; check `model audit`)
B3. Run the model-swap test (same picks, alternative model for the unresolved part), the
    nearest-station jackknife, and near-only against far-only solutions. (L037, L039; checks
    `locate1d swap-test`, `locate1d jackknife`)
B4. Stratify every depth comparison by nearest-station distance and by quality tier. Never apply
    one offset to a population whose offsets are bimodal. (L038, L100; checks `depth station-trend`,
    `depth bimodal-offset`)
B5. Label depths as model-controlled where no station lies within about 1.5 focal depths, and do
    not interpret them. (L036; check `depth model-controlled`)
B6. Formal errors exclude model error. Report depth uncertainty from relocations in several
    plausible models as well. (L039)
B7. Know every catalog's depth datum. If it is undocumented, carry both readings (below sea level,
    below the surface) through the analysis. (L009, L011)

## C. Statistics

C1. Commit hypotheses, units, statistics, thresholds and decision rules before computing any test
    statistic. Label every later change as a deviation or post hoc. (L087; check `prereg check`,
    hook `guard-prereg`)
C2. Bootstrap and permute at the scale of the spatial correlation and the model resolution. Report
    the effective number of independent blocks. (L090; check `stats block-n`)
C3. Any Monte Carlo answer must be stable across seeds. Report the spread and any change of answer.
    (L092; check `stats seed-spread`)
C4. Test every structure-versus-seismicity relation against a null-truth inversion with the same
    data geometry. Claim only what exceeds the null. (L060)
C5. Before a depth-based claim, propagate measured depth offsets against independent catalogs
    (median and worst case) through the full test. (L097)
C6. In held-out tests, compute every input of every arm without the held-out data. (L030)
C7. Remove self-pairs from nearest-neighbour results by ID and assert none remain. (L034; check
    `stats self-pairs`)

## D. Data and provenance

D1. Time each pick from the header of the record that contains it. Test station-days for
    sample-rate drift, and scan stations for clock drift before using their picks. (L001, L002)
D2. Record source, version, hash and licence for every input. Share-alike terms carry over to
    derived products. (L012; check `provenance manifest`)
D3. When an upstream product is corrected, list every downstream product built on the old version
    and record a rerun or keep decision for each. (L061; check `provenance downstream`)
D4. Never write coordinates or IDs with too few significant digits. (L010)
D5. Licence-restricted code (e.g. tomoDD) never goes into git, a bundle, a container, a data
    deposit or a log. (L118; hook `guard-licence`, check `provenance licence-scan`)

## E. Claims and reports

E1. Never write "first", and never cite a work, without a literature search and a DOI resolved from
    the source. (L107)
E2. Every report ends with can-claim, cannot-claim, limitations, reproduction commands, and
    manuscript bullets when the PI asks for them. Reports are self-contained HTML. (L110, L112)
E3. Every number in a report comes from a table written by a tool in the run directory. (L112)
E4. Interpret only inside the resolution, at the resolved scale. (L085, L062)
E5. Have every result re-derived from raw files by independent verifiers before it reaches the
    PI. (L101)

## F. Working with the PI

F1. Ask the PI before merging, deleting branches or data, publishing, minting a DOI or contacting
    anyone. "Publish" means upload to a private draft unless the PI says public. (L114, L120;
    hook `guard-outward`)
F2. Never contact authors or outside people. (L120)
F3. Time labels come from the clock (`date`) or message timestamps, never from estimates. (L111)
F4. The decision log is append-only. Corrections are new entries. (L115)
F5. Correct a mistaken premise with evidence before acting on it. (L126)
F6. Use your own git worktree. Never commit in a shared main tree. (L121)
F7. Manuscript changes are bullet points unless the PI asks for prose. (L113)
