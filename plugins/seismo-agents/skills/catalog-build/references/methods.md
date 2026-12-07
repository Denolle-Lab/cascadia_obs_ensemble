# Catalog build: method pointers

Short pointers for choosing a method at each build step. The verdicts come from the source
project's methods matrix (public-safe version) and hold for its setting: sparse ocean-bottom
stations offshore, dense land networks, 2010-2016 data, a 3D model assembled from community and
published columns. They are not verdicts on a code in general. For the full matrix, the reasons
and the evidence, use the `method-selection` skill (`knowledge/methods_matrix.md`).

- **suited**: tested there on this problem and passed the strongest check available.
- **partly**: works under stated conditions, or for part of the problem.
- **unsuited**: tested there and failed, or cannot do the job by design.
- **untested**: not run there (surveyed or proposed only). Untested is not a recommendation.

Licences limit reuse, not suitability. Record every code's licence and version in the manifest
(CONSTITUTION D2, D5). Bring-your-own codes (tomoDD, HypoDD) never enter git, bundles or logs.

## The one rule that decides most choices

Offshore, where no station with an S pick lies within about 1.5 focal depths (CONSTITUTION B5), **the velocity model
decides depth, not the locator**. Three locators in one model agreed on depth in paired medians;
changing the model moved depths by kilometres (EXP-131). So for absolute depth the method choice
is mostly a choice of model and of checks. Separate code from model: hold the model fixed and swap
codes, then hold the code fixed and swap models. If codes agree, work on the model.

## Picking and pick timing (step A2)

| method | verdict | conditions and notes | ledger |
|---|---|---|---|
| Ensemble deep-learning picker (several EQTransformer weights with semblance) | partly | High land recall; seafloor P recall was low in a dry run; whole-day reads drift; one picker version left its probability column empty. | EXP-019, EXP-199 |
| Adding an OBS-trained model to the ensemble | untested | Changed about a quarter of existing picks in a dry run; its training set held a target network, so that network cannot evaluate it. | EXP-004 |
| A second OBS picker as a check | untested as a source; useful as a check | Low overlap and a common 0.1 s offset with the production picker. Compare before trusting either. | EXP-032 |
| Pick-timing toolkit: short-window reads, clock-epoch detection, co-located slope test | suited | Separates day-merge drift from clock error by signature; needs a GPS-timed neighbour for the slope test. | EXP-019, EXP-023 |
| Null-fraction and row-count audits of pick tables | suited | Minutes; found the largest silent losses. | EXP-026, EXP-199 |

## Association (step A3)

| method | verdict | conditions and notes | ledger |
|---|---|---|---|
| GENIE graph-neural-network associator (McBrearty & Beroza 2023) | partly | Scales to tens of millions of picks. Wide use is not validation: no false-association audit or second associator was run there. Association-stage locations need their own free-surface check and a relocation before their depths are used (step A3). | none (methods matrix P12) |
| REAL, PyOcto, GaMMA | untested | Used by published local catalogs that served as references. | none |
| Association checks: merge reconciliation, large-event match, picks after origin and on a consistent date, far-pick screen | suited | Minutes; found missing picks, missing large events, a date error and a far-phase mis-association. | EXP-026, EXP-037 |

## Forward travel times (step A5)

| method | verdict | conditions and notes | ledger |
|---|---|---|---|
| NonLinLoc Grid2Time with cell-centred slowness and refinement extrapolation | suited | After fixes: earlier grids were 1.5-2 % slow; extrapolation gave negative times next to stations until a fine near-station grid was added. Assert non-negative times in every writer. | EXP-080, EXP-116 |
| Node values averaged in slowness over each depth cell | suited (one check) | Removes the thin-layer sampling error that recurred in four tools. | EXP-094 |
| Point-valued nodes for thin slow layers | unsuited | S times seconds too long at many OBS. | EXP-094 |
| tomoDD ray tracer with the upstream 10 km segment floor | unsuited | Times too slow in slow-top models; every test that used the same tracer was blind to it. | EXP-081 |
| tomoDD ray tracer with a 1 km floor | partly | Converged against exact 1D within about 0.02 s (P) and 0.05 s (S); about five times slower; very shallow sources near the seafloor can still be off. The floor is an implicit integer. | EXP-081, EXP-283 |
| TomoATT eikonal forward as an independent check | suited | Found the tracer error in one night. Its own S times are about 0.1 s slow at 0.5 km spacing, so it detects errors larger than that. | EXP-128 |
| TauP or exact 1D times | suited | Exact for 1D columns. Run it in columns with the production model's thin layers, binned by distance; a smooth-model check passed a faulty tracer. | EXP-081 |
| pykonal | untested | Was available as a second forward check two weeks before one was run. | none |

## Absolute location (step A6)

| method | verdict | conditions and notes | ledger |
|---|---|---|---|
| NonLinLoc (EDT likelihood, oct-tree search) in a 3D model, with static terms | partly | Right locator (global search, no start needed, PDF, surface floor). Offshore depth follows the model wherever no station is closer than the focal depth. | EXP-011, EXP-131 |
| NonLinLoc in published seafloor-referenced local 1D columns, with station terms | partly; best found | Depths agree with local catalogs near the OBS; beyond about 20 km from a picked OBS events still sat deeper; with no picked OBS within about 25 km the model alone sets depth. | EXP-070, EXP-054 |
| Regional network 1D models as a baseline arm | partly | Best offshore on centroid depth; failed onshore and at a local ridge site; agrees with centroids partly by construction. A baseline, not a product. | EXP-065, EXP-064 |
| ADLoc (RANSAC and Huber, eikonal tables) | partly | Reproduces NonLinLoc in the same model in minutes; no seafloor bound (ridge events in the water); free station-term loop keeps moving depth; no licence file in the repository at the tested commit. | EXP-131 |
| Grid search on TomoATT travel-time fields | partly | Confirms the model rather than the depth; no uncertainty. | EXP-131 |
| tomoDD relocation or joint inversion for absolute depth | unsuited | Depth held by the start beyond about 20 km from a picked OBS; tracer error until fixed. | EXP-070, EXP-081 |
| Relative codes (GrowClust3D, HypoDD, NLL coherence) for absolute depth | unsuited | They keep or inherit the absolute frame; no code recovered a synthetic swarm's depth. | EXP-110 |
| Bayesian minimum 1D with hierarchical station terms; VELEST minimum 1D | untested | The method family of the published reference catalogs; proposed as the next test where local 1D models are lacking. | none |
| Several plausible models at sparse sites (depth spread at equal RMS) | suited as a check | Where the spread exceeds the target accuracy, report depth as unconstrained. | EXP-040 |

Settings that worked with NonLinLoc (decision tree A6): EDT with a constant model error (0.2 s
there) and no distance-dependent term; a conservative topography floor on the best surface; the
locator's minimum phase count equal to the associator's; a deep pass below the model box with a
global model; far stations kept and far-only events flagged.

## Station terms (step A7)

| method | verdict | conditions and notes | ledger |
|---|---|---|---|
| Static P and S terms per station | partly | Absorb near-station structure but trade off with depth (up to about 2 km near the OBS) and hide model error. Constrain to zero mean; report depths with and without. | EXP-025 |
| Source-specific station terms (NLL-SSST) | partly | Good for relative fit; the common S term is nearly the depth unknown, so passes drift events deeper; station-corrected grids held negative nodes. | EXP-024 |
| OBS S statics from near events only, rebuilt for each model | partly | A workaround: leaves the distance-dependent misfit that the model should fix; double-counts a slow top unless recomputed. | EXP-087, EXP-127 |
| Per-station corrections for a forward-code error | unsuited | Hid a distance-dependent error; went stale when the model changed. | EXP-084 |
| Free iterated terms without a zero-mean constraint | unsuited | Depths kept moving; terms followed distance. | none (methods matrix P06) |
| Sediment delays from Ps-P conversions under each OBS; published OBS delays as statics | untested | Proposed to make S-P absolute and break the term-depth trade-off. | none |

## Relative relocation (step A9)

| method | verdict | conditions and notes | ledger |
|---|---|---|---|
| Waveform cross-correlation differential times | suited (required) | Made a fair relocation test possible; exclude picks that cannot be re-timed. | EXP-114 |
| NLL-SSST followed by NLL coherence (Lomax & Savvaidis 2022) | suited for relative fit | Smallest held-out tails on a fair four-set test; neutral or harmful in some regions; cannot see a shift shared by a cluster. Pair with an absolute depth score. | EXP-117, EXP-022 |
| tomoDD relocation-only | partly | Sharp cores in dense, well-linked clusters; large tails where sparse; bootstrap spreads 2-11 times below the true error; no surface bound until tomoDD was adapted; tracer error until fixed. | EXP-110, EXP-293 |
| GrowClust3D | partly | Worse from good starts and unstable to a 90 m input shift on catalog differential times; never rerun fairly on cross-correlation times, so not closed. | EXP-110, EXP-117 |
| HypoDD; GraphDD | untested | HypoDD installed, never run; GraphDD needs the full associator environment. | none |
| Double difference on catalog differential times (any code tried) | unsuited | Did not sharpen clusters: catalog times carry the same pick errors. | EXP-114 |
| Frame transfer (a smoothed shift of an older catalog's geometry) | unsuited | Not a relocation; no travel times recomputed. | EXP-014 |
| Held-out station cross-validation on CC times | suited for relative choices | Valid only if every start is recomputed without the held-out stations; blind to absolute depth. | EXP-117, EXP-250 |
| Synthetic planar swarms of known geometry | suited | Cheap test before choosing a code; showed no code recovers swarm depth from catalog times. | EXP-110 |

## Checks: which see the error and which mislead

| check | sees | cannot see | ledger |
|---|---|---|---|
| Event-paired literature depth comparison per segment | absolute bias against independent studies | nothing, if datum, segment and distance are split | EXP-049, EXP-055 |
| Chain-step scorecard on fixed references | the step that moves away | errors shared by every reference | EXP-042 |
| Near-only against far-only scans; model swap at equal misfit | model control of depth | an error common to near and far paths | EXP-062 |
| Two-sided start test | depths kept from the start | absolute bias of the model; applies to iterative locators only | EXP-130, EXP-070 |
| Near-station S-P depth | depth without the clock, within about 5 km of a station | a wrong S delay under the station | EXP-067 |
| Moment-tensor centroid score | large offshore bias of large events | small near-station events; default depths and agency bias | EXP-060, EXP-066 |
| Station jackknife | depths resting on one station | an offset shared by all stations | EXP-063 |
| Above-surface count | too-shallow computation bugs | events too deep (one-sided) | EXP-211 |
| RMS or misfit | gross outliers | depth trade-offs with sparse stations | EXP-095 |
| Quality tiers and formal errors | data geometry | model bias | EXP-038 |
| Held-out CC cross-validation | relative precision | a shift common to a cluster | EXP-250 |
| Comparison with the parent version | change | whether either version is right | EXP-061 |
| Catalog-wide network medians | onshore accuracy | offshore error | EXP-061 |
| Agreement of locators in one model; agreement of arms that share a component | code bugs; errors outside the shared part | model error; error in the shared part | EXP-131, EXP-129 |
| Synthetics made with the same forward code | noise and regularisation | forward-code and model-family errors | EXP-091 |
