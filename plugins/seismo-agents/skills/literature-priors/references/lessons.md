# Lessons behind the rules (Cascadia, 2026)

The rules of this skill come from the public experiment ledger of the Cascadia OBS ensemble work
(306 entries, EXP-001 to EXP-306, built 2026-12-07; shipped as `knowledge/ledger_public.jsonl`,
searched with the `experiment-ledger` skill) and its anti-patterns (AP-01 to AP-19,
`knowledge/anti_patterns.md`). This file keeps the lessons the skill cites, so it reads on its own.

## What happened

- Machine-learning picks on onshore and ocean-bottom stations (2010-2016) were associated into a
  catalog and relocated in 3D velocity models: a first 3D NonLinLoc relocation, then catalogs
  v5.0 to v6.1 located in tomography models v0.3.1 to v0.4.2.
- Offshore depths drifted deep. The moment-tensor centroid offset reached +17 km in v6.1, and
  seaward of Nootka the catalog sat 33 km too deep. Most of the deepening came at the first
  3D relocation; it grew further with the tomography models (EXP-011, EXP-041).
- The papers that would have caught it were in the bibliography for months as citations only;
  their numbers were first used for depths on 11-24 and for the velocity model on 12-06
  (EXP-184). The literature comparison of 11-24 found the offshore depths far too deep but never
  became a gate (EXP-049). Acceptance looked only where a local catalog could be paired (Axial,
  Mount St Helens, Blanco) (EXP-041, EXP-187).
- Contributors were found late, and they differ by sub-region: an offshore start model from a
  continental conversion with no oceanic mantle under the Gorda and Juan de Fuca plates, and a
  fast top at Nootka and Explorer (D-B119, D-B122, D-B159; EXP-076, EXP-062). A 10 km segment
  floor in the tomoDD ray tracer, caught by an independent forward code, biased the tomoDD runs,
  not the NonLinLoc catalogs (D-B162; EXP-081, EXP-128). The ~14 km moment-tensor offset of the 3D
  NonLinLoc catalogs remains unexplained (EXP-064, EXP-066, EXP-073; AP-13).
- A four-hour full-text review on 12-06 settled what two weeks of tomography on the unchecked
  model had not (EXP-194). The PI's diagnosis: common sense was lost because the work stopped
  being cross-validated against full-text publications.

## Replay: would this gate have stopped the drift?

Run on 2026-12-07 with the shipped Cascadia tables, read-only on the project data.

- **Model gate, v0.4.2** (the inversion grid in NetCDF; the locator's 1 km grids would need a
  conversion first). STOP at the Gorda plate (no Vp of 7.5 km/s above 20 km below the seafloor at
  42.0N 127.1W, rule S2; at 41.0N a Moho proxy of 18.3 km and 7.28 km/s at 10 km, both marginal
  slow, rule S3), at the Juan de Fuca plate (Moho proxy 11.9 km, 7.33 km/s at 10 km, S3) and at
  Explorer (vertical P 1.51 s and S 2.76 s, both marginal fast, S3). Nootka gave one marginal
  (S time fast). Axial, Endeavour, Blanco and the Oregon shelf passed or had one marginal value.
  These are contributors later found by hand (D-B119, D-B122, D-B159); they do not explain every
  offshore offset (EXP-064).
- **Catalog gate, v6.1** (registered 11-27, D-B085). STOP at Endeavour against a published
  1.0-1.9 km below the seafloor: the median is 27.1 km when events are selected by the Endeavour
  epicentre box (62 % deeper than 4 km) and 11.8 km when selected by the catalog's region label,
  set from the input epicentre (55.1 %; the retrospective scorecard, EXP-074). Both fail; state the
  selection rule with the number. Also STOP at seaward Explorer (median 43.9 km against 8.5 km;
  90 % deeper than 22 km below sea level), the Endeavour axis (D90 52.0 km) and Blanco (21 % deeper
  than 16 km in this selection, 23.2 % in the retrospective scorecard, against 5 %; 14 % even for
  events with a station within 15 km). The Gorda Ridge axis D90 of 31.8 km is beyond the published
  Gorda plate seismogenic limit (CP-GO-1); the 6 km ridge bound does not transfer to Gorda Ridge,
  which has no imaged magma lens (P-PHYS-02 is EXPLAIN only there). Axial
  passed (median 1.86 km) with its tier A-B share marginal (73 % within 2 km against 85 %).
  Matched-event checks wait for the reference data releases to be paired.
- The 43.9 km Explorer median equals the scorecard value of EXP-074, computed independently.

## Ledger entries cited by this skill

| id | outcome (loops) | conf. | what happened | lesson |
|---|---|---|---|---|
| EXP-011 | failed | high | Track A (the first 3D NonLinLoc relocation) made most of the offshore deepening; acceptance looked offshore nowhere | The location step, not the tomography, made most of the offshore deepening; the ANSS check saw it and it was read as 'poorly constrained'. |
| EXP-036 | failed | high | A collaborator catalog's depths were replaced on the above-surface invariant alone (D-B057), without scoring old and new offshore | An above-surface share describes the shallow tail of a catalog, not its bulk; replace depths only after the new set beats the old one on external references. |
| EXP-041 | failed | high | Acceptance of v6.0/v6.1 used internal checks and near-station sites only (above-surface, Axial, Hirao, Lange); MT +17.1 km and Nootka seaward +33.4 km were not in it | A catalog can pass every gate and sit 17 km too deep offshore if no gate looks offshore. |
| EXP-045 | looped (2) | high | Benchmark datum ambiguity confounded decisions (Lange, the collaborator's catalog, Hypoinverse station datum) | Offshore, a depth without a datum is unusable: water depth is 2-3 km. |
| EXP-046 | looped (4) | medium | Response to the 11-24 literature flags: four regional patches and depth flags instead of a search for the shared cause | When an external check fails the same way in several regions, look for a shared upstream cause before regional patches. |
| EXP-047 | looped (9) | medium | Offshore depths: the PI doubted the depths about nine times between 11-23 and 12-07, about six of them before the 11-30 root-cause step | When the PI doubts the same quantity more than once, treat it as a stop signal for a root-cause hunt against external evidence, not as a prompt for another local patch. |
| EXP-048 | failed | high | An agent explained 20-30 km Gorda depths as mantle earthquakes instead of questioning them | If a result needs unusual physics to be true, suspect the computation first. |
| EXP-049 | partly | high | 11-24 region-by-region literature depth comparison found offshore depths far too deep; it never became an acceptance gate | A literature comparison that is not turned into gates fades within days, and the label 'unconstrained' hid a systematic model bias. |
| EXP-054 | worked | high | Blanco east vs west of 128.6 W isolated the start model as the cause (same OBS, picks and code) | A step in depth error at a boundary of the start model's sources, with the same stations on both sides, points to the model. |
| EXP-055 | failed | medium | Aggregate pairing hid segment failures at Blanco | An aggregate offset within tolerance can hide a 10-15 km bias in one segment. |
| EXP-056 | unresolved | medium | The Gorda depth prior is genuinely weak | Where priors are weak, the gate must say so. |
| EXP-057 | abandoned | high | The Explorer sediment hypothesis of 11-24 was never tested | A plausible hypothesis in a report is worthless until someone runs its test. |
| EXP-062 | worked | high | Root cause found 11-30 (D-B119): impossible ridge-axis depths treated as a computation error; near-only vs far-only scans and a mantle swap showed the unresolved start model has no oceanic Moho | When near and far picks prefer different depths, the model along the long paths is wrong. |
| EXP-065 | partly | high | Network 1D baseline arm (PI request, 12-05): beat every 3D arm on offshore MT depth, failed Axial and onshore, and agreed with centroids partly by construction | A complex 3D product that is far worse offshore than the network 1D locations is wrong somewhere. |
| EXP-066 | failed (2) | high | v6.2 column arms selected on MT centroids: no 3D column beat v0.4.2 in two scoring stages; full relocation held | Changing offshore columns did not close the gap to independent depths, which pointed to an error outside the column choice. |
| EXP-072 | unresolved | high | Our pick set lacked the stations that published studies relied on | If the reference study used stations you lack, your depths there are model depths. |
| EXP-074 | worked | high | Priors scorecard of catalog versions (this audit) | The drift from the collaborator's catalog to v6.1 is visible in one table, which was never computed until now. |
| EXP-076 | failed | high | Offshore start model (D-B005): continental Vp(Vs) rule with a Vp/Vs floor and a generic young-ocean 1D, never compared with published oceanic structure | An offshore start model taken from a continental conversion carried no slow top and no oceanic Moho, and every later step kept it where the data did not resolve. |
| EXP-081 | failed | high | tomoDD ray-tracer floor (mins = 10 km) known on 11-22, absorbed into per-station corrections and not reopened; found to bias tomoDD runs on 12-06/07 | A forward-code error absorbed into station constants after a check in a smooth model biased every later tomoDD inversion and relocation, because every later test used the same code; catalogs located with another code met it only through the velocity model. |
| EXP-088 | abandoned | high | Active-source (CASIE21) and literature priors for the shallow offshore model deferred and never taken up | The data that could have fixed the offshore start model early were listed and then dropped because the item had no owner or gate. |
| EXP-113 | partly | high | Shallow-crust Vp/Vs rule (>= 2.1 in the top 2.5 km offshore) chosen to meet the Axial target; worsened Blanco | Patching a model to pass one acceptance target moved another region away from its reference. |
| EXP-127 | partly | high | Corrected start model v0.5.0 fixed Nootka but deepened Blanco: its slow-top S delay was about twice what the data allow | A literature slow top must still match each OBS's observed S delay. |
| EXP-128 | worked | high | An independent forward code (TomoATT) exposed the tomoDD ray-tracer error in one night | Cross-code comparison catches what self-consistency tests cannot. |
| EXP-157 | failed | high | Q2 depth-limit headline failed: implied brittle-base temperatures of 1064-1321 C | An implied brittle-base temperature far above 600-800 C is a location red flag. 'Robust under every control' meant robust to choices made on the same biased depths. |
| EXP-184 | failed | high | Offshore papers sat in the bibliography for months before their numbers were used | A paper in the bibliography is not a prior. It becomes useful only when its velocity model and depth statistics are extracted, with datum and locator, into a table the pipeline checks. |
| EXP-185 | failed | high | Local studies read for interpretation, not as a check of where our events are | The papers that frame interpretation are also the strongest validation of the catalog; a depth check proposed from them has to be run, not only listed. |
| EXP-186 | failed | high | Abstract-level and memory-level citations stood in for full text | Abstract-level and memory-level facts look like evidence but cannot carry numbers. |
| EXP-187 | looped (9) | high | Offshore regions without a local catalog never got a literature gate, although the PI pointed to the full-text literature repeatedly | Full-text studies are the external truth for both earth models and seismicity characteristics; regions without a pairable local catalog need gates built from published velocity columns and depth ranges. |
| EXP-188 | worked | high | First-guess citations and numbers were wrong (4 DOIs, one wrong paper, a wrong count, a wrong swarm) | Recalled citations are wrong often enough that every one must be resolved. |
| EXP-189 | unresolved | high | The closest methodological analogue (Journeau 2026) was never read | The paper closest to the project method is the most valuable one to read; ask for it early. |
| EXP-191 | partly | medium | Published studies also document picking artefacts at single stations | Literature can point to station-level artefacts as well as model errors. |
| EXP-192 | unresolved | high | Published studies had already shown the model-depth and station-term-depth trade-offs | Method papers from the region predicted both failure modes. |
| EXP-194 | worked | high | Four-hour literature synthesis on 12-06 was decisive | Literature synthesis is cheap compared with compute; do it first. |
| EXP-202 | looped (7) | medium | Depth and model literature gathered seven times for different questions, with no standing reference table | Without a registry, literature is read for the question of the day and its constraints are lost. |
| EXP-205 | abandoned | high | A report asked the right depth question on 11-21, but nobody closed it | A good question in a report is lost unless it is tracked to closure. |
| EXP-255 | failed | low | Attention followed the benchmark with the easiest data release | Benchmark effort should follow where the bias may be largest, not where the data are easiest. |

Anti-patterns cited: AP-03 (unvalidated start model where the data do not resolve), AP-06
(treating the symptom), AP-07 (impossible physics read as a finding; one-sided gates), AP-11
(optimising one benchmark), AP-16 (depth references not vetted), AP-17 (expensive compute before
the cheap check), AP-19 (the PI as the only plausibility check).

Mining aliases used in other distill products: LT-001 = EXP-184, LT-002 = EXP-076,
LT-003 = EXP-011, LT-004 = EXP-049, LT-005 = EXP-041, LT-006 = EXP-055, LT-007 = EXP-045,
LT-008 = EXP-046, LT-009 = EXP-157, LT-010 = EXP-062, LT-011 = EXP-066, LT-012 = EXP-065,
LT-013 = EXP-202, LT-014 = EXP-186, LT-015 = EXP-189, LT-016 = EXP-054, LT-017 = EXP-192,
LT-018 and LT-029 = EXP-194, LT-019 = EXP-036, LT-020 = EXP-187, LT-021 = EXP-305,
LT-022 = EXP-127, LT-023 = EXP-056, LT-024 = EXP-128, LT-025 = EXP-057, LT-026 = EXP-088,
LT-027 = EXP-113, LT-028 = EXP-074, LT-030 = EXP-255, LT-031 = EXP-072, LT-032 = EXP-191,
LT-033 = EXP-205, MT-002 = EXP-081.
