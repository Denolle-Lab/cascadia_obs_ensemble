# Circularity: where it entered, and the control that breaks each link

Circularity enters through models, labels and references, not only through statistics (EXP-167). A test is circular
when something that built its inputs also built its outcome or its reference. Whatever the two share goes untested
(anti-pattern AP-04).

## 1. Procedure (write `circularity.md` in the run directory)

For each registered test, fill one table:

| part | built from (data) | built with (model, code) | labelled by | shares with the outcome or reference? | control that breaks the link |
|---|---|---|---|---|---|
| input 1 (e.g. event depths) | | | | | |
| input 2 (e.g. velocity level, segment class) | | | | | |
| outcome statistic | | | | | |
| reference or null | | | | | |

Then decide: no shared part; shared part broken by a named control; or descriptive only. A shared part with no
control makes the result descriptive, whatever its p-value.

## 2. Sources met in this project

| source | example | control that breaks it | ids |
|---|---|---|---|
| synthetic truth that carries the contrast under test | ensemble members all inverted one truth that held the plate-boundary contrasts, so a surviving contrast meant only "recoverable if real" | a null truth with the contrasts removed, built from the best-located features, with a forward solver independent of the inversion | D-B112; EXP-122 |
| a reference built with a similar model | a network 1D catalog agreed with moment-tensor centroids partly because both rest on 1D land models | hold back at least one reference from another group, experiment and model per sub-region; drop non-independent ones from scoring | EXP-065; literature gate, "Independence" |
| hypotheses drawn from the same data | the registered numbers of a hot/cold control were already known | state the origin; mark "known before registration"; report as descriptive; confirm on new data or another region | EXP-162, EXP-263 |
| references that share stations or pickers | a cabled-array catalog and an OBS catalog shared stations or pickers with ours | record stations, picker, model, locator and datum of every reference; call it independent only if it differs in model and in the nearest stations | EXP-043 |
| event depths against a level of the model that located them | seismicity base compared with the 7.5 km/s level of the same model, where the model was the start model | relate seismicity to velocity only where checkerboard (not ray count) resolves it, and only if the relation persists after relocation in an independent model | EXP-158 |
| covariates coded from papers that used the seismicity under test | segment classes coded from studies of the same earthquakes | code classes only from sources that do not use the seismicity under test, in a coding table committed before metrics | EXP-266 |
| arms or runs that share a code path | pilot arms with one ray tracer agreed; several findings reversed once it was fixed | treat agreement among arms sharing a forward code, model, start or correction as one result; confirm with one arm that shares none | EXP-129 |
| quality labels built from the same model as the depths | tiers and formal errors said "ok" for model-biased depths | do not use tiers to certify depth; use independent references | EXP-038, EXP-151 |
| segment boundaries drawn from the seismicity, then used to compare seismicity by segment | boundaries redrawn from relocated seismicity and bathymetry; segment rules moved results | freeze boundaries after a map review, before any per-segment statistic; run one alternative segmentation as a sensitivity (proposed, from EXP-163 and EXP-167) | EXP-163, EXP-164 |

## 3. Controls that work

- **Null truth** with the same data geometry and an independent forward code. A contrast the null reproduces is not
  claimed (D-B112; rule C4).
- **Relocation in an independent model** (another group's local model) before relating depths to structure (EXP-158).
- **Shuffled catalogs** (times permuted within the segment) for clustering splits and migration (EXP-147, EXP-137).
- **Independent labels**: coding tables from sources that do not use the seismicity (EXP-266).
- **Held-out references**: one independent prior per sub-region kept out of every tuning step (literature gate,
  "Independence").
- **Inject the feared error** into a copy and check the statistic responds (EXP-250;
  `interpret_tools.py depth-sensitivity`).
