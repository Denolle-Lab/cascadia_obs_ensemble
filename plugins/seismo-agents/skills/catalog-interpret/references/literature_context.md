# Literature context: framing, novelty, and the external check on the catalog

Published full-text studies do two jobs in interpretation. They frame the question and test its novelty. They are
also the external truth for both earth models and seismicity characteristics. In Cascadia the second job was skipped
for the regions without a pairable local catalog, and the PI's diagnosis is that common sense was lost there: the
papers that would have shown the offshore events were too deep sat in the bibliography for months before any number
was extracted (EXP-187, EXP-185, EXP-184; anti-pattern AP-02).

The skill `literature-priors` owns extraction, the priors table and its gates G0-G3. This skill runs the
interpretation step (G3) for its claim, does the temperature conversion with `interpret_tools.py thermal-d90`, and
acts on the result. The `literature` agent does novelty searches and resolves DOIs.

## 1. Before framing (E1)

1. Search for the hypothesis itself, not only the topic. List the closest prior results with what would be new
   (EXP-190). Checking first costs an hour; checking after a framing costs a reframe.
2. Search for same-data competitors: other groups on the same deployment or catalog (agent `literature`).
3. Resolve every DOI from the source and check title and authors; read every manuscript number from its source table
   at writing time. First-guess citations here had four wrong DOIs and one wrong paper, and a placeholder cited a paper that
   does not exist (EXP-188, EXP-096; rule E1).
4. Never write "first" without the search record (rule E1; `interpret_tools.py lint` flags novelty words).

## 2. Published constraints per sub-region (E1, used in E4)

For every sub-region the claim touches, the priors table should hold, with datum (below sea level, below seafloor,
station datum or model top), population, locator and page, figure or table:

- seismicity characteristics: depth range, median and D90; centroid depths; mechanisms; swarm and sequence behaviour;
  b-values with their magnitude scale; rates and observation windows;
- earth model: crustal thickness and Moho depth, sediment, slab top, plate age, heat flow, the thermal model a study
  used;
- local catalogs and data releases that can be event-paired.

If a row is missing, add it before the claim (G0 of the gate). "No reference exists" is itself a claim: search the
local data registry and the downloaded literature, and record the search (EXP-156). A reference with an unknown datum
cannot decide anything until the datum is settled (EXP-045).

## 3. Compare the result with the constraints (G3)

| compare | with | a mismatch means |
|---|---|---|
| D90 or depth range of the claim's events, below the seafloor | published ranges for the setting (ridge axis, transform, plate interior, slab) | a catalog flag first: trace the depths (Tree E4) |
| temperature at D90 (`interpret_tools.py thermal-d90`) | the brittle limit used by local studies | red flag beyond the pass window; computation error above 1000 C (EXP-157) |
| depth against the Moho, slab top or magma lens | local refraction, receiver-function and slab models | events far below the brittle layer are location errors before they are discoveries (EXP-151) |
| mechanisms and style | published mechanisms and sequence studies | check the event classes (blasts, non-earthquake signals) before reading it as tectonics (EXP-039) |
| rates and b | published rates and b with their magnitude scales | check Mc per period and the ML-Mw tie before reading it as physics (EXP-135, EXP-144) |

An explanation of a mismatch must be a tested statement: name the test and give its result (for example "the
near-station subset passes", "relocation in the published local model moves the events back"). "Poorly constrained"
is not an explanation (literature gate, section 6). An agent explained 20-30 km depths under a young plate as mantle
earthquakes instead of questioning them (EXP-048); do not.

## 4. Independence of a published reference

- If the velocity model was built from a paper's column, that paper's depth prior is no longer independent of the
  catalog (literature gate, "Independence").
- A reference that shares stations, picker or model with the catalog is not independent (EXP-043).
- Rank offshore depth references: local OBS catalogs, then OBS-network studies, then regional moment-tensor centroids,
  then global CMT. Drop fixed or default depths from centroid catalogs before use (EXP-060).
- The spread between independent references is the floor of validation accuracy (anti-pattern AP-16).

## 5. Physics conversions used here

- Temperature: `interpret_tools.py thermal-point` and `thermal-d90` use conductive cooling: half-space (Tm 1350 C,
  kappa 1.0e-6 m2/s) and the GDH1 plate model (95 km plate, Tm 1450 C, kappa 8.04e-7 m2/s), the two variants of the
  project's depth-limit study. Resolve the DOIs of Turcotte & Schubert (Geodynamics) and Stein & Stein (1992) before
  citing them in a report. The result is model-dependent: the 600 C limit for oceanic seismicity was drawn with a
  different plate model (McKenzie, Jackson & Priestley 2005, Earth Planet. Sci. Lett. 233; resolve the DOI before
  citing), so report the model with every temperature, and where the unit has a published D90 let it govern
  (`thermal-d90 --bounds`). Plate cooling applies to oceanic-plate units only; ridges, transforms, slabs and crustal
  units need their own bounds (`thermal-d90` reports them not_applicable with the bound to use). Thick sediment:
  pass `--sediment-col` so depths are taken below basement. Plate ages come from a published grid (for example Seton et al. 2020,
  doi:10.1029/2020GC009214); record which.
- Slab top: Slab2 (Hayes et al. 2018, doi:10.1126/science.aat4723) is a global model; local studies can differ by
  more than 8 km (Cascadia example below). Use the local model where one exists and state the choice.

## 6. Cascadia examples (interpretation-stage priors)

Facts and numbers from the cited papers, as recorded in the public priors table (59 priors; this skill uses the
interpretation-stage and ridge-axis rows). Windows are distillation choices, not PI decisions.

| prior | setting | published constraint | pass / hard window | sources |
|---|---|---|---|---|
| P-PHYS-02 | intermediate-rate ridge segments with an imaged magma lens (Axial, Endeavour, Cleft); not Gorda Ridge (EXPLAIN only) | axial seismicity sits above the magma lens at about 1.1-3.3 km below the seafloor; ridge centroids 1-6 km | D90 <= 6 km / <= 8 km below the seafloor | Weekly et al. 2013 (doi:10.1002/ggge.20105) and five more studies listed with locators in the priors table |
| P-PHYS-03 | oceanic transforms and plates | the 600 C isotherm bounds most oceanic transform seismicity | temperature at D90 <= 700 C / <= 800 C, near-station events only | Braunmiller & Nabelek 2008 (doi:10.1029/2007jb005213); Ren, Lange & Grevemeyer 2023 (doi:10.1029/2022jb026045) |
| STR-ME-1 | Mendocino coast slab | subducted crust 10-20 km below sea level; Slab1 too deep, Slab2 fits | context | Gong & McGuire 2021 (doi:10.1029/2020jb019962) and a 2026 study in the priors table |
| STR-FA-1 | Cascadia margin | plate interface more than 8 km shallower than Slab2 off the Olympic Peninsula | context, for interface or intraplate classes | Carbotte et al. 2024 (doi:10.1126/sciadv.adl3198) |

What these would have caught: a Gorda Ridge axis D90 of 10-28 km, deeper than the published Gorda plate seismogenic
limit (CP-GO-1), was traced as a computation error (D-B119, EXP-062); the depth-limit headline implied 1064-1321 C at the base of seismicity
(EXP-157).

## 7. Copyright and privacy

Facts and numbers from papers, with full citation and locator, go into the project's private priors table. Never copy
passages into plugin files or reports. Unpublished catalogs from collaborators are described only in general terms
outside the lab's private files.
