# Literature-priors gate: the protocol

Adapted from the public-safe literature gate of the Cascadia distill (2026-12-07). Ledger ids
(EXP-nnn) and anti-pattern ids (AP-nn) point to the public experiment ledger; their lessons are in
`lessons.md`. Decision ids (D-Bnnn) point to the Cascadia decision log. Tolerances, classes and the
15 km / 30 km station split are choices of the distill stage, not PI decisions; a PI may revise
them, and each prior row says why its windows are what they are (`tolerance_basis`).

## 1. Triggers

- **G0, a source enters.** A paper, supplement, thesis or data release is cited in a
  bibliography, README, code comment or decision, or downloaded. Extract its numbers into the
  priors table in the same session. A citation without numbers is a debt the gate lists
  (`litpriors.py debt`; EXP-184).
- **G1, before any run that uses a velocity model**: relocation, tomography start, model
  registration. Run the model gate on the exact grid the locator will read.
- **G2, after a catalog is built**, before registration, upload, figures, atlas layers or any
  downstream build (tomography from that catalog, clustering, magnitudes).
- **G3, before a science claim** on depth, structure or thermal limits.
- **Escalation.** At the second PI doubt about the same quantity, stop building and run G1 and G2
  in full (EXP-047, EXP-205). The right depth question was asked on 11-21 and not closed for two
  weeks.

## 2. Bands and classes

Each prior has a pass window and a wider hard window.

- PASS: inside the pass window. MARGINAL: between the pass and hard windows. FAIL: outside the
  hard window.
- Share priors ("no more than 5 % deeper than X"): the threshold is the pass band and the hard
  value the marginal band.
- **Sampling sensitivity.** A FAIL whose margin is smaller than the metric's own sampling
  sensitivity is MARGINAL, never FAIL. The tool downgrades a FAIL when one sampling variant
  (nearest or bilinear column, seafloor from the grid or the model, top cell linear, step or as
  rock) falls inside the hard window. Without variants it uses the row's `sensitivity` or the
  defaults: 0.05 s for vertical P times and 0.3 km for the Moho proxy on 1 km grids. S times can
  move up to 1 s where a cell straddles the seafloor; rely on the computed variants there.

Classes:

- STOP: strong, independent, high-confidence priors.
- EXPLAIN: medium or low confidence, conflicting sources, abstract-level sources, or biased
  references.
- DIAGNOSTIC: points to a cause, never stops on its own (top-layer Vp: node models smear thin
  layers; it fails on the Oregon shelf in every version while the vertical times pass).
- CONTEXT: reference biases that tell you how far to trust a comparison. Not scored.

## 3. Rules

STOP rules (any one blocks the version):

- **S1, physical bound.** Events above the solid surface; at an intermediate- or fast-spreading
  ridge with an imaged axial magma lens, a ridge-axis D90 below the lens plus a margin (slow
  ridges and ridges with no imaged lens need their own published D90: the lens rule does not
  apply there); a reference datum unknown for the prior being scored (then the gate cannot run
  and acceptance waits). Once a locator has a topography floor, the above-surface count can no
  longer fail: pair it with the share of events pinned at the floor (proposed: pass <= 1 %,
  hard 3 %).
- **S2.** A STOP-class prior FAILs.
- **S3.** Two or more STOP-class priors are MARGINAL at the same site and in the same direction
  (both too deep, both too fast, both too slow).
- **S4.** A model-column prior FAILs at a site where most events have no picked station within
  15 km. There, depth follows the model.
- **S5, regression.** A STOP-class prior that the parent version passed now fails or turns
  marginal. Also: no version may move more than 3 km farther from a reference than its parent
  (6 km hard).

EXPLAIN rules:

- **E1.** The prior is medium or low confidence, or rests on abstracts or theses only.
- **E2.** Published sources conflict at the site. Use the union of their values and state the
  conflict. Example: at eastern Blanco the larger events matched to Ren et al. (2023) sat
  +14.5 km deep in v6.1 while the bulk matched to Lange et al. (2026) sat +3.9 to +4.9 km
  (EXP-055).
- **E3.** The reference has a known bias: offshore moment-tensor centroids, land-network
  catalogs offshore, a datum that is inferred rather than stated.
- **E4.** The failure is confined to events without a nearby station and the near-station subset
  passes. The far events are labelled model-controlled and kept out of every depth claim. E4 is
  open only when the model gate passes in that sub-region and in the neighbouring columns the
  paths cross; otherwise the label replaces a fix and the STOP stands (EXP-046).

Outcomes:

- PASS: record the run, the version and the table, row by row.
- EXPLAIN: write a tested explanation (section 5). Acceptance may go ahead with the explanation
  in the product README.
- STOP: no registration, upload, figure, paper use or downstream build. Only the PI can override
  a STOP, by a recorded decision that names each failing prior and the reason.
- WAIT (tool): a check could not run. It is never a pass.

## 4. Priors: types, default tolerances, stratification, independence

Types: physical (no hypocentre above the solid surface; ridge-axis seismicity above the magma
lens plus a margin where a lens is imaged at an intermediate or fast ridge); distribution (median, share beyond a limit); paired (median offset on matched
events, per segment, with the population matched by magnitude and nearest-station distance);
model column; OBS station terms; reference bias (a caution, not a prior); interpretation (thermal
limits, structure); method (datum known on both sides; depth claims only from events with a
picked station near enough).

Model-column metrics, sampled under each sub-region and compared with published local models of
the same unit type:

- vertical one-way P and S times from the solid surface (seafloor offshore) to a depth z below
  it (`tP_vert`/`tS_vert`, `z=10` for oceanic columns; use the depth of the published local
  model's deepest well-resolved layer for continental and forearc columns, for example `z=20`);
- the first depth below the surface where Vp reaches 7.5 km/s (`z_vp`, Moho proxy). Use the same
  7.5 km/s in every tool (`seismo model audit` and `model.py` use 7.5). The search depth `zmax`
  must exceed the deepest published Moho of the unit: 20 km for oceanic plates, 50-60 km for
  continental and forearc columns. Where the local mantle prior is below 7.6 km/s (young or
  hydrated mantle), set `vp=` to that prior minus 0.1-0.2 km/s for the site;
- uppermost-mantle Vp, sampled 2 km below the column's own Moho proxy (`vp_at` with
  `below_moho=2`), compared with the local mantle prior. A fixed depth (`z=10`) is still crust
  where the Moho is deeper than about 8 km (thick oceanic crust, plate near the trench, forearc);
- Vp and Vp/Vs in the top 0.5-1.5 km (DIAGNOSTIC only).

Default tolerances (distill-stage choices; the PI may revise):

| quantity | pass | hard |
|---|---|---|
| median depth | published central range widened by the published 68 % depth error (0.8-1.5 km at OBS sites, up to 4 km where only centroids exist) | twice the widening |
| deep-tail share | 5 % (10 % for weaker priors) beyond a limit 1-3 km below the deepest published value | twice that |
| paired offset | about twice the reference's 68 % depth error | four times |
| vertical times | +-15 % | +-30 % |
| Moho proxy | +-2.5 km | +-5 km; under oceanic crust, no Vp of 7.5 km/s (or the site's mantle threshold) above `zmax` is a FAIL |
| mantle Vp 2 km below the Moho proxy | reference minus 0.3 km/s | minus 0.6 km/s |
| top Vp (diagnostic) | +-0.5 km/s | +-1.0 km/s |
| regression | 3 km farther from a reference than the parent | 6 km |

- **Several sources.** Use the union of the published local models' values. A model that fails
  the union fails every published model.
- **Stratify.** Score by sub-region and segment; separately for events whose nearest picked
  station is within 15 km and beyond 30 km; by magnitude where large events are recorded mostly
  on land. A +1 km aggregate at Blanco hid failing segments (EXP-055).
- **Station sets.** Check that the stations each reference study relied on are in the pick set.
  Where they are not, depths there are model-controlled (EXP-072).
- **Independence.** If the model was built from a paper's column, that paper's depth prior no
  longer tests the model independently. Mark it and keep at least one independent prior per
  sub-region (another group, another experiment). Agreement with references built in the same
  model family is partly by construction (EXP-065).
- **Selections.** Record whether a sub-region is selected by the current epicentre or by a label
  set at an earlier step. In the Cascadia replay the v6.1 Endeavour median was 11.8 km below the
  seafloor by the catalog's region label (set from input epicentres; EXP-074) and 27.1 km by the
  current epicentre in the same box. Both fail the published 1.0-1.9 km.

## 5. Deciding

- Apply S1-S5 and E1-E4 and write the verdict table: version, prior, value, band, rule.
- An explanation is a tested statement: name the test and give its result. Examples: the
  near-station subset passes; relocation with the published local model moves the events back;
  a resolution test shows the cells are unresolved and the events are excluded from every claim.
  "Poorly constrained" alone is not an explanation (EXP-049, EXP-011).
- Fix the root cause, never the symptom. An impossible result is a computation or model error to
  trace. Never clamp, floor or move events to pass a prior (D-B055).
- Bounds are two-sided: a floor against events above the ground needs lower bounds too (deep
  tails, ridge D90, thermal limit) (EXP-157, AP-07).
- **Scope of a STOP.** It blocks the version. If a failing column lies on the paths to another
  sub-region, the STOP also covers that sub-region, even where its own column passes. At eastern
  Blanco the sampled column passed while the larger events sat 14.5 km deep against Ren et al.
  2023 with the same OBS, picks and code; the step followed the boundary of the start model's
  sources (EXP-054, EXP-055). Sample more than one column per segment where the model's source
  changes.
- A STOP on the model gate means the relocation does not start. Fix the model first, then rerun
  G1.
- Choose the judge before the scores. A biased reference can only be a regression check
  (EXP-066, EXP-065).
- If three or more sub-regions fail the same check in the same direction, stop regional fixes
  and trace the shared inputs (start model, forward code, picks, datum, references) (EXP-046).

## 6. Cost and where it runs

- The model gate reads one model grid and samples a few columns per sub-region. It needs no new
  compute and runs before any relocation.
- The catalog gate reads one catalog. It runs after every build, in minutes.
- The priors table is the one persistent store. In Cascadia four separate compilations
  (11-21, 11-24, 12-05, 12-06) were made before one table existed (EXP-202).
- Reading costs hours: about 50 minutes on 11-24, 18 minutes on 12-05 and about 4 hours on
  12-06. The work built on the unchecked model took about two weeks, and the tomography alone
  1,163 core-h (EXP-194, AP-17).

## 7. Limits: what the gate does not catch

- **Forward-code errors.** A ray tracer wrong for every model passes the column checks. It needs
  an independent forward code on the production model (EXP-081, EXP-128: tomoDD's 10 km segment
  floor, D-B162).
- **Path effects.** Column priors test the model under the events, not along the paths. Add a
  path check for events recorded only by distant stations.
- **Necessary, not sufficient.** A model can pass every column and still double-count the S
  delay with the station terms. Check the median OBS S term against published delays
  (MP-OBS-S) and the model's S delay against observed statics (EXP-127).
- **Station terms** can trade off with depth. Check them after the model gate (METH-2).
- **Weak priors.** Where no local study exists (Cascadia: the Gorda Ridge axis and the open Gorda
  plate), the gate can only EXPLAIN. Say so in the product README (EXP-056).
- **Datums.** A reference with an unknown datum cannot stop a version on its own, but it blocks
  acceptance until the datum is settled (METH-3, EXP-045).
- **False alarms.** The top-Vp diagnostic fails on the Oregon shelf in every version; that is why
  it is DIAGNOSTIC.

## 8. Checklists

G1, before a relocation or tomography run:
- [ ] Priors table loaded; every sub-region of the run has at least one STOP-class model prior.
- [ ] Model gate run on the grids the locator reads; verdict table saved next to the run.
- [ ] No STOP, or a PI decision id recorded for each failing prior.
- [ ] Independent forward check done for any new or patched forward code.

G2, after a catalog build, before registration:
- [ ] Physical priors: no event above the solid surface; ridge D90; datum known for each reference.
- [ ] Distribution, tail and paired priors per sub-region and per segment.
- [ ] Near-station and far-station subsets scored separately.
- [ ] Regression check against the parent version (`--parent`).
- [ ] Verdict table in the acceptance report; every EXPLAIN has a named test and its result.
- [ ] Scorecard added to the version README (EXP-074).

G0, when a paper enters:
- [ ] Numbers extracted with datum, population, locator and source level.
- [ ] Row added with both dates (entered the project; numbers on disk).
