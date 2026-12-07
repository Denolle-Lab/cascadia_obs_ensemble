# Read the code before the paper: the code-facts audit

A paper says what a method can do. The source says what this build does. In the Cascadia work a feature list read
from the source settled a tomography-code choice in hours (EXP-075), and the costliest defects were silent
defaults, bounds and types that nobody had listed (EXP-081, EXP-093, EXP-283). Do this audit once per code and
version, before adoption, and write the answers in the method card (`templates/method_card.md`, section "Code
facts"). Cite file and line for every answer; write "unknown" when the source does not say.

## 1. What the code solves

| question | why it matters here | ledger |
|---|---|---|
| Which phases does it invert jointly? Does it relocate in the same run? | TomoATT inverts one velocity field per run; "joint Vp/Vs" meant separate P and S runs, and in-run relocation saw one phase | EXP-075 (D-B014) |
| Which station terms does it solve (static, source-specific, none)? With a zero-mean constraint? | ADLoc's term loop has no zero-mean constraint and kept moving depths; terms trade off with depth | matrix P06 |
| Is the centroid of a relative relocation fixed, kept or free? | relative codes cannot remove an offset shared by a cluster | EXP-110 |
| How are origin times handled (removed by the likelihood, fitted, inherited)? | inherited origin times from another catalog were absorbed into velocities in joint runs | EXP-126 |
| What uncertainty does it report, and what does it exclude? | bootstrap spreads 2-11 times below the true error; formal errors exclude model error | EXP-110, EXP-038 |

## 2. Geometry and the free surface

| question | ledger |
|---|---|
| Is there a free surface or seafloor bound? Are events allowed in air or water? | EXP-293 (tomoDD floor added in code, logged), matrix P01 (ADLoc puts events in water) |
| How is topography sampled (nearest node or bilinear)? | above-surface audit caught nearest-node topography (D-B055; EXP-015) |
| Water: rock continuation, filled cells, or a water layer? What happens to S in water? | D-B160 (point nodes copied into water nodes) |
| Coordinates: projection, sphere or ellipsoid, Earth flattening, depth datum (below sea level or below surface) | D-B028 (P-2 coordinate rescale); CONSTITUTION B7 |
| Grid box limits: are arrivals or events outside dropped silently? | EXP-010 (6.75 % of arrivals dropped beyond the box) |
| Minimum data rules: what happens to events below the minimum phase count? | EXP-017 (old hypocentres kept, tier U) |

## 3. Numerical settings that are not in the paper

| question | example | ledger |
|---|---|---|
| Hard-coded accuracy defaults (ray-segment floor, iterations, tolerances) | tomoDD `mins = 10.` in RaySPDR2.f: times too slow in slow-top models | EXP-081 (D-B162) |
| Hidden bounds on model parameters | tomoDD clips Vp at 8.7 and Vs at 0.8 km/s without a message. After every run count nodes at a bound; stop if a resolved node sits there | EXP-093 |
| Implicit types (Fortran implicit INTEGER for names starting i-n) | `mins = 2.5` compiles as 2 | EXP-283 |
| FORMAT widths and print precision | FORMAT truncation fixed in an adapted build; `%.5g` rounded coordinates and `%.4g` event IDs | EXP-283, EXP-196 |
| Compiler and flags | -march=native moved hypocentres 0.1-0.3 km (up to 5-8 km): pin the flags and record them | EXP-118 (D-B026) |
| Iterative solvers: what is the stop flag and is it checked? | an unconverged LSQR (istop 7) moved a regional magnitude by -0.68 | EXP-002 |
| Near-source behaviour of time grids | negative times next to stations in 101 of 1,392 grids | EXP-116 |
| Self-pairs and NaNs in derived inputs (differential times, coordinates) | self-paired differential times in two builders; a coordinate NaN crashed members | EXP-120 |
| Likelihood or error model quirks | LOCGAU2 model error pulled events toward short travel times | EXP-016 |
| Version sensitivity | an ADLoc version change moved depths by 1.45 km on the authors' Ridgecrest example | matrix P01 |

## 4. Learned models (pickers, classifiers, associators)

| question | ledger |
|---|---|
| Which networks and stations are in the training set? A model cannot be evaluated on its own training stations | EXP-004 |
| Does pure noise pass the confidence gate? Does a filter change flip classes? Stop if noise passes more than 10 % or classes flip more than 5 % | EXP-008 |
| Do two models agree on a sample (match rate, median time offset)? Stop if the median offset exceeds 0.05 s or the match rate is below 50 % | EXP-032 |
| Which repository commit, trained model and configuration produced the product? | EXP-197 |

## 5. Provenance and licence

Record name, version or commit, path, sha256, licence and whether it is bring-your-own in the region config
`tools` list and in each run's `manifest.json` (CONSTITUTION D2, D5). The licence rules are in `licences.md`.

## 6. After the audit

- Every hard bound, default and quirk becomes an assertion or a count in the stage's checks (EXP-296: a lesson
  without a check does not survive).
- Every workaround gets a line in the defect register with the constraint behind it and what would reopen it
  (EXP-212, AP-09).
- Then run the forward check (`forward_check.md`) and a known-truth test at the scale of the claim (EXP-016,
  EXP-110).
