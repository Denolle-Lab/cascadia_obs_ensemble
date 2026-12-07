# Method card: <problem> / <method or code>

Written <date from `date`> by <agent> for study <study_id>, stage <stage>. One card per method choice. Keep it
in the stage run directory next to manifest.json and cite it from the plan card (skill experiment-ledger).

## 1. Problem and claim

- Matrix problem row: <P01-P14, or "new: ...">
- Quantity that will be claimed, and at what scale: <e.g. absolute depth of offshore events within 2 km>
- Absolute or relative: <absolute | relative>  (relative codes and relative-fit checks cannot see a shared offset)
- Setting of this region compared with the matrix setting (sparse OBS offshore, dense land): <same | differs: ...>

## 2. Record searched

- Experiment ledger queries and hits (id, same experiment yes/no/partly, what differs): <...>
- Project memory queries and hits (`seismo kb search`): <...>
- Decision-log entries that constrain the choice: <D-...>

## 3. Candidates and matrix verdicts

| candidate | matrix cell (problem, verdict, confidence, flags) | reason type (design or measured) | transfers here? | conditions to meet |
|---|---|---|---|---|
| | | | | |

Choice: <method>, because <reason>. Rejected: <method: reason>.

## 4. Code facts (references/code_audit.md)

| item | answer | source (file:line) |
|---|---|---|
| phases inverted jointly; relocation coupling | | |
| station terms; zero-mean constraint | | |
| centroid fixed, kept or free (relative codes) | | |
| origin-time handling | | |
| free surface / seafloor bound; topography sampling; water | | |
| coordinates, Earth flattening, depth datum | | |
| grid limits and silent drops | | |
| hard-coded accuracy defaults | | |
| hidden parameter bounds | | |
| implicit types, FORMAT widths | | |
| compiler and flags (pinned) | | |
| solver stop flag checked | | |
| version / commit | | |
| training set (learned models) | | |

## 5. Licence (references/licences.md)

- Licence: <name> (read from <file> on <date> | by report)
- Class: <permissive | copyleft | academic restricted | none | unknown>
- Bring-your-own: <yes/no>; sha256: <...>; never in git, bundles, containers, deposits or logs if restricted.
- Changes to the code: <none | patch file, PI approval decision D-...>

## 6. Validation plan and results

| step | check | what it shares with the product (forward code, model, stations, picker, start) | feared error injected and detected? | result | evidence |
|---|---|---|---|---|---|
| forward vs exact 1D | `forward_check.py compare` | | | | checks/forward/forward_check.json |
| forward vs independent code | | | | | |
| self-convergence (h, h/2) | | | | | |
| known-truth test at the claim scale | | | | | |
| code vs model separation (same model two codes; same code two models) | | | | | |
| baseline arm (network 1D, published local 1D) | | | | | |
| absolute references (two types at least) | | | | | |
| convergence flags, bounds count, noise floor | | | | | |

Shared parts count as untested. Add a check that shares none of them before calling a result confirmed.

## 7. Workarounds and reopen triggers

| workaround | constraint behind it | what it blocks | reopen when | owner |
|---|---|---|---|---|
| | | | | |

## 8. Decision

- Proposed: <adopt | adopt with conditions | reject | test first>, by <agent>, <date>.
- Needs the PI: <yes/no; which gate>. Agents propose; only the PI adopts a decision.

## 9. Matrix update proposal (optional)

| problem | method | old verdict | proposed verdict | deciding check | evidence | confidence |
|---|---|---|---|---|---|---|
| | | | | | | |
