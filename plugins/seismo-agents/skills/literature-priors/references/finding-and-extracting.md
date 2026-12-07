# Finding publications and extracting numbers

## 1. What to look for, per sub-region and tectonic setting

Work through each sub-region and its setting (spreading ridge, transform, young oceanic plate,
subducting slab, fore-arc, volcanic arc, continental crust). Stop only when every sub-region has
at least one STOP-class prior for depth and one for the model column, or a written gap.

Earth models, in this order:

1. Local location models from OBS studies in the sub-region: the model the authors located with,
   its datum, station corrections and Vp/Vs. These come first: a published local depth was
   measured in them.
2. Active-source refraction and multichannel seismic: sediment thickness and velocity, layers
   2A/2B/3, crustal thickness, Moho depth, uppermost-mantle Vp.
3. Regional tomography (Pn, ambient noise, receiver functions, full waveform). Read their
   resolution statements.
4. Slab geometry (Slab2 or local models) and plate-interface depth. Offshore Cascadia the
   interface lies more than 8 km shallower than Slab2 off the Olympic Peninsula (STR-FA-1).
5. Routine network 1D models, tagged with their datum (station height or sea level) and their
   known offshore bias (REF-NET-1, REF-FA-1).
6. Global or crustal compilations (CRUST1.0 and similar) last, as context.

Seismicity characteristics, in this order:

1. OBS relocations with data releases. Compute the statistics yourself from the release; do not
   read a range off a figure by eye.
2. Regional moment tensors computed with an oceanic Green's-function model; depth-phase depths.
3. Global centroids and land-network catalogs, tagged as biased references (REF-BL-1: global
   centroids 7.9 km deeper than OBS depths at Blanco; REF-NE-1).
4. Thermal and rheological limits: the 600 C isotherm, plate age, magma-lens depth at ridges.
5. Location practice: datum, station terms, Vp/Vs, which stations were in the pick set.
6. Method facts: depth trade-offs, depth-fixing rules, picking artefacts at single stations
   (EXP-192, EXP-191; METH-1, METH-2, METH-BL-1).

Rank the sub-regions by expected bias (distance to the nearest station, model provenance, water
depth), not by how easy the data release is (EXP-255). Read the paper closest to your method and
region first (EXP-189).

## 2. Searching: project memory, papers index, the web

Local and private (skill `project-memory`); nothing leaves the machine:

```bash
# earlier literature work and decisions on the question
seismo kb search "Explorer seaward depth published bound" --index <kb_index> -k 8
seismo kb search "<prior id, paper or D-B id>" --index <kb_index> --filter type=decision-log
# full-text papers (labelled copyrighted-private)
seismo kb search "oceanic Moho depth refraction <sub-region>" --index <papers_index> --filter type=paper-fulltext -k 8
seismo kb search "OBS relocation hypocentre depth below seafloor <sub-region>" --index <papers_index> --mode hybrid
```

- Ask for each quantity by name and in several phrasings ("Moho depth", "uppermost mantle Pn",
  "crustal thickness"). A question such as "why are the events too deep" has several documented
  answers; ask for each cause separately.
- A hit gives `path#section`: lines for text files, `p. N (part k)` for PDFs. `p. N` is the PDF
  page index, not the printed page. Open the file there and read the number at its source.
  Record the printed page, figure, table or archive file as the locator.
- Check the hit's file: abstract dumps, reading notes and secondary compilations are not full
  text. Record their level (L4, L5), not L1.
- Do not filter out `private-unpublished` blindly when working inside the lab; do filter it
  (`--filter privacy!=private-unpublished`) whenever the result will feed a plugin file, git, a
  page or anything that leaves the lab.

Outside the machine: web searches and DOI resolution (Crossref, doi.org) are allowed for public
bibliographic facts. Queries carry public science terms only, never project numbers, names or
unpublished results. Resolve every DOI and check title and authors (EXP-188). The `literature`
agent owns novelty searches and DOI tables; this skill owns numbers for gates.

## 3. Source levels

Record one level per number. Only L1-L3 may carry a STOP-class prior. If a STOP rests on analogy
with a neighbouring setting, write that basis in the row (Cascadia: the Gorda Moho priors keep
STOP only by analogy with full-text Juan de Fuca plate studies).

| level | source |
|---|---|
| L1 | full text (main paper) |
| L2 | supplement or data release |
| L3 | thesis or dissertation chapter |
| L4 | abstract only |
| L5 | secondary citation (a paper or note quoting another) |
| L6 | memory or model knowledge: never a number (EXP-186) |

## 4. One record per number

The columns of `knowledge/literature-priors/cascadia_priors.csv` are the template (schema in
`priors-table.md`).

- **Value and spread.** Central value, range or percentiles, and the published uncertainty (for
  example the 68 % depth error).
- **Datum.** Below sea level, below the seafloor, below the station datum, model top, or unknown.
  If the paper does not state it, write "inferred" and the reason. An open datum confounded a
  Cascadia model decision for 12 days (EXP-045). Offshore, water depth is 2-3 km: a depth without
  a datum is unusable.
- **Population.** Which events, years, magnitudes and stations. A population recorded mostly on
  land does not test what one recorded by OBS on top of the events tests.
- **Locator.** Figure, table, printed page or paragraph; for data releases, the archive
  identifier and file. Mark digitised figure values as digitised.
- **Level and dates.** Source level; the date the source entered the project; the date its
  numbers entered a project file. The gap between the two dates is the debt the gate tracks.
- **Own statistics.** Where a data release exists, compute the statistic yourself and keep the
  script path in the private notes (Cascadia: Axial, Endeavour, Explorer and Blanco statistics
  came from MGDS, OSF and Zenodo releases this way).
- **Copyright.** Facts and numbers with full citation and locator. No passages in plugin files,
  reports, git or pages.

## 5. Coverage table and paywall list

- **Coverage table.** For each sub-region: sources found, their levels, the quantities covered,
  and the gaps. A sub-region with no local hypocentre study gets a weak prior marked EXPLAIN and
  a written gap (Cascadia: the Gorda Ridge axis and the open Gorda plate; EXP-056).
- **Paywall list.** Rank the missing full texts by how many priors they would firm up. Give it to
  the PI early, in one message, and do not wait until a problem appears (EXP-189).
- **Debt list.** `litpriors.py debt <priors.csv> --bib <refs.bib>` lists bibliography entries
  whose first author and year appear in no prior row. Clear each region paper, or note why it
  carries no number (methods-only papers).

## 6. Typical traps

- Abstract-level numbers and memory standing in for full text (EXP-186).
- A literature comparison that never becomes a gate fades within days (EXP-049).
- Papers read for interpretation but not used to check where the events are (EXP-185).
- A plausible hypothesis in a literature report with no owner and no test (EXP-057).
- A reference study whose stations are not in your pick set: your depths there are model
  depths (EXP-072).
