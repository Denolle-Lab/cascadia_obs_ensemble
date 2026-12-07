# Ledger entries: schema, outcomes and provenance

Two ledgers exist.

- **Shipped ledger**, `knowledge/ledger_public.jsonl`: 306 lessons (EXP-001 to EXP-306) from the
  Cascadia OBS catalog and tomography work, 2026-08 to 2026-12-07. Read-only.
- **Project ledger**, one per region project, usually `<runs_root>/<region_id>/experiment_ledger.jsonl`:
  this project's entries (EL-001, EL-002, ...). Append-only. Written only by `ledger.py record` and
  `ledger.py check --record`, which take a file lock and the next free id (EXP-220: decision ids
  collided between parallel sessions). Every session of the project uses the same file.

## Entry types (project ledger)

`entry_type` is one of:

| type | when | required fields |
|---|---|---|
| `plan` | written by `check --record` when a run starts | experiment_key, title, question, prediction, what_changed, privacy |
| `experiment` | after every run, failed or not | the experiment fields below |
| `pi-doubt` | each time the PI questions a result | date_start, quantity, summary, evidence, privacy |
| `escalation` | when `check` returns stop and you escalate | experiment_key, question, triggers, evidence, privacy |
| `decision` | the PI's answer to an escalation | answers (escalation id), decision, by, evidence, privacy |

`id` and `recorded_at` (clock time) are filled by the tool. Examples of the short types:

```json
{"entry_type": "pi-doubt", "date_start": "2026-01-12", "quantity": "offshore depth",
 "summary": "the PI asks whether the offshore events are too deep", "evidence": ["messages#2026-01-12T09:14"],
 "privacy": "internal"}
{"entry_type": "escalation", "experiment_key": "tomography/tile-pilot/start-arms",
 "question": "run a third pilot round, or check forward times and origin times first?",
 "triggers": ["LEDGER_LOOP", "LEDGER_F7_COMPUTE"], "options": ["A ...", "B ..."], "recommendation": "B, because ...",
 "evidence": ["EL-001", "EL-002", "<run_dir>/escalation.md"], "privacy": "internal"}
{"entry_type": "decision", "answers": "EL-003", "decision": "B: forward and origin-time checks first",
 "by": "PI", "quote": "the PI's words", "evidence": ["decision log D-..."], "privacy": "internal"}
```

## Experiment fields

```json
{"entry_type": "experiment",
 "track": "catalog-build|catalog-validate|tomography|interpretation|literature|process|infrastructure",
 "title": "what was tried, in one line",
 "date_start": "YYYY-MM-DD|unknown", "date_end": "YYYY-MM-DD|open|unknown",
 "question": "the question the run was meant to answer",
 "approach": "what was done, with versions and parameters",
 "methods": ["codes and techniques"],
 "outcome": "worked|failed|looped|superseded|abandoned|paused|partly|unresolved",
 "loop_count": null,
 "signal": "what showed it failed, or the earliest signal that should have stopped it",
 "root_cause": "why; 'unknown' if not traced",
 "cost": "core-h, wall time, agent tokens if known, else unknown",
 "decision_refs": ["D-..."],
 "evidence": ["path#section", "decision id"],
 "lesson": "one sentence",
 "agent_rule": "before/when X, check Y, stop if Z",
 "generality": "general|setting-specific|region-specific (cascadia-only in the shipped ledger)",
 "confidence": "high|medium|low",
 "privacy": "public|internal|private-unpublished|copyrighted-private",
 "experiment_key": "<track>/<object>/<method>",
 "inputs": ["versions"], "quantities": ["what the result is about"],
 "prediction": "copied from the plan card", "changed_decision": true,
 "anti_patterns": ["AP-.."], "links": {"plan": "EL-...", "repeated_as": [], "corrects": "EL-..."}}
```

Rules for filling it:

- `evidence` is required and must point at files or decisions that exist. Never write an entry
  from memory alone (rule 3 of the distillation that built the shipped ledger).
- `changed_decision`: true if the result moved or settled an open decision; false if no decision
  moved. Loop detection counts the false ones. Leave it out only when you cannot tell.
- `loop_count`: the number of times essentially the same experiment ran, this one included; null
  for a single run.
- `experiment_key`: reuse the key of earlier runs of the same experiment. Search the project
  ledger for it first. `ledger.py loops` flags the same experiment under two keys.
- Corrections are new entries with `links.corrects`; never edit a line (CONSTITUTION F4).
- `privacy`: label as the source is labelled. Entries built on a collaborator's unpublished data
  are `private-unpublished` and never leave the project.

## Outcomes (this skill's definitions)

| outcome | meaning |
|---|---|
| worked | answered the question; the result was used |
| failed | ran, but the answer was wrong or unusable, or the approach could not answer |
| looped | essentially the same experiment ran again without new information; set loop_count |
| superseded | replaced by a later design or version before or after it concluded |
| abandoned | planned or started, then dropped without a result |
| paused | stopped on purpose, with a written reopen trigger |
| partly | answered part of the question |
| unresolved | ran; the question is still open |

## Shipped-ledger fields

The shipped entries carry the experiment fields except `evidence` and `privacy`, plus:

- `aliases`: ids of the mining stage (TB, CB, IN, DS, LT, PI, WF, MT, MTM, GP). `ledger.py show`
  and `search` resolve them.
- `anti_patterns`: AP ids from `knowledge/anti_patterns.md`.
- `links`: `instance_of`, `related`, `repeated_as`, `caused_by`, `causes`, `supersedes`,
  `superseded_by`.
- `evidence_types`: the kind of source behind the entry (decision register, PI messages, session
  transcripts, reports, code, data tables, git history, memory notes).
- `loop_broken_by` (48 entries): what finally broke the loop.
- `verify` (159 entries): the skeptic verdict.
- `details` (51 entries): withheld, with the reason in the field. 50 rest on or are about a collaborator's unpublished
  catalog; one rests on private project records.
  Only title, dates, outcome, lesson, rule, confidence and links are public. Do not try to
  reconstruct the details.

## Provenance of the shipped files

Built 2026-12-07 by a distillation workflow from the project's decision register, PI messages,
session transcripts, workflow journals, reports, code and git history; checked by a skeptic stage;
then made public-safe (07:53 PST):

- details of entries built on a collaborator's unpublished catalogs withheld; titles with its
  numbers rewritten; sentences pairing it with a number dropped;
- evidence paths replaced by the kind of source; private paths, disk names, record numbers and
  account handles removed; no email address;
- one sentence quoted from a paper abstract paraphrased; no passage of a paper copied.

Edits made for the plugin copy (2026-12-07): in `ledger_public.jsonl`, the plugin reviews removed
the remaining collaborator numbers; workflow run ids and session ids were replaced by plain words
(the stream or session's role, for example "the v6.2 session"). In `anti_patterns.md` the header
now points here, and one internal file path in AP-17 became "project compute inventory".
Wording on tomoDD (PI decision, 2026-12-07): changes the project made to tomoDD are called adaptations,
and no sentence states what the licence allows (the text says "a no-source-change rule"). EXP-212, AP-09,
lesson 18 and the Licence column of the tomoDD rows in `methods_matrix.md` add that the group plans to
re-implement the method from the original publications (Zhang & Thurber 2003; 2006) rather than build on the
licensed code. The public build applies the same rules.

Numbers from the project's own relocations and models, decision numbers (D-Bnnn) and short quotes
of the PI's messages were kept on purpose. They resolve only inside the project; treat them as
examples, not as values for another region.
