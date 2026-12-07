---
name: experiment-ledger
description: Check the experiment ledger so that a failed or looping experiment is not run again. Use before launching any run, rerun, new catalog or model version, ensemble, parameter scan, relocation, inversion, pilot or literature gathering; after every run, failed ones included (record the outcome); when the PI questions a result (log the doubt); and at every milestone or session resume (scan for loops). Searches 306 lessons from the Cascadia work and the project's own ledger, matches the plan against 19 anti-patterns and the loop-breaker triggers (decision tree F), and answers go, revise, or stop and escalate to the PI.
argument-hint: "<plan_card.yaml> --ledger <project experiment_ledger.jsonl>"
---
# Experiment ledger

The Cascadia work repeated experiments that had already failed. It reran pilots, ensembles,
model patches and literature searches with nothing new, and it kept building while the PI doubted
the same depths again and again (EXP-123, EXP-092, EXP-125, EXP-202, EXP-047). This skill makes
three things routine: look before you run, stop when a trigger fires, and record after you run.

Commands are written `seismo <tool> ...`: the plugin's `bin/seismo` launcher runs the tool in the plugin's pixi environment (it is on PATH when the plugin is enabled). Write the full command in every Bash call: shell variables do not survive between calls.
The project ledger is one file per region, shared by every session: the region config's
`project_ledger` (else `<runs_root>/<region_id>/experiment_ledger.jsonl`). Pass `--region-config
<region.yaml>` and the tools find it; below, `<PL>` stands for that path when you pass it by hand.

`seismo ledger` always reads the shipped ledger (`knowledge/ledger_public.jsonl`, EXP-001..EXP-306,
read-only) and every `--ledger` you pass. Exit codes: 0 go or go-with-notes, 2 revise or stop,
1 could not run. A tool that could not run is not a pass (CONSTITUTION A4).

## Before any experiment

What counts as an experiment (proposed): any run that writes a versioned product (catalog, model, grid,
figure set or table someone will cite), or costs more than about 10 core-minutes, or repeats an earlier
`experiment_key`. Light path for a cheap analysis that writes no product (a plot, a count, a query):
search once (`seismo ledger search`) and record the result with `seismo ledger record` afterwards; no
plan card. A light-path result that will change a decision becomes an experiment: fill the card.

1. Run `date`. Copy `${CLAUDE_SKILL_DIR}/templates/plan_card.yaml` into the stage run directory
   and fill it. Write `prediction` (the result that would change a decision) and
   `decision_it_changes` before anything runs. Use the `experiment_key` of earlier runs of the same
   experiment. Count the `triggers` from the project ledger and the decision log, not from memory.
2. Search in at least two phrasings, plus the method or parameter name. Read the hits.
   `seismo ledger search "<question>" --ledger <PL> --format text`
   `seismo ledger search "<method>" --ledger <PL> --outcome failed,looped,superseded,abandoned,unresolved --format text`
   Search the project record too (skill project-memory):
   `seismo kb search "<question>" --index <kb_index> -k 8`, then the same with
   `--filter type=decision-log`. Read each result at its source.
3. Check the plan:
   `seismo ledger check plan_card.yaml --ledger <PL> --escalation-out <run_dir>/escalation.md`
4. Act on the verdict.
   - **revise**: answer every listed entry in `prior_matches` (`id`, `same`: yes, no or partly,
     `what_differs`). Answer every listed pattern in `anti_patterns_checked` (`id`, `how_avoided`):
     read its stop rule in `knowledge/anti_patterns.md`, then obey it or change the plan. Fill the
     missing fields. Check again. If an earlier entry is the same experiment, write `same: yes`.
     A softened answer hides a problem (CONSTITUTION A1).
   - **stop**: launch nothing with this `experiment_key`. Fill the options in `escalation.md`.
     Record it (`entry_type: escalation`; see step 9), propose it in the decision log, tell the PI
     and wait. A PI `decision` entry that answers it unblocks the key and restarts the rerun count.
   - **go** or **go-with-notes**: launch with `--record` added to the check command. This writes a
     `plan` entry, so other sessions see the run. Copy any notes into the run's manifest.
5. Do not change the limits. Only the PI does; pass PI-set values with `--limit key=value` and
   record them in the region config `local_rules`.

## After every run, failed or not

6. Write the result as an `experiment` entry (`references/ledger_schema.md`): link the plan
   (`links.plan`), set `changed_decision` honestly, cite evidence that exists (`path#section`,
   decision ids), and write the `lesson` and an `agent_rule` of the form "before/when X, check Y,
   stop if Z". Use "unknown" where the sources are silent. Then
   `seismo ledger record entry.json --ledger <PL>`.
7. If it repeats an earlier failure, name it in `links.repeated_as` and set `loop_count`.

## When the PI questions a result

8. Record a `pi-doubt` entry at once, with the `quantity` in the PI's words. Then run
   `seismo ledger loops --ledger <PL>`. At the second doubt about one quantity, stop building: only
   plans of kind validation, diagnosis or literature may run (F2, EXP-047).

## At milestones and on resume

9. `seismo ledger loops --ledger <PL>` and `seismo ledger validate --ledger <PL>`. A loop that fails means
   escalate (step 4, stop). If the same experiment appears under two keys, keep one key from now
   on and list the other entry in `links.repeated_as`. Record escalations and PI answers with
   `record` (`entry_type: escalation` or `decision`).

## Rules, with the ledger entries behind them

| rule | ledger |
|---|---|
| Search before every run and write the discriminating prediction first | EXP-123, AP-10 |
| Two runs of one key that changed no decision: stop and escalate | EXP-123, EXP-125, EXP-143 |
| Same inputs and nothing changed: report the earlier result, do not rerun | EXP-028, EXP-110 |
| Second PI doubt about one quantity: stop building; compare with published studies and independent catalogs | EXP-047, EXP-208 |
| Third amendment of one decision: test the shared cause first | EXP-098 |
| Several variants miss one reference alike: look for the shared component | EXP-066, EXP-129 |
| A benchmark missed in three versions, or a fix that worsens another reference: escalate with both numbers | EXP-052, EXP-113 |
| A failed blocking gate, an impossible value, or a workaround whose constraint changed: escalate now | EXP-058, EXP-211, EXP-212 |
| More than about one core-day before external validation or before the cheapest test: stop | EXP-092, EXP-028, EXP-102 |
| A cause stays a candidate until a fix-and-rescore test moves the target | EXP-267, EXP-064 |
| Record every run, failed ones included, with its signal and rule | EXP-202, EXP-123 |
| One shared project ledger; ids from the locked counter, never typed by hand | EXP-220, EXP-285 |
| An escalation's recommendation names its external evidence and marks irreversible options; only the PI adopts | EXP-233, EXP-260, EXP-223 |

The triggers, their checks and the escalation format are in `references/loop_breaker.md`
(tree F). Its numeric limits are proposals, not tested rules.

## Privacy

The shipped ledger and anti-patterns are public-safe. In 51 entries the details are withheld
because they rest on a collaborator's unpublished catalog (50) or on private project records (1). Use their lesson and rule, and never try
to rebuild the details. Label every project entry (`privacy`). Never copy an `internal`,
`private-unpublished` or `copyrighted-private` entry into the plugin, git, a public page or an
outside service. Only the PI decides which project lessons join the shipped ledger.

## Files

- `scripts/ledger.py`: search, show, check, record, loops, validate (tests: `scripts/test_ledger.py`).
- `templates/plan_card.yaml`, `templates/escalation.md`.
- `references/ledger_schema.md`: entry types, fields, outcomes, provenance of the shipped files.
- `references/loop_breaker.md`: tree F triggers and the escalation format.
- `references/anti_pattern_cues.json`: names, stop rules, examples and cues of AP-01..AP-19, used
  by `check`.
- `references/kb_sources.yaml`: sources to add to the project's `seismo kb` config.
- `references/worked_examples.md`: four plans replayed through `check`.
- `../../knowledge/ledger_public.jsonl`, `../../knowledge/anti_patterns.md`.
