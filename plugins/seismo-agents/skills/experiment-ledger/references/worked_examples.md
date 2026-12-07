# Worked examples: four plans replayed through `ledger.py check`

Run 2026-12-07 08:02-08:07 PST against the shipped ledger. The plan cards are reconstructions in
generic words of four Cascadia situations; their numbers (core-hours, thresholds) are
illustrations, not project values. Project-ledger entries (EL-...) are synthetic. Reproduce with
`ledger.py check <plan> [--ledger <project ledger>]`.

## 1. An ensemble before the mean model is validated (EXP-092)

Plan: 100-member Bayesian ensemble around the current model; 400 core-h;
`external_validation_done: false`; cheapest test (10-member synthetic coverage pilot) not done.

| check | status | message (short) |
|---|---|---|
| LEDGER_F7_COMPUTE | fail, critical | 400 core-h before the product passed its external gates |
| LEDGER_F1_PRIOR | fail | answer EXP-090, EXP-089, EXP-115, EXP-092 |
| LEDGER_ANTI_PATTERNS | fail | answer AP-01, AP-02, AP-03, AP-04, AP-06, AP-09, AP-10, AP-17 |

Verdict: **stop**. Top hits: EXP-090 (ensemble failed its calibration gate, passed by inflating
spreads), EXP-089 (robustness inversions never run), EXP-115 (prior lacked the structural
alternative), EXP-092 (three ensemble runs before the mean was validated). What to do: validate
the mean model against external references (tree C of the decision trees), then plan the ensemble
with structurally different start families (EXP-115), after a 10-member coverage pilot (EXP-090).

## 2. A full rerun to test one hypothesis (EXP-028)

Plan: rerun all amplitudes with a 0.5 Hz high-pass to fix large-magnitude saturation; 300 core-h;
cheapest test (rerun the 100 largest Mw-matched events) not done.

| check | status | message (short) |
|---|---|---|
| LEDGER_F7_COMPUTE | fail, critical | 300 core-h before the cheapest test |
| LEDGER_F1_PRIOR | fail | answer EXP-028 |
| LEDGER_ANTI_PATTERNS | fail | answer AP-02, AP-17 |

Verdict: **stop**. EXP-028 is the top hit: the same rerun was made before and made magnitudes worse
(offset -0.11 to -0.33) and lost 21 % of events. If nothing differs, report EXP-028 instead of
rerunning. If something differs, run the 100-event test first.

## 3. A pilot rerun for the third time (EXP-123)

Project ledger: EL-001 and EL-002, two rounds of a four-arm tile pilot with the same key, each
`failed` with `changed_decision: false` (each round found a new defect). Plan: round 3 with
origin times refit.

| check | status | message (short) |
|---|---|---|
| LEDGER_LOOP | fail, critical | 2 earlier runs did not change the decision (EL-001, EL-002) |
| LEDGER_F7_COMPUTE | fail, critical | 40 core-h before the product passed its external gates |
| LEDGER_F1_PRIOR | fail | answer EL-002, EL-001, EXP-123 |

Verdict: **stop**; `ledger.py loops` also reports the key as a loop. EXP-123's rule: before a
multi-arm pilot, check forward times against exact 1D or an independent code, origin-time
consistency with the picks and the start construction; launch arms only when all three pass. The
escalation asks the PI to choose between those three checks first and another round. After the PI's
`decision` entry, the rerun count restarts.

## 4. A new build after the PI doubted the same quantity twice (EXP-047)

Project ledger: two `pi-doubt` entries, quantity "offshore depth". Plan: build catalog c2.0 in a
new model with new station terms, aimed at the Axial depth target; cheap test done; 20 core-h.

| check | status | message (short) |
|---|---|---|
| LEDGER_F2_PI_DOUBTS | fail, critical | 2 PI doubts: stop building; compare with published studies and independent catalogs |
| LEDGER_F1_PRIOR | fail | answer EXP-052, EXP-099, EXP-047, EXP-226, EXP-025 |
| LEDGER_ANTI_PATTERNS | fail | answer AP-01, AP-02, AP-03, AP-05, AP-11, AP-19 |

Verdict: **stop**. The hits name the Cascadia loop itself: the Axial target chased through six
catalogs (EXP-052), unresolved offshore columns left at the start model in six versions (EXP-099),
and nine PI doubts (EXP-047). The same plan written as `kind: diagnosis` (compare offshore depths
region by region with published studies) gets only a warning from F2 and may run.
