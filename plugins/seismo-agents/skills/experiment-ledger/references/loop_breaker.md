# Loop-breaker (decision tree F): when to stop iterating and escalate

Adapted from tree F of the distilled decision trees (2026-12-07), with each trigger tied to the
shipped ledger and to the check of `ledger.py check` that evaluates it. Check the triggers before
every run or rerun and at every milestone. If one fires:

1. stop launching runs with that experiment key;
2. draft the escalation (`check --escalation-out`) and fill its options;
3. record it in the project ledger (`entry_type: escalation`) and propose it in the decision log;
4. wait for the PI. Only the PI adopts decisions (EXP-223); record the answer as a `decision` entry.

```
before any run or rerun
 F1 same experiment already in a ledger, nothing material changed? ........ yes -> STOP
 F2 second PI doubt about the same quantity? .............................. yes -> STOP
 F3 third amendment of one decision coming, no shared-cause test? ........ yes -> STOP
 F4 several variants miss one reference by about the same amount? ......... yes -> shared component, STOP
 F5 benchmark missed in three versions, or a fix that worsens another? ... yes -> STOP
 F6 failed blocking gate, impossible value, workaround whose constraint changed? yes -> STOP
 F7 large compute before external validation or before the cheapest test? yes -> STOP
 F8 a root cause named before a fix-and-score test? ....................... yes -> STOP
 otherwise: proceed; record the run and its prediction
```

## F1. Is essentially the same experiment already in a ledger?

Checks `LEDGER_F1_PRIOR` (shipped and project ledgers) and `LEDGER_LOOP` (project ledger, by
`experiment_key`).

- Search first. If the same experiment ran and nothing material changed, do not rerun: report the
  earlier result, or state the new discriminating prediction (EXP-123).
- Stop after two reruns that did not change the decision (proposed limit
  `reruns_without_change = 2`).
- A run with the same inputs as the last run of the key and an empty `what_changed` is the same
  experiment twice: stop.
- Repeats recorded in the Cascadia work: GrowClust3D tested twice, neither time fairly
  on cross-correlation times (EXP-110); depth and model literature gathered seven times with no
  standing table (EXP-202); a tile pilot rerun four times in 17 hours (EXP-123); a model patch
  fixed seven times in one day (EXP-125); Vp/Vs as a fluid indicator tried three times (EXP-143);
  fault surfaces refit three times (EXP-140); about six magnitude hypotheses in sequence (EXP-027).

## F2. Is this the second PI doubt about the same quantity?

Check `LEDGER_F2_PI_DOUBTS` counts `pi-doubt` entries whose `quantity` matches the plan's
`quantities`.

- At the second doubt, stop building. Compare the quantity region by region with published studies
  and independent catalogs, and trace the cause before the next build. A plan of kind
  `validation`, `diagnosis` or `literature` is that comparison and may run (warning only).
- The PI doubted the offshore depths about nine times between 11-23 and 12-07, about six of them
  before the root-cause step (EXP-047). One session cannot see doubts spread over sessions: log
  every doubt in the shared project ledger the moment it is raised.

## F3. Is a decision about to be amended for the third time?

Check `LEDGER_F3_AMENDMENTS` (plan field `triggers.amendments_of_decision`, counted from the
decision log).

- Write down the shared-cause hypothesis and test it before the third amendment (EXP-098).
- The offshore-depth chain had six links (D-B103, D-B085, D-B122, D-B157, D-B159, D-B162), each
  aimed at a symptom before the shared causes (EXP-098).

## F4. Do several variants miss the same independent reference by about the same amount?

Check `LEDGER_F4_SHARED_MISS` (`triggers.variants_missing_same_reference`).

- Look for the shared component first: the forward code, the corrections, the start, or the
  reference itself. Every 3D column arm kept about 14 km of offset to moment-tensor centroids
  (EXP-066, EXP-064).
- Arms that share code are not independent confirmations (EXP-129).

## F5. Single-benchmark chase

Check `LEDGER_F5_BENCHMARK` (`triggers.benchmark_missed_versions`, `fix_worsens_other_reference`).

- A target missed in three versions: stop tuning to it and ask whether the metric can see the
  larger error. The Axial 85 % target was chased through six catalogs and arms while the offshore
  error of tens of km went unscored (EXP-052).
- A fix that moves one benchmark and worsens another targets a symptom (EXP-113). Escalate with
  both numbers.

## F6. Escalate at once

Check `LEDGER_F6_GATE`.

- a failed blocking gate: no registration and no downstream science without a PI exception
  (EXP-058);
- an impossible value: it is a computation error (D-B055; EXP-211, EXP-208);
- a known defect held by a workaround whose constraint has changed or is no longer applied, such as
  a licence or a code freeze (EXP-212).

A plan of kind `diagnosis` that traces the cause may run; nothing builds on it until the PI answers.

## F7. Is large compute planned before external validation?

Check `LEDGER_F7_COMPUTE` (plan fields `cost_core_hours`, `external_validation_done`,
`cheapest_test_done`; proposed limit `big_compute_core_h = 24`, about one core-day).

- Ensembles, full relocations and full amplitude reruns come only after the mean product passes
  its external gates (EXP-092: about 816 of 1,163 tomoDD core-h went into ensembles around an
  unvalidated mean model).
- Run the cheapest test that could change the decision first (EXP-028: a full amplitude rerun
  made magnitudes worse and lost 21 % of events, with no prior test on the largest events; whether
  that test would have shown it is untested. EXP-102: all tiles launched at a copied damping).

## F8. A root cause stays a candidate until fix-and-rescore moves the target metric

Check `LEDGER_F8_ROOT_CAUSE` (`triggers.root_cause_claimed`, `fix_and_score_done`,
`candidate_causes`).

- "No oceanic mantle" was declared the root cause; the arms that fixed it left the moment-tensor
  offset near 14 km (EXP-267, EXP-064). List at least four candidate causes with the signature each
  predicts by station distance and magnitude, and fix and score each on the population that carries
  the bias (AP-13).
- Do not promote the next candidate to the single cause.

## Station-term passes: when to stop (proposed)

No rule existed. Proposed: stop adding station-term passes when the absolute-depth score at the
reference sites stops improving, or when the median depth moves in one direction for two passes in
a row (D-B100, D-B103; EXP-024).

## Escalation format

Template: `templates/escalation.md`.

- One question, with the options, the evidence and the cost of each.
- A recommendation that names the external checks behind it and what would make it wrong. About 65
  of 71 parsed PI answers took the recommended option (EXP-233), so the recommendation is in
  practice the decision.
- Irreversible choices marked as such (EXP-260).
- Agents propose; the PI adopts (EXP-223). The escalation goes into the project ledger and the
  decision log.

## Confidence

High for the triggers: each matches a loop recorded with a count. Medium for the numeric limits
(two reruns, second doubt, third amendment, three versions, one core-day): they are proposals from
the ledgers and were never tested as rules. Only the PI changes them; pass PI-set values with
`--limit key=value` and record them in the region config's `local_rules`.
