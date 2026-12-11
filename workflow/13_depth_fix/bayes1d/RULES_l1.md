# L1 rules: one ladder repair, checked once on syn50 (written before any L1 ladder ran)

Written 2026-12-11 by the tomography agent of the depth-fix study (track B), stage L1, plan EL-245, under PI decision
D-B180 (2026-12-11 05:58 PST). Time of writing and commit: see git and the run folder's NOTES_L1.md (from `date`).
DRAFT/TEST RUN: the region config has `signed_off: null`. Rules only: no picks, hypocentres, chain results or other
numbers from syn50 are in this file (they stay in the private run folder L1/ and on /wd4). It replaces the likelihood
band of D-B175 (RULES_b2a.md section 6) by a paired comparison of truth-start and random-start ladders. Changes after
the first score only with the PI, labelled as deviations. Ladders are never dropped, shortened, extended or rerun
after a score is seen.

## 1. The repair (one), and what is unchanged

- **Ladder form, chosen by the pilot** (`L1/pilot/PILOT_RULE.md`, sha256 `d88cef73...d38ec8b8`, written before the two
  pilot ladders): the mean acceptance of a prior redraw of the column at T = 20 reached the rule's 0.01 in both
  pilots, so the form is **hot levels redrawn from the prior**. Its valid form is an independence Metropolis move of
  the column with the prior as proposal (`Sampler.redraw_move`); a plain reset of a hot level would change the T = 1
  target. Gap in the pilot rule, filled here before any L1 ladder: it did not name the ladder that carries the
  redraws. The redraw is only accepted where the tempered likelihood is nearly flat, which the stage-1 ladder (T <= 6)
  does not reach (pilot tables), so it runs on the 40-level ladder to T = 20 that the pilot rule set by cost, with one
  redraw per sweep at every level with T >= 9 (levels 29-39, where the measured acceptance reached 0.01 in both
  pilots at most levels). This is one repair of the tempering ladder, not a second sampler change.
- **Prior** (D-B180, PQ3): `published_envelope`, the B1 envelope with the Vp/Vs floor 1.60 at every knot (was 1.45);
  Vp bounds and Vp/Vs upper bounds (sediment up to 6 at the top) unchanged. The syn50 truth lies inside it (checked
  by `run_l1.py` for every truth-start ladder).
- **Unchanged from B2a stage 1:** the syn50 truth and data sets, s0 = 0.3 s, zmax 40 km, k 1-30, hypocentre bound
  40 km bsl, 10 plain and 5 joint column moves, 1 hypocentre move, 2 collective shifts, exact Gibbs draws of terms and
  hyper-parameters, the noise move, adjacent swaps after every sweep, samples from T = 1 only, the C forward. C2 holds
  every active term at its true value by N(tau_true, 0.005^2) s.
- **Code:** bayes1d 0.3.0 at commit a121a037, the commit before this file (one stream per level, `level_rng`; lineage and round trips;
  final state of every level saved). Unit tests pass at that commit, the redraw checked against an exact grid
  posterior at beta 1 and 0.3 with an injected wrong temperature flagged.

## 2. Runs

| item | value |
|---|---|
| arms | A0 on realisation 3 (largest stage-1 A0 random-minus-truth median depth drift, mean of runs a and b, `B/b2a_stage1/tables/band_per_chain.csv`); C2 on realisation 1 (the C2 r1a case of D-B180) |
| ladders per arm | runs a, b x starts truth, random = 4; 8 in total, all launched together |
| seeds | `SeedSequence([20261211, arm, realisation, run, start])`, arm 0 = A0, 2 = C2; run 0 = a, 1 = b; start 0 = truth, 1 = random |
| length | 200 warm, 2,800 burn-in, 4,000 sampled sweeps, thin 10: 400 draws at T = 1 (as stage 1). The plan card's 16,000 is stage 1 plus VB2a-B's continuation; the brief says "sweeps as in stage 1", and 16,000 would exceed the cap |
| compute | 12 core-h cap for all of L1; 8 processes, nice 15, one BLAS thread each. A watcher stops the ladders when the running total reaches the ladder budget; a stopped ladder is incomplete |

## 3. Quantities (each ladder, its 400 draws at T = 1)

D, the depth of each of the 50 events; V, the vertical S time 0-10 km below the station surface; CS and CP, the vertical
S and P times over 2-12 km below the station surface (the column at the event depths); F, the mean log-likelihood of
the coldest quarter of the levels (levels 0-9), from the level trace of the sampled sweeps (the fit per level).

## 4. Statistics and reading (`tools/score_l1.py`)

- Width w: the median over the 4 ladders of each ladder's own 68 % half-width (for D per event, s_e; L = median s_e).
  Within-ladder widths, because random-start ladders that remember different starts inflate a pooled width.
- Offset: (mean of the 2 random-start ladder medians) minus (mean of the 2 truth-start ladder medians); for D the
  median over events of the per-event offsets. Pair offsets: the 4 between-start differences (random x minus truth y);
  for D each is the median over events.
- n_far: events whose offset exceeds s_e (the start moves the depth by more than its location error, D-B179).
  n_far_same: the larger count over the 2 same-start pairs of events with |difference| / sqrt 2 > s_e.
- Reading per quantity:
  - **same**: |offset| <= 0.5 w and (D) n_far <= 5;
  - **start memory**: |offset| > 0.5 w and the 4 pair offsets share its sign; or (D) n_far > 5 and n_far > n_far_same;
  - **shared spread**: otherwise. The ladders differ, but not by start: a ridge that both starts enter, read as
    posterior width (pooled 4-ladder intervals), not as start memory. It sets the B3 length (section 6).

## 5. Verdict per arm, and the stop

- **start memory stays** if any of D, V, CS, CP, F reads "start memory", or if any ladder of the arm is incomplete
  (then the arm cannot show that the start is forgotten). Otherwise **no start memory**.
- If the verdict is "start memory stays" in either arm: stop and report (D-B180). Nothing more runs.
- Size and power, per quantity, from a synthetic study with AR(1) ladders of 400 draws (no syn50 input; the script and
  its table are in the run folder): with no start effect the reading says "start memory" with probability 0.23, 0.13,
  0.04 and 0.001 at an ESS per ladder of 5, 10, 20 and 50; an offset of one within-ladder width is read as start memory
  with probability 0.81, 0.93, 0.98 and 1.00. Below an ESS of about 20 per ladder, a "start memory" reading can come
  from slow mixing alone; the ESS is reported beside every reading and does not change the verdict: a sampler that
  mixes that slowly has not shown that its start is forgotten.
- Sensitivity on known cases, before this file was committed: the rule was applied to the B2a stage-1 chains (C2:
  start memory per VB2a-A and VB2a-B, positive control; C1: none, negative control); result in the private
  `L1/tables/calibration_stage1.csv`. A first draft (pooled widths, and a condition that the offset exceed the
  same-start scatter) was replaced by sections 3-4 after that check, because random-start ladders that remember
  different starts inflate both.

## 6. Reported beside the verdict (no verdict attached)

ESS per ladder of each quantity; depth R-hat above 1.10 on between-start and on same-start ladder pairs (VB2a-A N1b);
swap rate per adjacent pair; round trips; redraw acceptance per level; the depth offset of every ladder against the
synthetic truth (context only, not part of the rule). B3 length: sampled sweeps for an ESS of 100 per ladder of the
event-median depth and of V in A0, 4,000 x 100 / ESS, plus 3,000 warm and burn-in, beside D-B180's 30,000.

## 7. Cost (measured, for the B3 projection)

CPU core-h per ladder (getrusage of each ladder process); per level-sweep and per pick and level-sweep; the time tests of
`tools/time_l1.py` (CPU per sweep against events, picks, terms and nodes). B3 projection per ladder: levels x sweeps x
(the L1 cost per level-sweep scaled by the time-test ratio between the B3 size and the syn50 size), for about 500
events and 10,000 picks and for 200 events and 4,000 picks, at 30,000 sweeps and at the length of section 6; B3 total
= 2 tiles x 2 seeds; wall time on one process and with the 40 levels on separate processes. Assumptions stated.

## 8. Prediction (plan card EL-245), scored after the verdict

| element | scored as |
|---|---|
| P1: C2, the repaired ladder removes start memory | C2 verdict "no start memory" |
| P2: A0, start memory shrinks but a ridge stays as width shared by both starts | A0 verdict "no start memory" with at least one of D, V, CS read "shared spread" |
| P3: a 35-level ladder costs 1.6-2 x the 20-level stage-1 ladder | measured mean core-h per L1 ladder x 35/40, divided by the stage-1 A0 core-h per ladder (B2a notes), in [1.6, 2.0] |
