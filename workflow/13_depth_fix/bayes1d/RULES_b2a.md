# B2a stage 1 rules (written before any B2a chain)

Written 2026-12-10 10:37 PST (from `date`) by the tomography agent of the depth-fix study (track B, author of B1).
Plan card plans/B2a_stage1.yaml (ledger plan EL-188), run under the PI decision D-B175, Q6 option B (ledger EL-181,
answering escalation EL-129): B2a staged; this file covers stage 1 only. DRAFT/TEST RUN: the region config
(regions/cascadia.yaml of the seismo-agents plugin) has `signed_off: null`; nothing here is a production run.
Rules only: no picks, hypocentres or other private data are in this file. Data, chains, levels and tables stay in the
private run folder (B/b2a_stage1/) and on /wd4.

Changes after the first score are allowed only with the PI and are labelled deviations. Chains are never dropped,
shortened, extended or re-run after a score is seen; spreads are never inflated (EXP-090).

## 1. What is unchanged

- The syn50 pass rule `B/syn50/RULES_syn50.md`, sha256
  `aa1b8f07b97401eb003799483f15c8bd87056f1692d1165c4c4e0ff2b8b87527` (checked against
  `B/syn50/RULES_syn50.sha256` before this file was written). It is applied to every arm and noise realisation as
  B1 applied it to its runs (section 5).
- The syn50 truth (Kuna 2020 Blanco column, true hypocentres, terms, origin times; `truth.json` md5
  `7befe6a80e61063bd6e452fcc0ef70f6`) and geometry. Priors and settings not named below are those of the B1 main runs
  (`main.cfg.json`: s0 = 0.3 s, `n_vel` 20 replaced below; default envelope, zmax 40 km, k 1-30, depth bound 40 km bsl).

## 2. Data: three noise realisations of one truth

| realisation | data set | md5 of dataset.npz |
|---|---|---|
| 1 | the B1 data set (`syn50/data/dataset.npz`) | `78ed271837170ba69d4073541d287eb6` |
| 2 | `tools/b2a_data.py`, noise from `default_rng(SeedSequence([20261210, 2]))` | `0f585d322a1df4d804cd2d627f7d0089` |
| 3 | same, `SeedSequence([20261210, 3])` | `5c08b4493d375cb77a69506132be97ca` |

Realisations 2 and 3 use the noise-free times of the truth (same forward, terms and origin-time offsets as B1) plus
N(0, err^2) noise with the production a-priori errors. Realisation 1's noise is reproduced from its truth by the same
code (sd/err 0.96 P, 1.04 S; VB1-B: 0.96).

## 3. Arms (all on every realisation)

| arm | what is free | what is held |
|---|---|---|
| A0 | column, hypocentres, terms, hyper-parameters, noise scales (sampler fix only) | nothing |
| C1 | hypocentres, terms, hyper-parameters, noise scales | column at the truth (no column or joint moves) |
| C2 | column, hypocentres, hyper-means, noise scales | every active term at its true value by an informative prior N(tau_true, 0.005^2) s (VB1-B `termfix`) |

## 4. Sampler and chains (every arm)

- Code: bayes1d at the commit that follows this file (joint column-and-depth move, C forward backend); version and
  commit in each run's manifest. The C forward must equal the numpy forward to 1e-9 s (tests) and pass the forward
  check of step 3 of the card (`tools/fwdcheck250.py`) before any chain is scored.
- Per sweep and level: 10 plain column moves, 5 joint column-and-depth moves (kinds birth, death, move, Vp, Vp/Vs with
  equal probability; depth of every event moved along the linearised ridge of the column change plus Gaussian noise,
  exact reverse density; DESIGN.md section 8), 1 hypocentre move, 2 collective shifts, exact Gibbs draws of the terms
  and hyper-parameters, the noise-scale move. C1: no column and no joint moves.
- Tempering: 20 levels, geometric ladder from T = 1 to T = 6 (beta_j = 6^(-j/19)), adjacent swaps after every sweep
  (even and odd pairs alternately). Samples only from T = 1.
- Starts: a truth-start ladder starts every level at the true state (true column, hypocentres, terms; group means and
  spreads of the true terms; lambda 1). A random-start ladder starts every level at its own random state (column from
  the prior, or the true column in C1; hypocentres within 20 km of the first-picking station, 0.5-25 km below the local
  surface; terms 0; lambda 2; spreads 0.5).
- Per arm and realisation: two runs (a, b) with different seeds, each run = 1 truth-start + 1 random-start ladder.
  3 arms x 3 realisations x 4 = 36 ladders. Seeds: `SeedSequence([20261210, arm, realisation, run, start])` with
  arm 0 = A0, 1 = C1, 2 = C2; run 0 = a, 1 = b; start 0 = truth, 1 = random.
- Length of every ladder: 200 warm sweeps (no column or joint moves), 2,800 burn-in sweeps (step sizes adapted),
  4,000 sampled sweeps (step sizes frozen), thin 10: 400 draws at T = 1. Post-burn-in = the 400 sampled draws.
- Order: the 12 A0 ladders first, then C2 and C1. Budget 25 core-h for the whole stage (code, tests, forward check and
  chains): ladders still running when it is reached are stopped and reported as incomplete; an incomplete ladder cannot
  be read (it counts as not in band, section 6).

## 5. RULES_syn50 per arm and realisation

- Criteria 1-5 of RULES_syn50.md are computed per run (its 2 chains pooled) with `tools/analyze.py`, as for B1's mainA
  and mainB; criterion 6 compares run a with run b (same verdict on 1-5; median depths within 0.25 km for >= 45 of 50
  events).
- Verdict per arm and realisation: PASS if both runs pass criteria 1-5 and criterion 6 passes; FAIL otherwise, with
  the failed items listed.
- Quantities held at the truth in a control arm are reported as "held" and are not scored: in C1 criterion 4 (column)
  and the R-hat/ESS of the column quantities (k, Vp and Vs at fixed depths, vertical times); in C2 criterion 3 (terms)
  and the R-hat/ESS of the terms and term hyper-parameters. Every other item of criteria 1-6 applies.
- Also reported per arm and realisation (diagnostics, no verdict): criteria 1-5 on the 4 chains pooled; depth coverage
  counts per run and pooled; deep and shallow misses.

## 6. Likelihood band (per chain)

- For each ladder (chain), m = median of its 400 post-burn-in log-likelihood draws at T = 1 (the stored value, origin
  times integrated out, at the chain's own noise scales).
- Band of realisation r: [L*_r - p/2 - 3 sqrt(p/2), L*_r - p/2 + 3 sqrt(p/2)] with p = 212 and L*_r the truth level:
  the maximum log-likelihood with the column fixed at the truth and the 50 hypocentres, the active terms and the origin
  times maximised, lambda = 1, computed with VB1-A's independent forward and likelihood code
  (`B/verify_A/scripts/va_profile.py`, mode truecol, through `B/b2a_stage1/scripts/truth_level.py`). The three values
  were computed before this file and are stored in `B/b2a_stage1/truth_levels.json`, sha256
  `a931e2149f3a09b14305c72b3e91de9ad8a4a0f4fd1f7db461e295cf62999bd6` (realisation 1 reproduces VB1-A's value to 1e-6).
- A chain is "in band" if m lies in the band of its realisation; otherwise it is "stuck" (below or above), reported
  with its arm, realisation, run and start, never dropped. An incomplete chain is "not readable" and is not in band.
- R-hat <= 1.10 (rank-normalised split R-hat, every monitored quantity of RULES_syn50 criterion 1) is reported per run
  and on the 4 chains pooled, with the number of quantities above 1.10.

## 7. Stage-2 entry rule

Stage 2 (constraint arms, its own card) may be proposed only if every one of the 36 stage-1 chains is in band. If any
chain is stuck or not readable, stage 2 does not run and the sampler result goes to the PI through the study lead.
This rule reads only the band; R-hat and the RULES_syn50 verdicts are reported beside it.

## 8. Prediction (plan card), scored after the run

| element | scored as |
|---|---|
| P1: A0 removes the stuck chains | all 12 A0 chains in band and R-hat <= 1.10 on every monitored quantity in both runs of every realisation |
| P2: A0 keeps a median depth drift of +1 to +2 km | per realisation: median over the 50 events of (pooled posterior median depth - true depth) in [1.0, 2.0] km; true if on >= 2 of 3 realisations |
| P3: A0 fails coverage on >= 2 of 3 realisations | RULES_syn50 criterion 2 fails (either run below 45 of 50) on >= 2 realisations |
| P4: C1 and C2 cover 45-50 of 50 | pooled 4-chain depth coverage count in [45, 50] on each realisation, for C1 and for C2 (6 counts) |

Each element is true or false with its numbers; the prediction is reported element by element, not as one verdict.

## 9. Reported beside the verdicts (no verdict attached)

Acceptance per move type (plain, joint, hypocentre, shifts, noise) at T = 1 and per level; swap acceptance per
adjacent pair; median depth drift per chain; the share of each chain's draws below its band; the prior predictive of
the vertical S time 0-10 km below the station surface and of depth below the local seafloor (100,000 i.i.d. draws from
the column and hypocentre priors) next to the posterior of each arm; VB1-A's equal-fit profile (truth column to the
mainA/1/140 column, `B/verify_A/tables/profile_summary.csv`) next to the A0 posterior (vertical S, median depth offset,
log-likelihood).

## 10. Gates before any chain is scored

1. Toy checks of the joint move (`tests/test_joint.py`): prior recovery with the likelihood off (z-scores of the prior
   expectations below 4) and an injected wrong proposal ratio flagged by the same statistic; a known posterior on a grid
   reproduced by joint moves alone and through the tempering driver (means within 4 Monte Carlo errors, sd within 10 %).
2. The full unit-test suite passes.
3. Forward check (step 3 of the card): bayes1d's C forward against `seismo forward reference` (exact layered; sources
   placed off layer interfaces because of the plugin's on-interface defect P-DF3), against VB1-A's own exact code on
   every syn50 path, and against NonLinLoc Grid2Time 2D (another algorithm family) at 0-250 km, P and S, three model
   classes (oceanic Kuna 2020, thin slow top, wedge). Pass: median and p95 within `seismo forward compare` defaults, no
   distance or depth trend beyond the bias tolerance, and max |dt| <= 1e-5 s against the exact codes.
A failed gate stops the stage before any chain.
