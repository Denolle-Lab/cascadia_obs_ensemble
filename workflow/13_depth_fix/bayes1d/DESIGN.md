# bayes1d: design

Transdimensional, hierarchical McMC inversion for a minimum-1D velocity column (Vp and Vp/Vs), hypocentres, station
terms and pick noise, after Ryberg & Haberland (2019, GJI 218, 840-857, doi:10.1093/gji/ggz177; full text read,
sha256 25c79fc0...d4fc9). Stage B1 of the depth-fix study (plan EL-094, experiment key
tomography/offshore-min1d/bayesian-transd-mcmc). Version 0.1.0 (B1), 0.2.0 (B2a), 0.3.0 (L1).

## 1. Scope

One 1D column hung from each station's solid surface (section 4) is shared by every path of one sub-region. The
inversion samples the joint posterior of the column, the hypocentres, one term per station and phase, the term
hyper-parameters and two noise scales. It does not do 3D structure. It is meant to tell which event depths and which
station terms a 1D-plus-terms description of the offshore data can resolve, and with what spread, before any 3D work.

## 2. Target

    p(column, hypocentres, terms, mu, sigma, lambda | picks)
      ~ L(picks | column, hypocentres, terms, lambda) p(column) p(hypocentres) p(terms | mu, sigma) p(mu) p(sigma) p(lambda)

* Column: k nodes (z_i, Vp_i, r_i = Vp_i/Vs_i), 1D Voronoi cells (velocity of the nearest node), z in [0, zmax]
  km below the station surface (zmax = 40). The deepest cell is the half-space; the top cell is continued upward.
* Column prior: k ~ U{1..30}; given k, nodes i.i.d. with z ~ U(0, zmax), Vp | z ~ U(vp_lo(z), vp_hi(z)),
  r | z ~ U(r_lo(z), r_hi(z)); bounds are piecewise linear in depth (the envelope, `model.default_envelope`):
  Vp 1.5-6.5 km/s at 0 km, 1.5-7.5 at 2 km, 2.5-8.5 at 5 km, 4.0-8.8 from 12 km; Vp/Vs 1.45-6.0 at 0 km, 1.45-4.0
  at 2 km, 1.45-2.5 at 5 km, 1.45-2.2 from 12 km. The top allows marine sediment (Vp/Vs up to 6). There is no
  continental Vp(Vs) rule and no Vp/Vs floor other than 1.45. Stage L1 (`model.published_envelope`, PI decision
  D-B180, PQ3) raises the floor to 1.60 at every knot: published oceanic and forearc crust and mantle values lie
  above it (oceanic mantle 1.67-1.71), and marine sediment keeps its high range at the top (upper bounds unchanged).
* Hypocentre prior: uniform in a map box (the events' extent plus a pad) and in depth between the local solid
  surface w(x, y) (GMRT bathymetry/topography, events in the solid Earth) and 40 km below sea level.
* Station terms (section 6), noise (section 7).
* Likelihood: independent Gaussian pick errors, sd = lambda_phase x a-priori pick error. The arrival time of pick j of
  event i at station s is t0_i + T(column, hypocentre_i, s, phase) + tau_(s, phase) + error. The origin time t0_i
  has a flat prior and is integrated out analytically (section 3, row "origin time").

## 3. As in Ryberg & Haberland (2019), and what differs

| Item | R&H 2019 | bayes1d | Why |
|---|---|---|---|
| Column parametrisation | 1D Voronoi nodes (z, Vp, Vp/Vs), number of nodes free | same | |
| Transdimensional, hierarchical | yes (birth, death; noise sampled) | yes | |
| Depth reference of the column | below a common datum; station elevation corrected by z_elev / v_elev of the shallowest node | below each station's own solid surface (seafloor for an OBS, ground for a land station); no elevation correction (section 4) | offshore stations sit at 0.5-3 km depth on sediment: a sea-level datum puts water or empty space in the column |
| Velocity prior | uniform, Vp 2-12 km/s, Vp/Vs 1-2.5, depth-independent | uniform within depth-dependent bounds (section 2) | Vp/Vs of marine sediment is 3-10 and Vp can be 1.5-2 km/s; a 2.5 cap excludes the slow top this study is about |
| Node depth range, k range | 0-200 km, 1-200 | 0-40 km, 1-30 | events are shallower than 40 km bsl; 1-30 is enough for 2-4 real layers plus gradients |
| Forward | 2D FD eikonal (Podvin & Lecomte), 1 km grid, precomputed tables | exact first arrivals in flat layers (direct ray by Newton on tan(angle), head waves on every layer top), vectorised numpy | no grid error; the 1-2 km of the slow top needs exactness, not a 1 km grid. Checked against NonLinLoc Grid2Time, the code family R&H used (section 9) |
| Origin time | the event mean of the P and S residuals is subtracted (profiled) | integrated out analytically with a flat prior (weighted by the pick sds); drawn per sample for output | exact marginal; profiling ignores the origin-time uncertainty in the spread of the other parameters |
| Station corrections | uniform +-5 s, network mean held at zero | hierarchical: tau ~ N(mu_h, sigma_h^2), h = station group x phase; mu_h ~ N(0, 0.3^2) (a soft form of R&H's zero network mean); sigma_h ~ U(0.01, 3) s; gauge for reporting: mean active P term = 0 | partial pooling: well-sampled stations set the spread, thin stations borrow from it; a 2-3 s S delay at a wedge station is allowed (sigma up to 3 s). The near-zero group mean makes the column hold the common near-station delay (section 6). Optional informative prior from measured sediment delays |
| Noise | sigma_P, sigma_S sampled, uniform 0.001-10 s | sd = lambda_phase x a-priori pick error, lambda ~ U(0.05, 20) | keeps the pick-quality weights of the production picks |
| Moves | 7 single-parameter perturbation types, fixed Gaussian widths tuned to 30-40 % acceptance | sweeps: column moves; one vectorised Metropolis step per event; collective shifts of all events; exact Gibbs for (terms, mu) and for sigma; log random walk for lambda. Column moves and shifts integrate the terms out (collapsed) and redraw them. Widths adapted in burn-in only, frozen while sampling. Optional parallel tempering | the terms and a common translation of all events trade off (a ridge); single-parameter moves cross it slowly (section 8) |
| Births | not detailed (Bodin et al. 2012 cited) | Gaussian around the current column at the new depth (Bodin et al. 2012), or from the prior | both checked against the prior (section 9) |
| Start | random model, hypocentres uniform in the box, zero corrections; 200k hypocentre-only steps | random column from the prior (Vp sorted to increase with depth), hypocentres within 20 km of the first-picking station at 0.5-25 km below the local surface, zero terms; a warm stage of hypocentre, shift, term and noise moves only | |
| Chains | 1000 chains x 1M models; the 10 % worst-fitting models removed | 4-8 chains per run, none removed; R-hat (rank-normalised, split) and bulk ESS; a second master seed (seed stability) | removing chains by fit narrows spreads without a stated rule (EXP-090) |

## 4. Depth datums and the station-hung column

Every depth carries a datum:

* event depth z: km below sea level (bsl);
* station surface w_s: km bsl of the solid surface under the sensor. OBS on the seafloor at 0.5-3 km water depth:
  w_s = +0.5 to +3; land station at elevation e km: w_s = -e. The sensor is taken to be on that surface (burial
  depth ignored);
* column depth d: km below the station's own solid surface (bss);
* local surface under an event w(x, y): km bsl (GMRT); depth below the local seafloor = z - w(x, y).

For the path from event i to station s the column is hung from station s: the receiver is at d = 0 and the source at
d = z_i - w_s. Examples: OBS on a 2.9 km deep seafloor, event at 8 km bsl: d = 5.1 km. Land station at 1.0 km
elevation, the same event: d = 9.0 km. Water never enters a path: the column starts at the seafloor and every event is
in the solid Earth.

Consequences, stated so that B2 can test them:

* The same column describes "the first d km below whatever surface the station sits on". A layer boundary fixed in
  depth bsl (the Moho, the top of the slab) appears at different d below stations whose surfaces differ by
  Delta w. Over one OBS network the seafloor varies by several hundred metres to about 1 km; across an OBS-land
  network such as Nootka it varies by up to about 4 km. The terms absorb the near-station part of this; the part
  that depends on distance and source depth goes into the noise or biases depths. B2 includes a one-sided synthetic
  with land stations to measure it.
* Where the event's local seafloor is shallower than the station's, a shallow event can sit above d = 0 in that
  station's column (d < 0). The forward continues the top layer upward (exact for that geometry); the hypocentre
  prior keeps events below their own local surface, not below the station's.
* Groups: terms are pooled per station group (OBS, land) and phase, so the two kinds of surface get separate term
  distributions.
* Output depths are given bsl and below the local seafloor; never below the station.

Map frame: transverse Mercator on WGS-84, scale 1 on a central meridian through the sub-region; scale error 1.2e-4 at
100 km from it. Flat Earth, no Earth-flattening transform (as VELEST-type minimum-1D codes and the production
NonLinLoc grids). Size of the omitted sphericity, from the same forward on the Earth-flattened Kuna 2020 column
(0.1 km sub-layers), flattened minus flat: P -0.006 to -0.013 s at 50 km and -0.020 to -0.046 s at 150 km for sources
2-25 km below the station; S -0.011 to -0.023 s at 50 km and -0.036 to -0.080 s at 150 km. It grows smoothly with
distance, so it biases the column speed slightly rather than adding scatter. Below about 60 km it is under the P pick
errors (0.05-0.15 s); B2 adds an Earth-flattened option for the 150 km paths of B3.

## 5. Forward operator

`forward.first_arrival(tops, v, D, zs, zr)`: minimum over the direct ray and the head waves along the top of every
layer that is faster than everything above it down to the deeper end point, when the distance exceeds the critical
distance. In flat homogeneous layers no other ray arrives first, so this is exact. The direct ray is solved for
t = tan(angle in the fastest traversed layer) by Newton's method from a lower bound (X(t) is increasing and concave,
so the iterates increase to the root). A depth on an interface belongs to the layer below. About 1.3-2 microseconds
per pick on one core (one vectorised call for every pick of the data set).

C backend (`Settings.forward = "c"`, B2a): `bayes1d/_fa.c` is a line-by-line port of the same algorithm (same Newton
start, tolerance and iteration cap, same head-wave rule), compiled with `gcc -O2` without fast-math by
`bayes1d.cforward` into `bayes1d/_cbuild/` under a name carrying the source sha256, and loaded with ctypes. P and S of
all picks are computed in one call. It equals the numpy forward to 1e-13 s (test J0, random columns with low-velocity
zones, sources on interfaces and above the station surface, 0-260 km) and both exact codes at 0-250 km
(`tools/fwdcheck250.py`). With LAPACK Cholesky and triangular solves in the term algebra, one level-sweep of syn50
costs about 18 ms instead of 27 ms in numpy (B1), with the same random-number sequence.

## 6. Station terms

* Hierarchy: tau_a ~ N(mu_h, sigma_h^2), h = (station group, phase); mu_h ~ N(mu0 = 0, s0^2) with s0 = 0.3 s;
  sigma_h ~ U(0.01, 3) s.
* Why s0 is small. A slow layer at the top of the column delays every station's arrivals by nearly the same time
  (rays are close to vertical in it), and so does a common shift of all terms of one phase. With a wide group-mean
  prior (s0 = 2 s, B1 pilots) the synthetic chains settled in different states along this direction: vertical S
  times over the top 10 km up to more than twice the truth, mean S terms seconds below the truth and event depths
  several km too deep, at slightly lower log-likelihood than the chain nearest the truth; they did not mix in 12,000
  sweeps (numbers in the B1 results, not in git). R&H hold the network mean of the corrections at zero, which assigns the common delay to the column (the usual
  minimum-1D convention). bayes1d does the same softly: s0 = 0.3 s lets the group means differ from zero by a few
  tenths of a second (an OBS group and a land group under one column) and leaves each station free to differ from its
  group by up to sigma_h (2-3 s wedge delays). Without a convention or a measurement (the informative option below),
  the split between the column's near-station delay and the mean terms, and the event depths that go with it, are not
  fixed by the picks of syn50.
* Gauge: adding c to every term and subtracting c from every origin time leaves the data unchanged. The prior on mu
  makes the posterior proper; reported terms and origin times use the gauge "mean of the active P terms = 0" applied to
  every sample and to the truth.
* Sampling: (terms, mu) are jointly Gaussian given everything else once the origin times are integrated out, so they
  are drawn exactly (Cholesky of a (n_terms + n_hyper)-square precision). sigma_h is drawn exactly from its truncated
  inverse-gamma conditional.
* Informative option (off by default, so the two can be compared): for a term a with a measured sediment delay,
  tau_a ~ N(m_a - c_a, e_a^2), where m_a is the measured one-way vertical time through the sediment of thickness h_a
  under the station for that phase (for S, 1 / (4 f0) from the H/V resonance f0; or from Ps-P with a Vp/Vs), e_a its
  uncertainty, and c_a the column's own one-way vertical time over 0..h_a. The term is then the sediment time the
  column does not already hold. With h_a = None, m_a is the prior mean of the term itself. Informative terms are not
  linked to mu and sigma, and they fix the gauge. Configure with `"informative": {"<term index>": [m_a, e_a, h_a]}`
  (term index = 2 x station index + phase, 0 = P, 1 = S). Near-vertical incidence is assumed: in sediment with Vp/Vs
  above 3 the S ray is within 9 degrees of vertical (error below 1.3 %); for P in sediment the error can reach 5 %.

## 7. Noise

sd of pick j = lambda_phase x err_j, with err_j the a-priori pick error of the production pick weights;
lambda_P, lambda_S ~ U(0.05, 20), Metropolis log random walk (Hastings factor lambda'/lambda).

## 8. Sampler

One sweep (`Sampler.run`):

1. n_vel column moves (birth, death, node depth, Vp, Vp/Vs; chosen at random each time; a fixed cycle is not a
   reversible kernel). With `collapse_terms` (default) the acceptance ratio uses the target with (terms, mu)
   integrated out analytically, and on acceptance (terms, mu) are drawn from their new conditional. This is a
   Metropolis-Hastings move on the joint target with proposal q(column' | column) p(terms', mu' | column', rest); its
   ratio reduces to the ratio of the collapsed targets. Without it, a column change is judged with the old terms,
   which ties the column to the terms.
2. One vectorised hypocentre move: an independent Metropolis step for every event (the target factorises over events
   given the column, terms and noise), alternating epicentre-plus-depth and depth-only proposals; per-event widths
   adapted in burn-in.
3. n_shift collective shifts: one common vector added to every hypocentre (horizontal and vertical alternately),
   collapsed over the terms as in 1. A common translation of the events changes every station's times nearly
   uniformly over events, which the terms absorb; independent per-event moves cross that ridge slowly. In the B1
   diagnostic with the true column fixed, hypocentres from random starts reached the log-likelihood of the true state
   within about 1,000 sweeps with these moves and stayed well below it after 4,000 sweeps without them.
4. Exact Gibbs draw of (terms, mu); exact draw of each sigma_h; Metropolis on lambda_P and lambda_S.

Warm stage (first n_warm sweeps): steps 2-4 only. Burn-in: everything, widths adapted every 50 sweeps towards 30 %
acceptance. Sampling: widths frozen; every thin-th sweep is stored.

Parallel tempering (`n_temps`, `t_max`): geometric ladder, every level runs the sweep on the likelihood raised to
beta, adjacent levels swap after each sweep (even and odd pairs alternately); samples are taken from beta = 1. With
4 levels up to T = 10 the swap rates were 0-0.03 on syn50 (the problem has about 250 parameters, so a working ladder
needs tens of levels); it is kept as an option and not used by default.

Joint column-and-depth move (`n_joint`, B2a). B1 failed because the column, the depths and the mean terms trade off
along one direction (section 10); single-block moves cross it slowly. The joint move proposes a column change of one
of the five kinds (same proposals as step 1, steps `joint_step_mult` times wider) together with a shift of every event
depth that keeps the picks fitted:

* forward shift dz_f = ridge(column -> column', depths): the linearised weighted least-squares depth shift (origin
  times eliminated per event, term shifts solved jointly, damped by 1/joint_damp_z^2 on dz and by the terms' prior
  precision), with the depth derivatives from a forward difference of `joint_fd` km and the residual change
  T(column', depths) - T(column, depths);
* proposal depths' = depths + dz_f + s * eps, eps ~ N(0, I), s adapted in burn-in (`joint_noise0` at start);
* reverse density: dz_r = ridge(column' -> column, depths'), computed at the proposed state, and
  eps_r = (depths - depths' - dz_r) / s; log q ratio = -|eps_r|^2/2 + |eps|^2/2 (plus the column proposal's own
  ratio, as in step 1). The reverse shift is not minus the forward shift; using it as if it were drops this ratio.
* acceptance on the collapsed target (terms integrated out), terms redrawn on acceptance, as in step 1. A proposal
  that puts any event outside its depth prior is rejected.

Tests J1-J3 (`tests/test_joint.py`) check the move against the prior (likelihood off, all five kinds), against an
exact grid posterior, alone and through the tempering driver, and that a dropped ratio is detected.

B2a ladder (RULES_b2a.md): 20 levels geometric to T = 6, 10 plain column moves and 5 joint moves per level-sweep, swaps
of adjacent levels after every sweep. `fix_column` holds the column at `Sampler.fixed_column` (arm C1); the C2 arm holds
the terms through the informative prior. `run(states0=...)` starts every level from a given state (truth-start ladders).

L1 ladder (bayes1d 0.3.0, RULES_l1.md, PI decision D-B180): the one sampler repair after B2a stage 1. A pilot chose,
by a rule written before it ran, between a 30-40 level ladder to T = 20 and hot levels redrawn from the prior. Replacing
a hot state by a prior draw without an acceptance test does not leave that level's target invariant (unless beta = 0),
so the redraw is an independence Metropolis move of the whole column with the column prior as proposal
(`redraw_move`): on unordered node sets the proposal and prior densities cancel and the acceptance is
min(1, exp(lm' - lm)) at the level's beta, terms integrated out and redrawn as in every collapsed move. It is only
accepted where the likelihood is flat enough, which a ladder to T = 6 does not reach, so it runs on the 40-level
ladder to T = 20, once per sweep at every level with T >= 9 (`n_redraw`, `redraw_t_min`). Checked against an exact grid
posterior at beta = 1 and 0.3, with an acceptance judged at the wrong temperature flagged (tests/test_l1.py).
`level_rng`: one random stream per level and one for the swaps, so that the result does not depend on the order in
which the levels are swept (tested bit for bit): levels can run on separate processes that meet at the swap step.
Each state carries a lineage label through the swaps (round trips counted from the hottest level back to T = 1), and
the final state of every level is returned (`final_states`).

Seeds: numpy SeedSequence(master seed).spawn(n_chains); entropy and spawn keys in manifest.json.
Diagnostics: rank-normalised split R-hat and bulk ESS (Vehtari et al. 2021) on every monitored quantity; acceptance
per move type; time per forward call and per sweep.

## 9. Validation

* Unit tests (`python -m unittest discover -s tests -v`): forward against analytic two-layer and half-space times,
  reciprocity, slope = ray parameter, no head wave on top of a low-velocity zone, rock-continued top, and an
  independent exact 1D code (seismo_agents.locate1d); origin-time marginalisation against numerical integration;
  the Gibbs conditional of (terms, mu) against the explicit linear-Gaussian posterior; Gibbs draws against that
  conditional; the collapsed marginal (log target minus log conditional is the same for every x and equals the
  analytic marginal, at beta = 1 and 0.3, with hierarchical and informative terms); informative prior mean with the
  column vertical time; the sigma update; prior recovery of the reversible jump (likelihood off: k uniform on 1..kmax,
  node depths, Vp and Vp/Vs uniform within their bounds) for prior and Gaussian births; prior recovery of the
  hypocentre move; tempered precision scaling; short end-to-end runs with and without tempering; R-hat and ESS on AR(1)
  chains.
* Forward check (rule G6, `tools/fwdcheck.py`): raw times against NonLinLoc Grid2Time 2D (Podvin-Lecomte finite
  differences, a different family) at h = 0.025 km and Richardson-extrapolated from 0.05/0.025 km, three model classes
  (oceanic Kuna 2020 Blanco column, 0.4 km slow top with Vs 0.40 km/s, wedge column with a 3 s vertical S delay),
  P and S, 0-150 km, sources 0.05-30 km below the station surface; binned by distance and depth.
* Synthetic syn50 (`tools/make_syn.py`, `tools/run_chains.py`, `tools/analyze.py`): rule written before the first
  chain (RULES_syn50.md in the results directory).
* B2a (`tests/test_joint.py`, `tools/fwdcheck250.py`, `tools/b2a_data.py`, `tools/run_b2a.py`): J0 C backend against
  numpy; J1 prior recovery of the joint move with ESS-based z-scores and a detected injected error; J2 joint move
  alone against an exact grid posterior over the whole prior box; J3 the same through the tempering driver. Forward
  check of the C backend at 0-250 km against `seismo forward reference` (sources on an interface excluded there: that
  reference is wrong for them, P-DF3), VB1-A's independent exact code, the numpy forward and Grid2Time, plus every
  syn50 path at the truth. Noise realisations 2 and 3 of syn50 from `SeedSequence([20261210, r])`.

## 10. Known limits

* B1 synthetic verdict: fail (results directory, verdict_syn50.json). With the column, the terms and the depths all
  free, the posterior is wide along one direction: a slower near-surface column, deeper events and lower mean S terms
  fit the picks as well as the truth. Chains started at the true state drift along it within about 2,000 sweeps, all
  depths that miss the truth are too deep, and chains from random starts do not mix along it in 21,000 sweeps (split
  R-hat well above 1.1). Before any real-data use, B2 must (a) add a move along that direction (joint column-and-depth
  proposal) and a tempering ladder that swaps, and (b) constrain the near-surface column independently (measured
  sediment delays through the informative term prior, or a column prior from the published local columns), then pass
  the same rule.

* One column per sub-region: lateral changes (ridge to transform, wedge to plate) are not represented; they go into
  terms and noise. B2/B3 run one column per tectonic unit.
* The station-hung column (section 4) misplaces structure fixed in depth bsl under stations with different surface
  depths.
* Synthetic times from the same forward as the inversion are a self-consistency test; B2 adds a synthetic made with
  NonLinLoc times.
* Flat Earth, straight frame; no anisotropy; first arrivals only (no later phases, no water multiples).
