# bayes1d

Transdimensional, hierarchical McMC minimum-1D inversion (column Vp and Vp/Vs hung from each station's solid surface,
hypocentres, hierarchical station terms per station and phase, pick-noise scales), after Ryberg & Haberland (2019).
Design, datums and the differences from the paper: [DESIGN.md](DESIGN.md).

Pure numpy (no numba). Environment used for B1:

    PY=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/bin/python
    export LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/lib
    cd workflow/13_depth_fix/bayes1d

Run every process at `nice -n 15`; the runner pins BLAS to one thread per process.

## Tests

    nice -n 15 $PY -m unittest discover -s tests -v          # about 1 min on one core

## Forward check (rule G6)

Raw first-arrival times against NonLinLoc Grid2Time 2D (needs the NonLinLoc binaries; path inside the script) and
the exact 1D code of the seismo-agents plugin, three model classes, P and S:

    nice -n 15 $PY tools/fwdcheck.py --out <results>/B/forward_check --work /wd4/mdenolle_depthfix/B/fwd_nll \
        --nproc 6 --h 0.05,0.025

Writes table.csv, summary.csv, forward_check_summary.csv, vertical_delays.csv, compare/<model>/<reference>/ and the
combined checks/forward/forward_check.json next to the output directory.

## Synthetic syn50

    B=/wd4/mdenolle_depthfix/B/syn50
    # 1. data: 50 events of tile t09_24 with their real station-phase sets (geometry only), truth column, terms, noise
    nice -n 15 $PY tools/make_syn.py --tile t09_24 --n-events 50 --years 2012,2013 --min-picks 12 --min-s 4 \
        --truth oceanic_kuna2020 --wedge 3 --seed 20261208 --out $B/data
    # 2. chains (detached; one process per chain; DONE marker when finished)
    echo '{"s0": 0.3, "settings": {"n_vel": 20}}' > $B/main.cfg.json
    # B1 main runs: --chains 6 --nproc 6 --warm 500 --burn 5500 --samp 15000 --thin 15, seeds 1208 and 2412
    setsid nohup nice -n 15 $PY tools/run_chains.py --data $B/data/dataset.npz --out $B/<run> --chains 6 --nproc 6 \
        --warm 500 --burn 5500 --samp 15000 --thin 15 --seed <master seed> --config $B/main.cfg.json \
        > <log> 2>&1 < /dev/null &
    # timing only
    $PY tools/run_chains.py --data $B/data/dataset.npz --out /tmp/x --config $B/main.cfg.json --time-test 200
    # 3. diagnostics, coverage against the truth, figures
    nice -n 15 $PY tools/analyze.py --run $B/<run> --data $B/data/dataset.npz --truth $B/data/truth.json \
        --out <results>/B/syn50/<run> --label <run> --figs

The synthetic data carry the geometry of a private pick set: keep them, and every number derived from them, out of
git and public pages.

## Stage L1 (ladder repair, RULES_l1.md)

    # one ladder: arm A0 or C2, realisation, run 0|1, start truth|random (40 levels to T = 20, prior redraws at T >= 9,
    # Vp/Vs floor 1.60); detached, one process per ladder, nice 15
    $PY tools/run_l1.py --data <dataset.npz> --truth <truth.json> --arm A0 --realisation 3 --run 0 --start random \
        --out <chains dir>
    # pilot ladders and the prior-redraw acceptance at the hot levels
    $PY tools/run_l1.py ... --pilot --warm 100 --burn 700 --samp 0
    $PY tools/l1_pilot.py --chain <chains dir>/pilot_<arm>_r<r>/chain_1 --n-draws 1000 --n-hot 3 --out <prefix>
    # the paired truth-start/random-start rule, cost table and figure (--calibration: the B2a stage 1 chains)
    $PY tools/score_l1.py --chains <chains dir> --arms A0:3,C2:1 --out <results> --truth <truth.json> --rules RULES_l1.md
    # per level-sweep cost against events, picks and terms (replicated synthetic data sets, timing only)
    $PY tools/time_l1.py --data <dataset.npz> --truth <truth.json> --out <csv>

## Configuration

`run_chains.py --config file.json` overrides the defaults of `DEFAULT_CFG` (envelope, zmax, kmin, kmax, ev_zmax_bsl,
min_bsf, mu0, s0, sig_lo, sig_hi, lam_lo, lam_hi, informative, settings). `settings` takes any field of
`sampler.Settings` (n_vel, move_probs, collapse_terms, n_shift, step sizes, n_temps, t_max, start ranges). The default
group-mean term prior sd is s0 = 0.3 s (DESIGN.md section 6; the B1 pilots used 2 s). The
informative term prior from measured sediment delays is `"informative": {"<2 x station index + phase>": [m, e, h]}`
(DESIGN.md section 6); the default is none.
