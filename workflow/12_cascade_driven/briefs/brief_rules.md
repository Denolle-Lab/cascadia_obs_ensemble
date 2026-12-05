# Brief: pre-registration rules for the catalog tests (stage S1, decision D-B123)

You run unattended: the PI (Marine Denolle) closed the laptop on 2026-12-05 and reads your results later. You are a
background Claude Code session started from /home/mdenolle/cascadia_obs_ensemble so that project memory loads. Do not
work in that tree; work in /home/mdenolle/wt_cascade (branch science/cascade-driven, already checked out there). Read
first:

- Decisions D-B115-D-B125 in `git show origin/tomo/tiles:workflow/10_tomography/DECISIONS.md`.
- The plan: /home/mdenolle/wt_cascade/workflow/12_cascade_driven/PLAN.md (sections 1-2 and S1).
- How earlier rules were written and run: Q1 pre-registration in /wd1/mdenolle_data/paper_plan/q1_slip_style/RESUME.md
  and report_q1.html, code in workflow/11_paper_plan/ (this branch descends from science/q1-slip-style);
  gate rules on branches science/ngeo-gorda-depths (RULES.md, fbdd4c77) and science/ngeo-blanco-bends (ddb13e26).
- Catalog and families: /wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv,
  /wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters/ (families_zbz_v61.csv, events_zbz_v61.csv.gz), plate
  boundaries v2 segments (D-B117; pb_common.py, events_segments_v61.parquet under /wd1/mdenolle_data/paper_plan).

## Goal

`workflow/12_cascade_driven/RULES_catalog_tests.md`, adversarially reviewed and committed, plus a synthetic study that
gives power and false-positive rates for each test, plus a runner for the real-data run that is ready but not run.

## What the rules must fix before any real-data statistic

- Hypotheses H-cascade and H-driven (PLAN.md section 2) in testable form, with the D-B115 hot and cold groups.
- What is already known and cannot confirm them (PLAN.md section 1; Q1 numbers; b per segment from Q1 is descriptive
  only).
- Event set: catalog v6.2 primary (being built by another session; not yet available), v6.1 as sensitivity; tiers,
  event flags, Mount St Helens analog flags, magnitude completeness method and a uniform Mc per group.
- T1 forced fraction: the non-stationary ETAS form (temporal or space-time, how the time-varying background is
  estimated, e.g. Kumazawa & Ogata 2013, Marsan et al. 2013, Hainzl et al. 2013), per group and per segment, and the
  quantity compared.
- T2 foreshock excess: mainshock selection, space-time windows, ETAS simulation null fitted per group (McGuire et
  al. 2005 design), transforms (Blanco, Mendocino) first.
- T3 effective stress drop of sequences (Fischer & Hainzl 2017): cluster size with location error removed,
  magnitude-to-moment conversion for small ML (curvature of ML-Mw at small magnitude) and its uncertainty, the
  single-event reference range.
- T4 magnitude-time structure: Båth difference, normalized time of the largest event, moment fraction before it.
- Statistics: group contrasts with block bootstrap over segments, multiple-comparison correction, the decision table
  (supports H-cascade and H-driven / one / neither / reversed), falsification rules, controls (Mc, magnitude type,
  location error, clustering thresholds, catalog version, with and without the largest sequences such as the 2014
  M6.8 Gorda sequence and the 2015 Axial eruption).

## Steps

1. Counts-only inventory (allowed, as in the gates): events per segment above candidate Mc, number of mainshocks
   available for T2, family sizes. No T1-T4 statistic on real data, on v6.1 or v6.2.
2. Draft the rules. Then spawn at least three fresh reviewer subagents with different lenses (statistics of point
   processes; seismology of swarms and transforms; circularity and what is already known) and give them the draft,
   not your conclusions. Revise.
3. Commit RULES_catalog_tests.md with a timestamp in the message (from `date`) and push science/cascade-driven.
4. Synthetic study (code in workflow/12_cascade_driven/, outputs /wd1/mdenolle_data/paper_plan/cascade_driven/s1/):
   ETAS catalogs at the observed rates, Mc and location errors, with and without planted forcing (bursts of
   background rate, migrating diffusive forcing, aseismic-slip-like linear fronts); run the exact test code; report
   power and false-positive rates per test. If a test has no power, change the rules only before real data are
   touched, as a logged amendment committed before step 5.
5. Runner `workflow/12_cascade_driven/run_s1.sh` that runs the tests on a catalog path given as an argument. Do not
   run it on real data: the PI approves the rules first and v6.2 must pass its acceptance (G0).
6. A short HTML page for the PI: what the rules say in plain words, the power table, the open choices. Save it to
   /wd1/mdenolle_data/paper_plan/cascade_driven/s1/rules_summary.html and publish a copy to the hub as
   reports/cascade_rules.html with a one-line entry in reports/index.html under the paper storyline. gh-pages is
   public: fetch, rebase on origin/gh-pages, push under `flock /wd1/mdenolle_data/tomo_v1/publish.lock`; another
   session is restructuring the hub, so re-read index.html right before you edit it and change only your line.

## Rules

- Proposed decisions only in your range D-B140-D-B149, written in the rules file or a note; the PI adopts them.
- Status file /wd1/mdenolle_data/paper_plan/cascade_driven/status_rules.md, updated at every step change, times
  from `date`. Commit and push at milestones; never merge to main; nothing to Zenodo.
- Plain language in all prose (project skill plain-voice).
- When done, the status file ends with what is committed, the power table, open questions for the PI, and the one
  command for the real-data run.
