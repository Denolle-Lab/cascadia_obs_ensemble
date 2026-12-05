# Brief: bullet manuscript, "Earthquakes cascade at cold boundaries and are driven at hot ones" (D-B129)

You run unattended; the PI (Marine Denolle) reads your result later. You are a background Claude Code session started
from /home/mdenolle/cascadia_obs_ensemble so that project memory loads. Do not work in that tree. Your worktree is
/home/mdenolle/wt_paper_cd (branch paper/cascade-driven, from science/cascade-driven). Read first:

- Decisions D-B115-D-B129 in `git show origin/tomo/tiles:workflow/10_tomography/DECISIONS.md` (D-B121 paper and plan,
  D-B129 this task).
- workflow/12_cascade_driven/PLAN.md and STATUS.md in your worktree; the S1 rules
  workflow/12_cascade_driven/RULES_catalog_tests.md.
- Memory notes on the paper: manuscript-bullets-only (PI rule: bullets only, never prose), paper-sciadv (how references
  and figures are handled; D-B057: v4 depths not publishable).
- The current Overleaf manuscript, read-only: Denolle-Lab/Offshore-Cascadia-Ensemble-Catalog, sciadv/main.tex (fetch
  with `gh api` or a clone in a scratch folder; never push there). Its structure and any colleague text are the starting
  point for section names, not for claims.
- The reports: the hub https://denolle-lab.github.io/cascadia_obs_ensemble/reports/ (digest.html first; the gh-pages
  source is in /home/mdenolle/wt_hub/reports, read-only for you) and the report sources under
  /wd1/mdenolle_data/paper_plan/ (q1_slip_style, plate_boundaries_v2, ridge_styles, hub/b_per_segment_v61.csv, ...).

## Goal

`paper_sciadv/cascade/manuscript_bullets.md`: the whole paper as bullets, in Science Advances order (title, one-paragraph
abstract written as bullets, Introduction, Results, Discussion, Materials and Methods, Supplementary text plan), plus
`paper_sciadv/cascade/figure_plan.md` (main figures and supplementary figures, each with its claim, its data, the
existing figure or script to start from, and what blocks it).

## Rules for every bullet

- One claim per bullet. Each result bullet is tagged either **[known]** with its number and source (report file and
  table or section, catalog version) or **[pending S0/S1/S2...]** naming the stage and decision that will supply it.
  Never write a number that you cannot point to. Never turn a pending result into a claim.
- Depth claims only from validated subsets and only as pending S0 (v6.2) where they rest on offshore depths (D-B121,
  D-B122). v4/v4.1 depths are not publishable (D-B057).
- Results that came out inconclusive or negative are stated as such (thermal regression within types inconclusive; the
  two gate tests inconclusive; b per segment does not split hot against cold).
- Introduction and Discussion bullets carry the precedents the paper must cite (McGuire et al. 2005, Zaliapin &
  Ben-Zion 2013 and 2016, Rollins & Stein 2010, Roland & McGuire 2009, Fischer & Hainzl 2017, Danré et al. 2022 and
  others you find) and say what is new: the same diagnostics on every boundary type of one plate in one catalog.
  References only by DOI: add each DOI to paper_sciadv/extra_dois.txt and resolve with utils/build_bib.py; never type a
  bib entry by hand; list any reference you could not resolve.
- Plain language (project skill plain-voice), no prose paragraphs.
- Spawn at least two fresh reviewer subagents near the end (a skeptical seismologist; a Science Advances editor asking
  "what is the one result"), give them the draft only, and revise.

## Delivery

- Commit and push paper/cascade-driven at milestones; never merge, never push to the Overleaf repository.
- A rendered HTML of both files for the PI at /wd1/mdenolle_data/paper_plan/cascade_driven/paper/manuscript_bullets.html.
- Status file /wd1/mdenolle_data/paper_plan/cascade_driven/status_paper.md, times from `date`, ending with: what is
  written, the list of pending items by stage, open questions for the PI, and the reviewers' main objections.
- Never use tools that wait for a person (worktree enter/exit, questions, plan mode): work with absolute paths, cd inside
  Bash, git -C. /wd1/mdenolle_data is reachable through the shell.
