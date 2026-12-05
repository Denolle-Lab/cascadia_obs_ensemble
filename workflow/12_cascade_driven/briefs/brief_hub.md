# Brief: reports hub, names and science first (decision D-B124)

You run unattended: the PI (Marine Denolle) closed the laptop on 2026-12-05 and reads your results later. You are a
background Claude Code session started from /home/mdenolle/cascadia_obs_ensemble so that project memory loads. Do not
work in that tree. Read first: decision D-B124 (and D-B121) in
`git show origin/tomo/tiles:workflow/10_tomography/DECISIONS.md`, and the plan
/home/mdenolle/wt_cascade/workflow/12_cascade_driven/PLAN.md.

The PI's words: "fix the reports and label them with some names. The reports also have wonderful figures, but
probably too much of engineering testing instead of trying to extract the more important information from it
(e.g., the Mc plot for each segment is not important, but the b-value for each segment is more interesting)."

The hub: https://denolle-lab.github.io/cascadia_obs_ensemble/reports/ = gh-pages:reports/ (about 40 pages plus
figures_v2/ and plate_boundaries_v2/), the atlas at the site root, decisions/ and review/.

## Worktrees

- Hub edits: /home/mdenolle/wt_hub, already created (detached at origin/gh-pages ff1681e8). Push with
  `flock /wd1/mdenolle_data/tomo_v1/publish.lock` around fetch, rebase onto origin/gh-pages and
  `git push origin HEAD:gh-pages`. Two other background sessions will each add one line to reports/index.html and
  one page (reports/v62_acceptance.html, reports/cascade_rules.html); keep their lines when you rewrite the index.
- Code that makes new figures or pages: /home/mdenolle/wt_reports, already created on branch reports/curation (from
  science/q1-slip-style 7fe62ca1, the same base as science/cascade-driven; pb_common and the Q1 code are there). Commit and push it; never merge to main.

## Tasks

1. Inventory every report: what question it answers, whether it is a science result, an engineering or acceptance
   check, a plan, or superseded, and which figures carry the result. Save the table as
   /wd1/mdenolle_data/paper_plan/cascade_driven/hub/inventory.csv.
2. Names. Give every report a short descriptive name that says what it answers (for example "Which boundaries
   release slip in swarms" for Q1, "Why offshore depths came out too deep" for the ridge-styles scoping), with a
   status label (current, on hold until v6.2, superseded, engineering) and the date. Keep file names and URLs
   unchanged so old links still work.
3. Hub index: group into (a) the paper storyline, "Earthquakes cascade at cold boundaries and are driven at hot
   ones" (link a rendered HTML of PLAN.md), (b) science results, (c) catalog and model building (engineering log),
   (d) superseded. Add `<base href="/cascadia_obs_ensemble/reports/">` (GitHub already redirects /reports to
   /reports/; the base tag covers clients that do not follow the redirect).
4. Science first inside each science report: add at the top a short "What we learned" block (3-6 findings with
   their numbers, read from the report's own tables or text; never recompute or change a reported number) and the one
   or two most informative figures; move or collapse engineering checks below (a details element is fine). Do not
   delete content.
5. b-value per segment. Where a report shows Mc per segment as a main figure, show b per segment with uncertainties
   instead and move Mc to the methods part. Compute b on catalog v6.1 (registered) with plate boundaries v2 segments
   (D-B117): b-positive (van der Elst 2021) and the Aki-Utsu estimate above a stated Mc with bootstrap intervals;
   one figure, with the segment groups (hot / cold, D-B115) marked. It is descriptive: do not add tests or
   correlations with covariates (the cascade tests are pre-registered by another session). Code and a manifest on
   reports/curation; table under /wd1/mdenolle_data/paper_plan/cascade_driven/hub/.
6. Science digest page reports/digest.html: the 8-12 most informative figures across reports, each with a two-line
   caption that states the finding and links to its report. Link it from the top of the index.
7. Check every link on the new index and digest (curl the published URLs after the push; expect 200).

## Rules

- No reported number changes; superseded pages stay, labelled. Status labels must match DECISIONS (for example Q2
  depth claims are on hold until v6.2, D-B121/D-B122).
- Prose in plain language (project skill plain-voice): short names, no marketing words.
- Proposed decisions only in D-B150-D-B154, in a note on reports/curation.
- Status file /wd1/mdenolle_data/paper_plan/cascade_driven/status_hub.md, updated at each step, times from `date`.
- When done, the status file ends with the list of renamed reports (old title, new name), what moved where, the
  b-value table summary, and anything you were unsure about.
