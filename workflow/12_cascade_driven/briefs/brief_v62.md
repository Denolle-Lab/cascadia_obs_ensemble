# Brief: catalog v6.2 (stage S0, decision D-B122)

You run unattended: the PI (Marine Denolle) closed the laptop on 2026-12-05 and reads your results later. You are a
background Claude Code session started from /home/mdenolle/cascadia_obs_ensemble so that project memory loads. Do not
work in that tree (another session uses it on tomo/track-b); work in your own worktree (below). Read first:

- Decisions D-B121, D-B122, D-B125 (and D-B100-D-B113 for the v6.0/v6.1 recipe) in
  `git show origin/tomo/tiles:workflow/10_tomography/DECISIONS.md`.
- The plan: /home/mdenolle/wt_cascade/workflow/12_cascade_driven/PLAN.md (stage S0).
- The root-cause diagnosis: branch science/ridge-styles (94b8d99a), /wd1/mdenolle_data/paper_plan/ridge_styles/
  (scoping.html, RULES_draft.md and the diagnosis scripts), hub page reports/scoping_ridge_styles.html.
- How v6.1 was built: /wd1/mdenolle_data/reloc_v61/ (v6_1_plan.html, run/, depth_test/, flags/), /wd1/mdenolle_data/
  catalog_v6/v6.1/ (README_v6.1.md, b4_acceptance_v6.1.html), handoffs in /wd1/mdenolle_data/tomo_v1/
  (handoff_2026-11-26.md), workflow/10_tomography/STATUS.md and b4_*.sh on origin/tomo/tiles, branch reloc/v61-depth-test,
  converged magnitudes /wd1/mdenolle_data/magnitude_converged, clustering /wd1/mdenolle_data/catalog_v6/v6.1_analysis/
  clusters (branch cluster/zbz). Use `git log --all` to find the scripts that produced each product.

## Goal

Catalog v6.2 = every event relocated in a velocity model whose offshore cells, where model v0.4.2 is unresolved, carry
oceanic crust and mantle. Then magnitudes on the new hypocentres, clustering, a station-jackknife depth flag, and an
acceptance report. Stop before registration: no Zenodo upload, no registration, no merge to main.

## Steps

1. Worktree: already created, /home/mdenolle/wt_v62 on branch reloc/v62 from origin/tomo/tiles (680c6a35). Merge in
   the branch that holds the rest of the v6.1 build code if it is not there (find it with `git log --all`, e.g.
   reloc/v61-depth-test). Staging data: /wd1/mdenolle_data/catalog_v6/v6.2_staging/.
   Status file: /wd1/mdenolle_data/paper_plan/cascade_driven/status_v62.md (update at every step change, with times
   from `date`).
2. Design note `workflow/12_cascade_driven/notes/v62_model.md` (in your worktree) with proposed decisions numbered
   D-B130-D-B139 only. Model v0.4.3 (proposed name): find the cells v0.4.2 leaves unresolved offshore (resolution
   fields in the model NetCDF); build oceanic structure there from published refraction and plate studies of the
   Juan de Fuca, Gorda and Explorer plates and the margin (water, sediment thickness, crust, Moho, upper mantle
   Vp and Vs), with provenance (DOI, URL, md5, date) under /wd1/mdenolle_data/external_geo or a new folder. Sediment
   and age grids may already be on disk from D-B114 (/wd1/mdenolle_data/external_geo). Smooth transition into
   resolved cells; resolved cells and onshore unchanged. State every number and where it comes from.
3. Sensitivity before the full run: relocate test sets (Gorda Ridge axis, Gorda plate, Mendocino fault zone, Blanco,
   Axial, triple junction, an onshore control) in v0.4.2 and in v0.4.3 variants (mantle Vp about 7.8 / 8.0 / 8.2 km/s,
   crust thickness from the literature range). Compare misfit, depth shifts, moment-tensor centroid offsets
   (data/focal/comcat_mt_matched.csv and the Gorda gate MT tables), Axial depth below seafloor. Choose on evidence and
   record it as proposed.
4. Rebuild NonLinLoc grids, recompute station terms, relocate all events with the v6.1 recipe (static terms, SSST to
   16 km, coherence; D-B103) unless step 3 shows a change is needed (then record why). Long runs: setsid nohup with
   resumable state files (no tmux on this host). Machine: 128 cores, 250 GB RAM, shared with other sessions; check
   load (`uptime`, `free -g`) and leave at least 30 cores free.
5. Magnitudes on v6.2 hypocentres (D-B102, converged method); ZBZ clustering with v6.1 thresholds; station-jackknife
   criterion for depth-reliable events (define it in the note first).
6. Acceptance report (HTML, plain figures, numbers read from tables): events above the surface (must be 0),
   Axial tier A-B within 2 km of the seafloor (v6.1 72.7 %, target 85 %), Gorda Ridge axis D90, offsets from
   moment-tensor centroids, misfit against v6.1, depth against distance to the nearest station, per-region depth
   shifts, independent catalogs where on disk (Niksejel & Zhang 2026 shares our OBS geometry, so it is not
   independent; say so). Put it at /wd1/mdenolle_data/catalog_v6/v6.2_staging/acceptance_v6.2.html and publish a copy
   to the hub (gh-pages, reports/v62_acceptance.html) with a one-line entry in reports/index.html under catalog and
   model building. gh-pages is public: fetch, rebase on origin/gh-pages, push under
   `flock /wd1/mdenolle_data/tomo_v1/publish.lock` (another session is restructuring the hub; re-read index.html
   right before you edit it and change only your line).

## Rules

- An impossible depth (above the surface, a ridge-axis event at 20 km) is a computation error to trace. Never clamp,
  move or drop events to hide it (PI rule).
- Every parameter in a params file, every output with a manifest (manifest.py write_manifest), every choice in your
  note as a proposed decision. Commit and push reloc/v62 at each milestone. Never merge to main.
- Use `date` for every time label you write.
- If a result needs a PI choice with large consequences (for example the fix makes misfit worse everywhere), write
  the options and your recommendation in the status file, continue with the parts that do not depend on it, and do
  not pick the irreversible option.
- Write prose in plain language (project skill plain-voice).
- When done, the status file ends with: what was built, acceptance numbers, open questions for the PI, and the exact
  commands to register v6.2 once the PI accepts.
