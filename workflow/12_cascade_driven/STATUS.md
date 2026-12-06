# Cascade at cold, driven at hot: status and pick-up note

Last update: 2026-12-05 12:06 PST, when the PI left the laptop. Three background Claude Code sessions keep running on
the server (D-B125). Plan: PLAN.md. Decisions: D-B121-D-B126 (tomo/tiles 263c672a). A copy of this note is at
/wd1/mdenolle_data/paper_plan/cascade_driven/HANDOFF_2026-12-05.md; this file in git is the reference.

## 0a. Update 2026-12-05 16:35 PST (model v0.4.3 decisions; depth test running)

- **Decisions since 14:52** (tomo/tiles): D-B156 15:50 (cc4c2bc0): the trench-sediment excess stops at plate boundaries
  and tapers over 50 km on the Gorda segment. D-B157 16:26 (d68a87d4): the PI chose to test both oceanic columns, plus a
  1D arm. The columns are (A) one smooth survey column from the seafloor to the mantle, matching Horning et al. 2016,
  and (B) v0.4.2 above the plate top with the crust graded from it. The 1D arm (C) uses the ANSS network 1D models
  (PNSN, NCSN). Hub-set and switchable: the 125.3 W margin ramp widened to 60 km; B leaves Explorer north of the Nootka
  fault out of the rule.
- **D-B128 done** (reloc/v62 8a474bfc, 013fdc8b): SSST corrections are scaled by min(1, T/P). Negative nodes go from
  1,331 to 0, with no cost to the locations (median |dz| 0.11 km, RMS 0.107 vs 0.108 s). Arm v042s is the D-B137
  baseline.
- **Depth finding (16:3x, verified by the hub):** on 67 offshore MT events, median |ComCat - MT centroid| is 3.5 km.
  The same median for v0.4.2 + D-B128 is 18.9 km, and it is 18.9 km too deep (58 of 67 too deep). The USGS-only subset
  (n 17) gives 3.1 against 22.4 km. Table: comcat_vs_mt.csv, to be copied to v6.2 staging.
- **Schedule (v62 estimate, 16:33):** A scored about 21:30. B about 22:00, once a sourced Nootka line is in. C about
  22:30-23:30, if the PNSN and NCSN models are sourced. Then the m78/m82/c5/c7 variants on the winning column, about
  02:00-03:00. The **full relocation stays on HOLD** until the PI has seen the scores; after an OK it needs about 10 h
  (grids, relocation, magnitudes, clustering, jackknife, acceptance).
- Figures for the PI: quicklook_v043/ folders adopted_bounded_1553 and columns_1609.

## 0. Update 2026-12-05 14:52 PST (PI back online)

- PI decisions: D-B127 (S1 controls each run their own calibration check, about 20 h accepted), D-B128 (no negative
  travel-time node in any v6.2 grid, raw or station-corrected; trace and fix, no clamping), D-B129 (start the bullet
  manuscript; not pushed to Overleaf before PI reading), D-B155 (v0.4.3 sediment field and front transition fixed;
  the full v6.2 relocation waits for the PI's look at corrected quick-looks). tomo/tiles 5f9736c5, a293339a.
- **v6.2 is on HOLD before the full relocation** until the PI has seen the corrected model figures in
  /wd1/mdenolle_data/catalog_v6/v6.2_staging/quicklook_v043/ (quick-look script plot_v043.py there). The first
  quick-looks showed a straight sediment step at the McCrory grid edge and a one-cell step at the deformation front;
  the session also found that v0.4.3 sediment Vs would add about 1.9 s of S delay that v6.1 OBS terms do not show, so it
  keeps v0.4.2 velocities above the plate top.
- New stream: paper (D-B129), session c039b655, worktree /home/mdenolle/wt_paper_cd (paper/cascade-driven), status
  /wd1/mdenolle_data/paper_plan/cascade_driven/status_paper.md, brief briefs/brief_paper.md.
- Rules: synthetic study about 1,850 of 8,800 at 14:41, done about 19:40; then amendment A2, summary page, hub row.

## 1. Streams

| Stream | Decision | Session id | Worktree / branch | Status file (live log) |
|---|---|---|---|---|
| v6.2 catalog (S0) | D-B122, D-B126 | e6136316 (relaunched 11:29; 1d3b8936 stalled on a worktree approval prompt) | /home/mdenolle/wt_v62, reloc/v62 | /wd1/mdenolle_data/paper_plan/cascade_driven/status_v62.md |
| Catalog-test rules (S1) | D-B123 | d79c6e12 (relaunched 11:29; dbd0fe8b stalled on a worktree approval prompt) | /home/mdenolle/wt_cascade, science/cascade-driven | /wd1/mdenolle_data/paper_plan/cascade_driven/status_rules.md |
| Reports hub | D-B124 | 81dc9b30 (done 11:27, idle) | /home/mdenolle/wt_hub (gh-pages), /home/mdenolle/wt_reports (reports/curation) | /wd1/mdenolle_data/paper_plan/cascade_driven/status_hub.md |

State at 12:06:
- **v6.2.** Merged the v6.1 build chain into reloc/v62 (392cdb8b). Model v0.4.3 rule built (one rule for model nodes
  and NonLinLoc cells; 853,932 offshore columns, 669,580 oceanic, 184,352 forearc referenced to the McCrory 2012 slab);
  grid smoke test passed (onshore unchanged). Literature table of 48 values with DOI and quote, 13 open-access texts
  copied with md5 under v6.2_staging/model_inputs/literature/. Nominal: sediment Vp 1.7 km/s + 0.6/s x depth
  (Horning 2016), crust 6.0 km in three layers (Han 2018), mantle 8.0 km/s, Vp/Vs 1.75. Next: sensitivity runs
  (mantle 7.8 / 8.2 km/s, crust 5 / 7 km) on test sets, then the full relocation (hours), magnitudes, clustering,
  station-jackknife flag, acceptance report on the hub (reports/v62_acceptance.html). It stops before registration.
  Scratch on /wd4/mdenolle_v62, products on /wd1/mdenolle_data/catalog_v6/v6.2_staging/ (D-B126).
- **Rules.** DONE 20:10. RULES_catalog_tests.md committed 04bfadd0 (12:34) after three reviews; amendment A1
  (a3c997dd: two errors in the null catalogs, T3/T4 variance) and A2 (253c00f0: outcome of the 8,800-catalog
  synthetic study). T1 (rate-burst scan, windows 1 h to 60 days) finds 20 % forcing from 400 events up; T3 and T4 are
  too weak and become descriptive; no calibrated p-values. At v6.1 sizes H-cascade cannot be supported (a cold
  segment needs p >= 0.87-0.95), so the best reachable verdict is SUPPORTS H-DRIVEN ONLY. run_s1.sh dry-run on a fake
  catalog only; each control runs its own calibration check (D-B127). Page reports/cascade_rules.html (gh-pages
  b02b2965); full status and open questions at the end of status_rules.md.
- **Hub.** Published gh-pages 3778bff6: 38 reports renamed with status labels, index regrouped, "What we learned"
  blocks on 15 pages, engineering folded on 10, b per segment in place of Mc per segment, digest, rendered plan.
  Code on reports/curation (c46caa70).

## 2. How to check and resume

```
B=~/.vscode-server/extensions/anthropic.claude-code-2.1.337-linux-x64/resources/native-binary/claude
cat /wd1/mdenolle_data/paper_plan/cascade_driven/status_{v62,rules,hub}.md
$B agents                # list sessions (needs an interactive terminal; else: $B agents --json)
$B attach e6136316       # talk to the v6.2 session; d79c6e12 rules; 81dc9b30 hub
$B logs <id>             # recent screen output; $B stop <id>; $B rm <id>
```

From an interactive Claude Code session in /home/mdenolle/cascadia_obs_ensemble, the sessions also appear in
ListAgents and accept SendMessage (that is how the /wd4 approval reached v6.2).

If a session shows status "waiting", it is blocked on an approval prompt: attach and answer it, or stop it and relaunch
(this is what happened at 11:04-11:29):

```
cd /home/mdenolle/cascadia_obs_ensemble
$B --bg --permission-mode auto --disallowedTools "EnterWorktree,ExitWorktree,AskUserQuestion,EnterPlanMode,ExitPlanMode" \
   --add-dir <worktree> -- "You are the background session for stream '<s>' of D-B125 ... Read the brief \
   /home/mdenolle/wt_cascade/workflow/12_cascade_driven/briefs/brief_<s>.md and carry it out; continue from your status file."
```

Gotchas: the prompt must come after `--` when --add-dir is used; --add-dir refuses /wd1 (not a trusted folder), so the
sessions use the shell for /wd1; start from the main repo folder so project memory loads.

## 3. Waiting on the PI

1. **v6.2 acceptance.** Read reports/v62_acceptance.html and the end of status_v62.md (acceptance numbers, open
   questions, exact registration commands). Accept, then register v6.2 and upload to the private Zenodo draft
   23084158; or send it back.
2. **Catalog-test rules.** Read reports/cascade_rules.html (plain summary and power table) and
   RULES_catalog_tests.md (A1, A2 in section 17). Approve, then run `workflow/12_cascade_driven/run_s1.sh <v6.2
   catalog>` (v6.1 as sensitivity, control K7). Main things to check: the T1 replacement, and whether to accept that
   the cold-side claim cannot be supported at these sizes (A2) or change the design first.
3. **Proposed decisions** to adopt or reject: D-B130-D-B139 (v6.2 note on reloc/v62,
   workflow/12_cascade_driven/notes/), D-B140-D-B149 (in the rules file), D-B150-D-B154 (reports/curation,
   workflow/12_cascade_driven/hub/notes_hub_decisions.md). Adopted ones go into DECISIONS.md on tomo/tiles.
4. **Hub questions** (status_hub.md, "Unsure"): paper figures v2 still labelled current, Fig. 2 Mc row (D-B152);
   plate-ends and Alvin Canyon scopings labelled "draft rules" (on hold or dropped?); no page for the v6.1
   clustering; pages not checked visually: glance at q1_slip_style.html, plate_boundaries_v61.html, digest.html.
5. **Go or no-go for the recorded stages** (PLAN.md): S2 per-family double-difference (after v6.2), S3 waveform pull
   (can start before v6.2 acceptance), S4 mechanisms, S5 stress drop and coda Mw, S6 Vp/Vs, S7 static stress.
6. **Merges.** Nothing is merged to main: science/cascade-driven, reloc/v62, reports/curation are pushed branches.

## 4. Facts learned on 2026-12-05 (keep)

- b per segment (v6.1, boundaries v2, Aki-Utsu) does not split hot against cold: AX 0.80, BL 1.19, GR 1.41, JR 1.41,
  MSH 1.02 against GP 1.18, MFZ 1.00, MTJ 0.92, GS 1.09. Swarm share splits; b does not.
- Offshore event coverage is 2012-2015 (the OBS years). Axial is 2013-09 to 2016 with 18,961 of 21,171 events in the
  2015 eruption year; 46 % of Axial events in the test set have no magnitude.
- Isolated mainshocks M >= 4.0 for the foreshock test: BL 29, MTJ 18, MFZ 11, GP 10, GS 10, GR 5.
- v0.4.2 resolution_p is 0 at every offshore node except about 130-160 nodes at 15/18/29 km.
- /wd1 had 625 GB free (floor 500 GB); v6.1 used 636 GB, so v6.2 scratch is on /wd4.
- Feasibility numbers for depth, magnitudes, families, migration and Vp/Vs: PLAN.md section 1.

## 5. Other sessions on the machine

At 12:06 an interactive editor session (cascadia-obs-ensemble-b9, started about 10:00, probably the D-B120 agentify
work) was busy. It runs inside the editor, so it most likely stops when the laptop closes; its own records are its
memory note and branch (agents/plugin-v0 in /home/mdenolle/wt_agents).
