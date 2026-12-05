---
name: html-report
description: Render a self-contained HTML report for a run directory, with checks, tables, figures, can-claim, cannot-claim, limitations and reproduction commands. Use at the end of every stage or study.
argument-hint: "<run_dir> [claims.json]"
---
# HTML report

1. Write `claims.json` in the run directory: {"can_claim": [...], "cannot_claim": [...],
   "limitations": [...], "reproduce": ["exact commands"], "bullets": [...]}. Every number in it
   must appear in a table under outputs/.
2. `seismo report html <run_dir> --claims <run_dir>/claims.json` writes `report.html`
   (self-contained: CSS inline, figures embedded).
3. Plain language, short sentences, units on every number, times from `date`.
4. Do not publish the report anywhere. The PI decides where it goes.
