# Cascade-driven paper (D-B121): bullet manuscript

- `manuscript_bullets.md`: the whole paper as bullets in Science Advances order; every result tagged known (with its
  source) or pending (with the stage that supplies it). Bullets only (PI rule); the authors write the prose.
- `figure_plan.md`: main and supplementary figures with claim, data, starting script and what blocks each.
- `checks/check_plan_numbers.py`: recounts the v6.1 numbers the manuscript quotes from PLAN.md (counts only).
- References: BibTeX keys of `paper_sciadv/references.bib`; new DOIs are in `paper_sciadv/extra_dois.txt`, resolved
  with `utils/build_bib.py` (use a python with `requests` that decodes UTF-8, e.g. the pixi default env).
- Not on Overleaf until the PI has read it (D-B129).
