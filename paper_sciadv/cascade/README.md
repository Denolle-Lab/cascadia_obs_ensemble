# Cascade-driven paper (D-B121): bullet manuscript

- `manuscript_bullets.md`: the whole paper as bullets in Science Advances order; every result tagged known (with its
  source) or pending (with the stage that supplies it). Bullets only (PI rule); the authors write the prose.
- `figure_plan.md`: main and supplementary figures with claim, data, starting script and what blocks each.
- `review_round1.md`: three fresh reviews of the first draft (seismologist, Science Advances editor, consistency) and
  how each point was handled (adopted, proposed to the PI because it changes the registered rules, declined).
- `checks/check_plan_numbers.py`: recounts the v6.1 numbers the manuscript quotes (counts only; output in `.txt`).
- `checks/list_pending.py`: lists the pending bullets by stage and counts known and pending tags.
- `render_html.sh`: renders the three files into one HTML page with resolved citations (pandoc from the pixi paper
  env); default output /wd1/mdenolle_data/paper_plan/cascade_driven/paper/manuscript_bullets.html.
- References: BibTeX keys of `paper_sciadv/references.bib`; new DOIs are in `paper_sciadv/extra_dois.txt`, resolved
  with `utils/build_bib.py` (use a python with `requests` that decodes UTF-8, e.g. the pixi default env).
- Not on Overleaf until the PI has read it (D-B129).
