---
name: preregister
description: Write and commit pre-registration rules (RULES.md) for a hypothesis test before any test statistic is computed, then verify the git order after the analysis. Use whenever a study tests a hypothesis.
argument-hint: "<study_dir> <question>"
---
# Pre-register a test

1. Create the rules file: `seismo prereg template <study_dir>/RULES.md --study <id> --question "<q>"`.
2. Fill every section: hypotheses with discriminating predictions; data, units and selections fixed
   in advance; the primary statistic and exactly how it is computed; the decision table (pass,
   kill, inconclusive, with thresholds); controls; power estimated from counts only; and the
   registered outputs in the YAML block.
3. Allowed before committing: counts, coverage, data quality, literature, external geometry, power
   from counts. Not allowed: any candidate test statistic. If you see one by accident, log it in
   the deviations section.
4. Get an independent review of the draft (the verifier agent, statistics lens). Apply required
   changes.
5. Commit RULES.md alone, with the time from `date` in the message. Only then run the analysis.
6. After the analysis: `seismo prereg check <repo> <study_dir>/RULES.md "<results glob>"`. A failed
   order check means the result is post hoc and must be reported as such.
