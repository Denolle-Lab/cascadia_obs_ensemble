---
name: preregister
description: Write and commit pre-registration rules (RULES.md) for a hypothesis test before any test statistic is computed, with independent reviews and a synthetic study showing every verdict is reachable, then verify the git order after the analysis. Use whenever a study tests a hypothesis.
argument-hint: "<study_dir> <question>"
---
# Pre-register a test

Rules are ready only when independent reviewers and a synthetic study through the exact code show
that every verdict is reachable at the real sample size (CONSTITUTION C1; EXP-174, EXP-177,
EXP-178, EXP-179). The science framing that comes before this skill (scoping, input tags,
circularity) is in skill catalog-interpret, steps E0-E5.

1. Create the rules file: `seismo prereg template <study_dir>/RULES.md --study <id> --question "<q>"`.
   Paste the addendum `${CLAUDE_SKILL_DIR}/../catalog-interpret/templates/rules_addendum.md` after
   section 8 and fill it before `seismo prereg stamp`.
2. Fill every section: hypotheses with discriminating predictions and where each came from
   ("known before registration" where its numbers were already seen); frozen inputs (catalog
   version with its acceptance report, segment files with md5); data, units and selections; the
   primary statistic and exactly how it is computed; the decision table (pass, kill,
   inconclusive, NOT COMPUTABLE, with thresholds and minimum sample sizes); controls, including a
   systematic depth-bias control for every depth test; power estimated from counts; the
   registered outputs in the YAML block.
3. Allowed before committing: counts, coverage, data quality, literature, external geometry, power
   from counts. Not allowed: any candidate test statistic on the real data. If you see one by
   accident, log it in the deviations section.
4. Synthetic study through the exact analysis code, before any real data: null catalogs give the
   false-positive rate; planted truth for each hypothesis shows that every verdict is reachable;
   every control passes the same calibration as the primary, at its own sample size; seeds
   checked (`seismo stats seed-spread`). A hypothesis that cannot reach SUPPORTS at the real size
   is reported "not rejected", never "supported".
5. Get three fresh reviews of the draft (circularity, domain, statistics), one of them trying to
   show that the test cannot reject either hypothesis. Apply required changes.
6. Commit RULES.md alone, with the time from `date` in the message. Only then run the analysis.
7. After the analysis: `seismo prereg check <repo> <study_dir>/RULES.md "<results glob>"`. A failed
   order check means the result is post hoc and must be reported as such. Apply the pre-agreed
   decision rule, or amend it in writing.
