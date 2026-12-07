# Escalation: {title}

Drafted {checked_at} by `ledger.py check` (clock time). Experiment key: `{experiment_key}`.
Record this escalation in the project ledger (`ledger.py record`, `entry_type: escalation`) and
propose it in the decision log. No run with this experiment key starts until a `decision` entry
answers it.

## The question for the PI

One question, in one sentence. (Planned experiment: {question})

## Why the agent stopped

{triggers}

## What was tried before

| id | title | outcome | loops | lesson |
|---|---|---|---|---|
{prior_rows}

The prediction this run would test: {prediction}

## Options

| option | what it would show | cost (core-h, days) | reversible? | external evidence behind it |
|---|---|---|---|---|
| A | | | | |
| B | | | | |
| stop here | | | | |

## Recommendation

Name the option, the external checks behind it (published studies, independent catalogs, an
independent forward code) and what result would make it wrong. Mark irreversible options.
(EXP-233: the recommended option is in practice the decision, so it must carry the evidence.)

## What waits

Runs, products and decisions held until the PI answers.
