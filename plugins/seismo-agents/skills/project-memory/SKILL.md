---
name: project-memory
description: Search a project's local knowledge base (decision log, status notes, reports, reading notes, past messages and agent results) before starting or repeating an experiment, and build or update that index. Use when a seismo-agent needs to know what was already tried, what failed or looped, what the PI decided, or where a number came from.
argument-hint: "<query> --index <dir>"
---
# Project memory: `seismo kb`

A project's record (decisions, notes, reports, agent results) is indexed on the local machine:
text chunks, embeddings from a small open model run on CPU, and BM25 term counts. Nothing is sent
to an outside service. The first build downloads the model weights once (default
BAAI/bge-small-en-v1.5); after that, `HF_HUB_OFFLINE=1` forbids network access.

## Before an experiment

1. Search for the question and for the method, in a few phrasings:
   `seismo kb search "<question>" --index <dir> -k 8`
   `seismo kb search "<method or parameter>" --index <dir> --filter type=decision-log`
2. Read the top results at their source (`path#section`, `line_start`). The index can be stale:
   the source file is the record, not the chunk.
3. If an equivalent experiment was run before, say so, cite it, and state what is different this
   time. If nothing differs, do not rerun it: report the earlier result. Then check the plan with
   the experiment-ledger skill (`seismo ledger check`); semantic search here and the ledger's
   keyword search catch different misses (CONSTITUTION G2).
4. Exact ids (decision ids, version strings such as `v0.4.2`) match lexically; put them in the
   query as written. A query with an id of the config's `id_patterns` returns the entry itself
   first (`"entry": true`; hybrid and lexical modes), then the chunks that mention it. Several
   files can carry an entry for one id (a runbook titled with a decision id ranks with the decision
   itself): for decision ids add `--filter type=decision-log`, for ledger ids
   `--filter type=experiment-ledger` (or the type your kb config gives the folded ledger).
5. Results with the same text in several files (staging copies, mirrors) appear once; the other
   copies are in `also_in`.

## Filters

`--filter type=decision-log,memory-note`, `--filter privacy!=private-unpublished`,
`--filter date>=2026-12-01`, `--filter path~=notes/`, `--filter ids=D-B122`. Several filters
combine with AND; comma-separated values with OR. `--mode lexical` or `--mode dense` isolates one
ranking. `--format text` prints a readable list.

## Privacy labels

Each chunk carries the label its source was given in the config, raised by `privacy_rules`. A rule
matches a chunk's heading path, section or text; with `privacy_scope: section` (default) the raised
label covers every part of the same section or record, so a long record whose privacy field sits in
its last part is labelled as a whole. Phrase rules for the ways the private material is described,
not only for its name (for example the public-safe wording used in other notes). Before quoting a
result outside the index:

- `public`: may be quoted with its reference.
- `internal`: project-private; quote only inside the project's own private files.
- `private-unpublished` (for example a collaborator's unpublished catalog): never into git, a
  plugin file, a public page or an outside service; describe it in general terms only.
- `copyrighted-private` (full text of papers): facts and numbers with a full citation and page;
  never copy passages.

## Build or update

1. Copy `${CLAUDE_SKILL_DIR}/templates/kb.yaml` next to the index (outside any git work tree) and
   list the sources: paths (files, folders or globs), `type`, `privacy`, `format`, `jsonl` options.
   The template already lists the plugin's shipped knowledge (lessons ledger EXP-001..EXP-306,
   anti-patterns, methods matrix; paths through `${SEISMO_PLUGIN_ROOT}`, which the `seismo`
   launcher sets) and the project's experiment ledger. Keep full-text papers in a separate index
   labelled `copyrighted-private`, and a collaborator's unpublished material labelled
   `private-unpublished` through `privacy_rules` (CONSTITUTION D6).
2. `seismo kb build --config kb.yaml`. A rebuild re-embeds only files whose sha256 changed;
   label changes need no re-embedding. `--full` re-embeds everything.
3. `seismo kb info --index <dir>`: counts by type and privacy, timings.
4. Write 10-20 known-answer queries (`id`, `query`, `expect` regexes) and run
   `seismo kb eval --index <dir> --queries queries.yaml -k 5`. Report hit@5 with the build.
