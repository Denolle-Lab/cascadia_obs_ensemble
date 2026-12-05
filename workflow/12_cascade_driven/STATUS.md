# Cascade at cold, driven at hot: status

Plan: PLAN.md. Decisions D-B121-D-B125 (tomo/tiles 680c6a35). Started 2026-12-05 11:04 PST.

Three background Claude Code sessions run on the server (D-B125). From any terminal on the server:

    B=~/.vscode-server/extensions/anthropic.claude-code-2.1.337-linux-x64/resources/native-binary/claude
    $B agents            # list (interactive terminal)
    $B attach <id>       # open a session; $B logs <id>; $B stop <id>

| Stream | Decision | Session id | Worktree / branch | Status file |
|---|---|---|---|---|
| v6.2 catalog (S0) | D-B122 | e6136316 (relaunched 11:29; 1d3b8936 stalled on a worktree approval prompt) | /home/mdenolle/wt_v62, reloc/v62 | /wd1/mdenolle_data/paper_plan/cascade_driven/status_v62.md |
| Catalog-test rules (S1) | D-B123 | d79c6e12 (relaunched 11:29; dbd0fe8b stalled on a worktree approval prompt) | /home/mdenolle/wt_cascade, science/cascade-driven | /wd1/mdenolle_data/paper_plan/cascade_driven/status_rules.md |
| Reports hub | D-B124 | 81dc9b30 (done 11:27, gh-pages 3778bff6) | /home/mdenolle/wt_hub (gh-pages), /home/mdenolle/wt_reports (reports/curation) | /wd1/mdenolle_data/paper_plan/cascade_driven/status_hub.md |

Not started (each needs a PI go): S2 per-family double-difference, S3 waveform pull, S4 mechanisms, S5 stress drop,
S6 Vp/Vs, S7 static stress.
