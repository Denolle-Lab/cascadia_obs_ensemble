#!/usr/bin/env bash
# Blocks commands marked as registered analyses (--registered) unless their RULES file exists,
# is committed and is unchanged since the commit. Rule C1 (lesson L087).
source "$(dirname "$0")/_lib.sh"; read_input
cmd="$(field .tool_input.command)"; [[ -z "$cmd" ]] && exit 0
grep -Eq '(^|[[:space:]])--registered([[:space:]]|=|$)' <<<"$cmd" || exit 0
cwd="$(field .cwd)"; [[ -d "$cwd" ]] && cd "$cwd" 2>/dev/null
rules="$(grep -Eo -- '--rules[= ][^[:space:]]+' <<<"$cmd" | head -1 | sed -E 's/--rules[= ]//')"
[[ -z "$rules" ]] && rules="RULES.md"
[[ -f "$rules" ]] || block "registered analysis without a RULES file ($rules). Write and commit the pre-registration first (preregister skill)."
git ls-files --error-unmatch "$rules" >/dev/null 2>&1 || block "$rules is not committed. Commit the pre-registration before running the analysis."
git diff --quiet HEAD -- "$rules" 2>/dev/null || block "$rules has uncommitted changes. Commit them (and log them as deviations if results exist) first."
exit 0
