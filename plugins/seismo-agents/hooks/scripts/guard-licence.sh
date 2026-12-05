#!/usr/bin/env bash
# Blocks git add/commit when licence-restricted files would enter the index. Rule D5 (lesson L118).
# Extra patterns: SEISMO_RESTRICTED_PATTERNS (colon-separated extended regexes on paths).
source "$(dirname "$0")/_lib.sh"; read_input
cmd="$(field .tool_input.command)"; [[ -z "$cmd" ]] && exit 0
grep -Eq 'git[[:space:]]+(-C[[:space:]]+[^[:space:]]+[[:space:]]+)?(add|commit|stash)' <<<"$cmd" || exit 0
cwd="$(field .cwd)"; [[ -d "$cwd" ]] && cd "$cwd" 2>/dev/null
pat='(^|/)(tomoDD[^/]*\.(f|f90|inc|c|h)|PATCH_[^/]*tomo[^/]*\.diff|tomoDD(-SE)?|tomoFDD)$|(^|/)tomoDD[^/]*/(src|bin)/'
[[ -n "${SEISMO_RESTRICTED_PATTERNS:-}" ]] && pat="$pat|$(tr ':' '|' <<<"$SEISMO_RESTRICTED_PATTERNS")"
# Paths named on the command line and paths already staged.
named="$(grep -Eo '[^[:space:]"'"'"']+' <<<"$cmd" | grep -Ev '^-|^git$|^add$|^commit$' || true)"
staged="$(git diff --cached --name-only 2>/dev/null || true)"
modified=""; grep -Eq 'commit[^;&|]*[[:space:]]-[a-zA-Z]*a' <<<"$cmd" && modified="$(git diff --name-only 2>/dev/null || true)"
hits="$(printf '%s\n%s\n%s\n' "$named" "$staged" "$modified" | grep -E "$pat" | sort -u || true)"
# 'git add -A' or 'git add .': scan untracked files too.
if grep -Eq 'git[[:space:]]+add[^;&|]*([[:space:]]-A|[[:space:]]--all|[[:space:]]\.([[:space:]]|$))' <<<"$cmd"; then
  hits="$hits$(printf '\n'; git ls-files --others --exclude-standard 2>/dev/null | grep -E "$pat" || true)"
fi
hits="$(sed '/^$/d' <<<"$hits" | sort -u)"
[[ -n "$hits" ]] && block "licence-restricted files must never enter git, bundles or deposits: $(tr '\n' ' ' <<<"$hits")"
exit 0
