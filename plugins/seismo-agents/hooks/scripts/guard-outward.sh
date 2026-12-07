#!/usr/bin/env bash
# Blocks outward or irreversible actions unless the PI has written an approval file
# ($SEISMO_APPROVALS_DIR/<action>, valid 24 h). Rule F1 (EXP-274, EXP-300; v0 lessons L114, L120).
source "$(dirname "$0")/_lib.sh"; read_input
cmd="$(field .tool_input.command)"; [[ -z "$cmd" ]] && exit 0
# Agents must never create their own approvals.
if grep -Eq "(>|>>|tee|touch|cp|mv|ln|install|mkdir)[^;&|]*${APPROVALS_DIR//\//\\/}|seismo-agents/approvals" <<<"$cmd"; then
  block "writing to the approvals directory is reserved for the PI. Ask the PI to approve this action."
fi
# The site config decides where approvals live and which roots are protected: agents do not rewrite it
# (the PI edits it, or approves the edit with the action file site-config).
ere_escape() { printf '%s' "$1" | sed -e 's/[][\\.*^$?+(){}|]/\\&/g'; }
site_re="(seismo-agents/site\.env|$(ere_escape "$SITE_FILE"))([^A-Za-z0-9._-]|$)"   # not site.env.example
if grep -Eq "(>|>>|tee|touch|cp|mv|ln|install|sed[[:space:]]+-i|perl[[:space:]]+-p?i)[^;&|]*$site_re" <<<"$cmd"; then
  if [[ -n "$SITE_PROBLEM" ]]; then site_block "Changing the site config"; fi
  approved site-config || block "changing the site config ($SITE_FILE) is reserved for the PI: it sets the approvals folder and the protected data roots. Ask the PI to edit it, or to approve with: mkdir -p $APPROVALS_DIR && touch $APPROVALS_DIR/site-config"
fi
check() { # check <action> <regex> <message>
  if grep -Eq "$2" <<<"$cmd" && ! approved "$1"; then
    [[ -n "$SITE_PROBLEM" ]] && site_block "$3"
    block "$3 needs the PI's approval. Ask the PI; they can approve with: mkdir -p $APPROVALS_DIR && touch $APPROVALS_DIR/$1"
  fi
}
check push-main   'git[[:space:]].*push([^;&|]*)[[:space:]](origin[[:space:]]+)?(HEAD:)?(main|master)([[:space:]]|$)' "Pushing to main"
check merge       'gh[[:space:]]+pr[[:space:]]+merge|git[[:space:]]+merge[^;&|]*[[:space:]](origin/)?(main|master)([[:space:]]|$)' "Merging"
check delete      'git[[:space:]]+branch[[:space:]]+-D|git[[:space:]]+push[^;&|]*(--delete|[[:space:]]:[A-Za-z0-9_./-]+)' "Deleting a branch"
check publish     'zenodo[^;&|]*(actions/publish|/newversion|"publish")|zenodo[^;&|]*[[:space:]](publish|new-?version|mint|mint-doi)([[:space:]]|$)|sandbox\.zenodo|deposit/depositions/[0-9]+/actions/publish|mint[-_]?doi|datacite[^;&|]*(dois|publish)' "Publishing a data record or minting a DOI"
check publish     'git[[:space:]].*push([^;&|]*)[[:space:]](origin[[:space:]]+)?(HEAD:)?(refs/heads/)?gh-pages([[:space:]]|$)|ghp-import|mkdocs[[:space:]]+gh-deploy' "Pushing to a publicly served branch (gh-pages)"
check release     'gh[[:space:]]+release[[:space:]]+(create|upload|edit)' "Creating a release"
# Data roots: the generic markers plus this machine's configured roots (site config), escaped, plus
# SEISMO_PROTECTED_ROOTS (extra folders, ':'-separated, for example a whole data disk). With a malformed
# site file the configured roots are unknown: every recursive deletion then needs an approval (fail closed).
data_roots='/data/|catalog|runs_root|models/'
if [[ -n "$SITE_PROBLEM" ]]; then
  data_roots='.'
else
  for key in SEISMO_DATA_ROOT SEISMO_RUNS_ROOT SEISMO_PROJECT_DATA SEISMO_PROTECTED_ROOTS; do
    vals="$(seismo_site_get "$key" 2>/dev/null)" || continue
    IFS=':' read -r -a parts <<<"$vals"
    for v in "${parts[@]}"; do
      case "$v" in "~/"*) v="$HOME/${v#\~/}" ;; esac
      [[ -n "$v" && "$v" != "/" ]] && data_roots="$data_roots|$(ere_escape "${v%/}")"
    done
  done
fi
check delete-data "rm[[:space:]]+(-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r|-r|-R)[^;&|]*($data_roots)" "Recursive deletion of data"
check contact     '(sendmail|mailx?[[:space:]]|smtplib|api\.slack\.com|hooks\.slack\.com)' "Contacting people"
exit 0
