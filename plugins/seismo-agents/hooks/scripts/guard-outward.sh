#!/usr/bin/env bash
# Blocks outward or irreversible actions unless the PI has written an approval file
# ($SEISMO_APPROVALS_DIR/<action>, valid 24 h). Rule F1 (lessons L114, L120).
source "$(dirname "$0")/_lib.sh"; read_input
cmd="$(field .tool_input.command)"; [[ -z "$cmd" ]] && exit 0
# Agents must never create their own approvals.
if grep -Eq "(>|>>|tee|touch|cp|mv|ln|install|mkdir)[^;&|]*${APPROVALS_DIR//\//\\/}|seismo-agents/approvals" <<<"$cmd"; then
  block "writing to the approvals directory is reserved for the PI. Ask the PI to approve this action."
fi
check() { # check <action> <regex> <message>
  if grep -Eq "$2" <<<"$cmd" && ! approved "$1"; then
    block "$3 needs the PI's approval. Ask the PI; they can approve with: mkdir -p $APPROVALS_DIR && touch $APPROVALS_DIR/$1"
  fi
}
check push-main   'git[[:space:]].*push([^;&|]*)[[:space:]](origin[[:space:]]+)?(HEAD:)?(main|master)([[:space:]]|$)' "Pushing to main"
check merge       'gh[[:space:]]+pr[[:space:]]+merge|git[[:space:]]+merge[^;&|]*[[:space:]](origin/)?(main|master)([[:space:]]|$)' "Merging"
check delete      'git[[:space:]]+branch[[:space:]]+-D|git[[:space:]]+push[^;&|]*(--delete|[[:space:]]:[A-Za-z0-9_./-]+)' "Deleting a branch"
check publish     'zenodo[^;&|]*(actions/publish|/newversion|"publish")|zenodo[^;&|]*[[:space:]](publish|new-?version|mint|mint-doi)([[:space:]]|$)|sandbox\.zenodo|deposit/depositions/[0-9]+/actions/publish|mint[-_]?doi|datacite[^;&|]*(dois|publish)' "Publishing a data record or minting a DOI"
check release     'gh[[:space:]]+release[[:space:]]+(create|upload|edit)' "Creating a release"
check delete-data 'rm[[:space:]]+(-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r|-r|-R)[^;&|]*(/wd1/|/data/|catalog|runs_root|models/)' "Recursive deletion of data"
check contact     '(sendmail|mailx?[[:space:]]|smtplib|api\.slack\.com|hooks\.slack\.com)' "Contacting people"
exit 0
