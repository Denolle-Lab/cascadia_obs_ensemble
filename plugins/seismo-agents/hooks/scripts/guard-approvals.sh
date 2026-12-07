#!/usr/bin/env bash
# Blocks Write/Edit into the approvals directory: approvals are the PI's alone.
source "$(dirname "$0")/_lib.sh"; read_input
fp="$(field .tool_input.file_path)"; [[ -z "$fp" ]] && fp="$(field .tool_input.notebook_path)"
[[ -z "$fp" ]] && exit 0
case "$fp" in
  "$APPROVALS_DIR"/*|*/seismo-agents/approvals/*) block "writing approvals is reserved for the PI." ;;
esac
# The site config sets the approvals folder and the protected roots: the PI edits it (or approves the
# edit with the action file site-config). A malformed site file fails closed.
case "$fp" in
  "$SITE_FILE"|*/seismo-agents/site.env)
    [[ -n "$SITE_PROBLEM" ]] && site_block "Editing the site config"
    approved site-config || block "editing the site config ($SITE_FILE) is reserved for the PI: it sets the approvals folder and the protected data roots. Ask the PI to edit it, or to approve with: mkdir -p $APPROVALS_DIR && touch $APPROVALS_DIR/site-config" ;;
esac
exit 0
