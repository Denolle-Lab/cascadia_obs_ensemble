#!/usr/bin/env bash
# Blocks Write/Edit into the approvals directory: approvals are the PI's alone.
source "$(dirname "$0")/_lib.sh"; read_input
fp="$(field .tool_input.file_path)"; [[ -z "$fp" ]] && fp="$(field .tool_input.notebook_path)"
[[ -z "$fp" ]] && exit 0
case "$fp" in
  "$APPROVALS_DIR"/*|*/seismo-agents/approvals/*) block "writing approvals is reserved for the PI." ;;
esac
exit 0
