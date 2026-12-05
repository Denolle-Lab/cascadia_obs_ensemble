#!/bin/bash
# Render manuscript_bullets.md, figure_plan.md and review_round1.md into one HTML page for the PI, with citations resolved from
# paper_sciadv/references.bib (pandoc citeproc, author-date). Usage: bash paper_sciadv/cascade/render_html.sh [out.html]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PANDOC="${PANDOC:-$REPO/../cascadia_obs_ensemble/.pixi/envs/paper/bin/pandoc}"
[ -x "$PANDOC" ] || PANDOC=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/paper/bin/pandoc
OUT="${1:-/wd1/mdenolle_data/paper_plan/cascade_driven/paper/manuscript_bullets.html}"
mkdir -p "$(dirname "$OUT")"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
SHA="$(git -C "$REPO" rev-parse --short HEAD)"
NOW="$(date '+%Y-%m-%d %H:%M %Z')"
# strip the YAML headers of the two files and join them under one title
sed '1,/^---$/{/^---$/!d};1,/^---$/d' "$HERE/manuscript_bullets.md" | sed '1{/^---$/d}' > "$TMP/a.md"
sed '1,/^---$/{/^---$/!d};1,/^---$/d' "$HERE/figure_plan.md" | sed '1{/^---$/d}' | sed 's/^# /## /; s/^## \(Fig\|Conventions\|Main\|Supplementary\|Not used\)/### \1/' > "$TMP/b.md"
cat > "$TMP/head.md" <<HDR
---
title: "Earthquakes cascade at cold boundaries and are driven at hot ones"
subtitle: "Bullet manuscript, figure plan and review responses (D-B121, D-B129). Draft for the PI; not on Overleaf."
date: "Rendered $NOW from paper/cascade-driven $SHA"
link-citations: true
---

HDR
sed '1,/^---$/{/^---$/!d};1,/^---$/d' "$HERE/review_round1.md" | sed '1{/^---$/d}' | sed 's/^## /### /; s/^# /## /' > "$TMP/c.md"
{ cat "$TMP/head.md"; cat "$TMP/a.md"; printf '\n\n# Figure plan\n\n'; cat "$TMP/b.md"; printf '\n\n# Review round 1 and responses\n\n'; cat "$TMP/c.md"; printf '\n\n# References cited {-}\n\n::: {#refs}\n:::\n'; } > "$TMP/all.md"
cat > "$TMP/style.css" <<'CSS'
body { max-width: 62em; margin: 2em auto; padding: 0 1.5em; font: 15px/1.5 "Helvetica Neue", Arial, sans-serif; color: #222; }
h1 { border-bottom: 2px solid #345; padding-bottom: .2em; margin-top: 2em; }
h2 { color: #345; margin-top: 1.6em; } h3 { color: #456; }
li { margin: .25em 0; } strong { color: #123; }
code { background: #f3f3f3; padding: 0 .2em; }
#TOC { background: #f7f7f7; padding: .5em 1.5em; border: 1px solid #ddd; }
.csl-entry { margin: .3em 0 .3em 2em; text-indent: -2em; font-size: 90%; }
CSS
"$PANDOC" "$TMP/all.md" -o "$OUT" --standalone --embed-resources --toc --toc-depth=2 --citeproc \
  --bibliography "$REPO/paper_sciadv/references.bib" --css "$TMP/style.css" --metadata lang=en 2> "$TMP/warn.txt" || { cat "$TMP/warn.txt"; exit 1; }
grep -v "^\[WARNING\] Deprecated" "$TMP/warn.txt" || true
echo "wrote $OUT"
