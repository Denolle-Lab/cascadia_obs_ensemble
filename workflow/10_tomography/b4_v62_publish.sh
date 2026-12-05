#!/bin/bash
# Catalog v6.2 (brief v62 step 6): publish the acceptance page to gh-pages reports/v62_acceptance.html and its one row
# in reports/index.html (section "Catalog and model building", after the v6.1 acceptance row). Only that row changes:
# index.html is re-read from a fresh origin/gh-pages right before the edit, under the shared publish lock, and the
# edit refuses to run if anything else would change. Nothing is registered or uploaded.
#   bash workflow/10_tomography/b4_v62_publish.sh HTML ROW_FILE
# ROW_FILE: one line, the description cell text (HTML allowed) of the row.
set -euo pipefail
HTML=$1
ROW=$2
REPO=/home/mdenolle/wt_v62
WT=/wd4/mdenolle_v62/ghp
LOCK=/wd1/mdenolle_data/tomo_v1/publish.lock
[ -s "$HTML" ] && [ -s "$ROW" ] || { echo "missing $HTML or $ROW"; exit 1; }
exec 9> $LOCK
flock 9
git -C $REPO fetch -q origin gh-pages
if [ ! -d $WT ]; then git -C $REPO worktree add -q --detach $WT origin/gh-pages; fi
cd $WT
git checkout -q --detach origin/gh-pages
git reset -q --hard origin/gh-pages
edit() {
  cp "$HTML" reports/v62_acceptance.html
  python3 - reports/index.html "$ROW" "$(date +%F)" <<'EOF'
import re, sys
from pathlib import Path
idx, rowf, day = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
s = idx.read_text()
desc = rowf.read_text().strip()
row = ('<tr><td class="nm"><a href="v62_acceptance.html">Does catalog v6.2 pass its acceptance checks</a>'
       '<div class="file">v62_acceptance.html</div></td><td>' + desc + '</td><td class="st"><span class="hub-chip eng">'
       'engineering</span></td><td class="dt">' + day + '</td></tr>')
rows = list(re.finditer(r"<tr[^>]*>.*?</tr>", s, flags=re.S))
mine = [m for m in rows if 'href="v62_acceptance.html"' in m.group(0)]
if mine:
    assert len(mine) == 1, "more than one v62 row"
    m = mine[0]
    new = s[:m.start()] + row + s[m.end():]
else:
    b = s.index('<section id="building">')
    e = s.index("</section>", b)
    v61 = [m for m in rows if b < m.start() < e and 'href="v61_acceptance.html"' in m.group(0)]
    if v61:
        at = v61[0].end()
    else:
        at = s.index("<table>", b) + len("<table>")
    new = s[:at] + row + s[at:]
# only the row may differ
assert new.replace(row, "", 1) == (s.replace(mine[0].group(0), "", 1) if mine else s), "edit touches more than the v62 row"
idx.write_text(new)
print("index row", "replaced" if mine else "inserted")
EOF
}
edit
git add reports/v62_acceptance.html reports/index.html
if git diff --cached --quiet; then echo "nothing to publish"; exit 0; fi
git commit -q -m "reports: catalog v6.2 acceptance page and its hub row (brief v62, D-B125)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
for i in 1 2 3; do
  if git push -q origin HEAD:gh-pages; then echo "pushed $(git rev-parse --short HEAD)"; exit 0; fi
  git fetch -q origin gh-pages
  git reset -q --hard origin/gh-pages          # redo the edit on the new tip (index re-read)
  edit
  git add reports/v62_acceptance.html reports/index.html
  git commit -q -m "reports: catalog v6.2 acceptance page and its hub row (brief v62, D-B125)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
done
echo "push failed 3 times"; exit 1
