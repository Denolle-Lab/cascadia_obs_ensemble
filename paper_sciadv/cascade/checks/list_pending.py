"""List the pending bullets of manuscript_bullets.md grouped by stage, and count known and pending tags.

    python3 paper_sciadv/cascade/checks/list_pending.py [--md]
"""
import re, sys, collections
from pathlib import Path

md = Path(__file__).resolve().parents[1] / "manuscript_bullets.md"
text = md.read_text()
# join wrapped bullet lines
bullets, cur = [], None
for line in text.splitlines():
    if re.match(r"^\s*- ", line):
        if cur: bullets.append(cur)
        cur = line.strip()[2:]
    elif cur is not None and line.startswith("  ") and line.strip():
        cur += " " + line.strip()
    else:
        if cur: bullets.append(cur)
        cur = None
if cur: bullets.append(cur)
known = [b for b in bullets if "**[known" in b]
pend = collections.defaultdict(list)
for b in bullets:
    for m in re.finditer(r"\*\*\[pending ([^\]]+)\]\*\*", b):
        stage = m.group(1).split(",")[0].strip()
        body = re.sub(r"\*\*\[[^\]]+\]\*\*\s*", "", b)
        pend[stage].append(body)
print(f"bullets {len(bullets)}; known {len(known)}; pending {sum(len(v) for v in pend.values())}")
for st in sorted(pend):
    print(f"\n{st} ({len(pend[st])})")
    for b in pend[st]:
        print("  - " + (b if len(b) < 170 else b[:167] + "..."))
