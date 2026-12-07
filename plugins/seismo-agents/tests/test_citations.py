"""Citations in the plugin's text resolve (EXP-301, EXP-302: hand-typed traceability breaks silently).

- every EXP-nnn cited in rules, agents, skills, docs and knowledge exists in knowledge/ledger_public.jsonl;
- every AP-nn cited exists in knowledge/anti_patterns.md;
- every skill an agent or the constitution names exists;
- every v0 lesson id used by a tool (lesson_ids) appears in the constitution's mapping table.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_GLOBS = ["CONSTITUTION.md", "README.md", "docs/*.md", "agents/*.md", "skills/**/*.md",
              "knowledge/*.md", "knowledge/**/*.md"]


def _text_files():
    seen = set()
    for g in TEXT_GLOBS:
        for p in sorted(ROOT.glob(g)):
            if p.is_file() and p not in seen:
                seen.add(p)
                yield p


def _ledger_ids():
    ids = []
    with open(ROOT / "knowledge" / "ledger_public.jsonl") as fh:
        for line in fh:
            if line.strip():
                ids.append(json.loads(line)["id"])
    return ids


def test_ledger_ids_unique():
    ids = _ledger_ids()
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"EXP-\d{3}", i) for i in ids)


def test_exp_citations_resolve():
    known = set(_ledger_ids())
    missing = {}
    for p in _text_files():
        for m in set(re.findall(r"\bEXP-\d{3}\b", p.read_text(encoding="utf-8"))):
            if m not in known:
                missing.setdefault(str(p.relative_to(ROOT)), []).append(m)
    assert not missing, f"EXP ids cited but not in the shipped ledger: {missing}"


def test_anti_pattern_citations_resolve():
    ap_text = (ROOT / "knowledge" / "anti_patterns.md").read_text(encoding="utf-8")
    known = set(re.findall(r"^## (AP-\d{2})\.", ap_text, flags=re.M))
    assert known, "no AP headings found"
    missing = {}
    for p in _text_files():
        for m in set(re.findall(r"\bAP-\d{2}\b", p.read_text(encoding="utf-8"))):
            if m not in known:
                missing.setdefault(str(p.relative_to(ROOT)), []).append(m)
    assert not missing, f"anti-pattern ids cited but not defined: {missing}"


def test_agent_skills_exist():
    skills = {p.parent.name for p in ROOT.glob("skills/*/SKILL.md")}
    for p in sorted(ROOT.glob("agents/*.md")):
        head = p.read_text(encoding="utf-8").split("---")[1]
        m = re.search(r"^skills:\s*\[(.*?)\]", head, flags=re.M)
        if not m:
            continue
        named = [s.strip() for s in m.group(1).split(",") if s.strip()]
        unknown = [s for s in named if s not in skills]
        assert not unknown, f"{p.name} names skills that do not exist: {unknown}"


def test_constitution_skill_table():
    skills = {p.parent.name for p in ROOT.glob("skills/*/SKILL.md")}
    text = (ROOT / "CONSTITUTION.md").read_text(encoding="utf-8")
    table = text.split("## Which skill enforces what", 1)[1].split("##", 1)[0]
    named = set()
    rows = [r for r in table.splitlines() if r.startswith("|")][2:]   # skip header and rule
    for row in rows:
        named.update(s.strip() for s in row.strip("|").split("|")[-1].split(","))
    named.discard("")
    assert named and named <= skills, f"unknown skills in the constitution table: {named - skills}"


def test_tool_lesson_ids_mapped():
    text = (ROOT / "CONSTITUTION.md").read_text(encoding="utf-8")
    table = text.split("## v0 lesson ids and ledger entries", 1)[1]
    mapped = set(re.findall(r"\bL\d{3}\b", table))
    used = set()
    for p in (ROOT / "lib" / "seismo_agents").glob("*.py"):
        for block in re.findall(r"lesson_ids\s*=\s*\[([^\]]*)\]", p.read_text(encoding="utf-8")):
            used.update(re.findall(r"L\d{3}", block))
    assert used, "no lesson ids found in the tools"
    assert used <= mapped, f"lesson ids used by tools but not mapped: {sorted(used - mapped)}"
