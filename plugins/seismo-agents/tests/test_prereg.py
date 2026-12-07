"""prereg template, stamp and check in throwaway git repositories."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures_a2 import GitRepo, by_id, run_cli, status_of  # noqa: E402

from seismo_agents import prereg  # noqa: E402

RULES = "study/RULES.md"
GLOB = "study/results/**"
REQUIRED_SECTIONS = ["Question", "Hypotheses and discriminating predictions", "Data and units fixed in advance",
                     "Primary statistic", "Decision table", "Controls", "Power from counts",
                     "Deviations log"]


def make_rules(repo: GitRepo) -> Path:
    code, out = run_cli("prereg", "template", repo.path / RULES, "--study", "20261205-synthetic",
                        "--question", "Does the synthetic effect exceed the null?")
    assert code == 0, out
    code, out = run_cli("prereg", "stamp", repo.path / RULES)
    assert code == 0, out
    return repo.path / RULES


def write_results(repo: GitRepo) -> None:
    repo.write("study/results/primary_statistic.json", json.dumps({"S1": 0.42, "p": 0.01}))
    repo.write("study/results/null_distribution.csv", "realisation,S1\n0,0.01\n1,-0.02\n")


def add_deviation(rules: Path, text_change: str | None = None, post_hoc: list[str] | None = None) -> None:
    t = rules.read_text()
    if text_change:
        t = t.replace("- Negative control (a unit or period where no effect is expected):",
                      "- Negative control (a unit or period where no effect is expected): " + text_change)
    entry = ('deviations:\n  - id: DEV-001\n    date: "2026-12-05T11:00:00-08:00"\n    kind: post_hoc\n'
             '    change: "added a negative control"\n    reason: "reviewer request"\n    affects: []\n')
    t = t.replace("deviations: []\n", entry, 1)
    if post_hoc:
        t = t.replace("post_hoc_outputs: []", "post_hoc_outputs:\n" + "".join(f"  - {p}\n" for p in post_hoc).rstrip("\n"))
    rules.write_text(t)


def test_template_has_every_section_and_parses(tmp_path):
    out = tmp_path / "RULES.md"
    prereg.write_template(out, study="s1", question='What "quoted" thing?')
    text = out.read_text()
    for s in REQUIRED_SECTIONS:
        assert s in text, s
    parsed = prereg.parse_rules(text)
    assert parsed["registered"]["study"] == "s1"
    assert parsed["registered"]["question"] == 'What "quoted" thing?'
    assert parsed["registered"]["registered_at"] is None
    assert parsed["registered_outputs"] and parsed["n_deviations"] == 0
    assert "Deviations log" in parsed["deviations_part"] and "Deviations log" not in parsed["registered_part"]
    with pytest.raises(FileExistsError):
        prereg.write_template(out)


def test_check_passes_when_rules_precede_results(tmp_path):
    repo = GitRepo(tmp_path / "repo")
    make_rules(repo)
    repo.commit("register RULES", RULES)
    code, out = run_cli("prereg", "check", repo.path, RULES, GLOB, "--pre")
    assert code == 0, out                                     # before the analysis
    write_results(repo)
    repo.commit("results")
    code, out = run_cli("prereg", "check", repo.path, RULES, GLOB)
    assert code == 0, json.dumps(out["checks"], indent=1)
    for cid in ("PREREG_RULES_COMMITTED", "PREREG_ORDER", "PREREG_RULES_UNCHANGED",
                "PREREG_WORKTREE_CLEAN", "PREREG_OUTPUTS_EXIST", "PREREG_RESULTS_REGISTERED",
                "PREREG_REGISTERED_AT"):
        assert status_of(out, cid) == "pass", cid
    assert out["verdict"] == "clear"


def test_check_fails_when_results_come_first(tmp_path):
    repo = GitRepo(tmp_path / "repo")
    write_results(repo)
    repo.commit("results before any rules")
    make_rules(repo)
    repo.commit("rules after the fact", RULES)
    code, out = run_cli("prereg", "check", repo.path, RULES, GLOB)
    assert code == 2
    assert status_of(out, "PREREG_ORDER") == "fail"
    assert out["verdict"] == "block"


def test_check_fails_when_results_share_the_rules_commit(tmp_path):
    repo = GitRepo(tmp_path / "repo")
    make_rules(repo)
    write_results(repo)
    repo.commit("rules and results together")
    checks, details = prereg.check_prereg(repo.path, RULES, GLOB)
    assert by_id(checks, "PREREG_ORDER").status == "fail"


def test_check_fails_when_rules_never_committed(tmp_path):
    repo = GitRepo(tmp_path / "repo")
    repo.write("README", "x")
    repo.commit("init")
    make_rules(repo)
    write_results(repo)
    repo.commit("results only", "study/results")
    code, out = run_cli("prereg", "check", repo.path, RULES, GLOB)
    assert code == 2
    assert status_of(out, "PREREG_RULES_COMMITTED") == "fail"
    assert status_of(out, "PREREG_ORDER") == "fail"


def test_check_fails_when_rules_change_after_results(tmp_path):
    repo = GitRepo(tmp_path / "repo")
    rules = make_rules(repo)
    repo.commit("register", RULES)
    write_results(repo)
    repo.commit("results")
    rules.write_text(rules.read_text().replace("| pass (supports H1) | | | |",
                                               "| pass (supports H1) | S1 > 0.3 | 0.3 | |"))
    repo.commit("tighten threshold after seeing S1", RULES)
    code, out = run_cli("prereg", "check", repo.path, RULES, GLOB)
    assert code == 2
    assert status_of(out, "PREREG_RULES_UNCHANGED") == "fail"
    assert status_of(out, "PREREG_REGISTERED_PART_EDITED") == "warn"


def test_change_listed_under_deviations_is_allowed(tmp_path):
    repo = GitRepo(tmp_path / "repo")
    rules = make_rules(repo)
    repo.commit("register", RULES)
    write_results(repo)
    repo.write("study/results/extra_plot.txt", "post hoc figure")
    repo.commit("results")
    checks, _ = prereg.check_prereg(repo.path, RULES, GLOB)
    assert by_id(checks, "PREREG_RESULTS_REGISTERED").status == "fail"     # unregistered output
    add_deviation(rules, post_hoc=["results/extra_plot.txt"])
    repo.commit("deviation: post hoc plot", RULES)
    checks, _ = prereg.check_prereg(repo.path, RULES, GLOB)
    st = {c.check_id: c.status for c in checks}
    assert st["PREREG_RULES_UNCHANGED"] == "pass"
    assert st["PREREG_RESULTS_REGISTERED"] == "pass"
    assert "PREREG_REGISTERED_PART_EDITED" not in st
    # editing the registered part with a new deviation entry passes but is flagged for review
    t = rules.read_text().replace("    affects: []\n", "    affects: []\n  - id: DEV-002\n    kind: deviation\n", 1)
    rules.write_text(t.replace("- Negative control (a unit or period where no effect is expected):",
                               "- Negative control (a unit or period where no effect is expected): unit X"))
    repo.commit("deviation 2", RULES)
    checks, _ = prereg.check_prereg(repo.path, RULES, GLOB)
    st = {c.check_id: c.status for c in checks}
    assert st["PREREG_RULES_UNCHANGED"] == "pass"
    assert st["PREREG_REGISTERED_PART_EDITED"] == "warn"


def test_uncommitted_edit_and_missing_output_fail(tmp_path):
    repo = GitRepo(tmp_path / "repo")
    rules = make_rules(repo)
    repo.commit("register", RULES)
    repo.write("study/results/primary_statistic.json", json.dumps({"S2": 1.0}))   # S1 missing
    repo.commit("partial results")
    rules.write_text(rules.read_text() + "\nedited after commit\n")
    code, out = run_cli("prereg", "check", repo.path, RULES, GLOB)
    assert code == 2
    assert status_of(out, "PREREG_WORKTREE_CLEAN") == "fail"
    assert status_of(out, "PREREG_OUTPUTS_EXIST") == "fail"


def test_stamp_refused_after_commit(tmp_path):
    repo = GitRepo(tmp_path / "repo")
    make_rules(repo)
    repo.commit("register", RULES)
    code, out = run_cli("prereg", "stamp", repo.path / RULES)
    assert code == 1
    assert out["checks"][0]["status"] == "error"
