"""Tests for the experiment-ledger tool: shipped knowledge integrity, search, the plan check (tree F
and anti-patterns), loop detection and append-only recording. Synthetic project ledgers only.

Run: pixi run --manifest-path <plugin>/pixi.toml pytest -q skills/experiment-ledger/scripts/test_ledger.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ledger as L  # noqa: E402

SKILL = HERE.parent
PLUGIN = HERE.parents[2]


def ship():
    return L.load_ledger(L.SHIPPED, "shipped")[0]


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def base_plan(**kw) -> dict:
    p = {
        "title": "Bayesian ensemble of the regional tomography model",
        "track": "tomography", "kind": "model",
        "experiment_key": "tomography/regional-model/ensemble",
        "question": "What is the uncertainty of Vp and Vs in the regional model?",
        "approach": "Run a 100-member Bayesian ensemble of inversions around the current mean model.",
        "methods": ["tomoDD", "Bayesian ensemble"], "inputs": ["model m1.0", "catalog c1.0"],
        "quantities": ["velocity uncertainty"], "what_changed": "first run",
        "prediction": "If the 90 % interval at resolved nodes exceeds 0.2 km/s, depth claims are dropped.",
        "decision_it_changes": "whether the model is used for depth interpretation",
        "cheapest_test": "10-member synthetic coverage pilot", "cheapest_test_done": False,
        "cost_core_hours": 400, "external_validation_done": False,
    }
    p.update(kw)
    return p


def experiment(i: int, key: str, changed: bool | None, outcome: str = "failed", inputs=None, **kw) -> dict:
    e = {"id": f"EL-{i:03d}", "entry_type": "experiment", "track": "tomography",
         "title": f"run {i} of {key}", "date_start": "2026-01-0%d" % i, "date_end": "2026-01-0%d" % i,
         "question": "q", "approach": "a", "methods": [], "outcome": outcome, "loop_count": None,
         "signal": "s", "root_cause": "unknown", "cost": "unknown", "decision_refs": [],
         "evidence": ["runs/x/report.html#summary"], "lesson": "l", "agent_rule": "r",
         "generality": "general", "confidence": "medium", "privacy": "internal",
         "experiment_key": key, "inputs": inputs or ["model m1.0"], "recorded_at": f"2026-01-0{i}T10:00:00-08:00"}
    if changed is not None:
        e["changed_decision"] = changed
    e.update(kw)
    return e


def status(rep: dict, cid: str) -> str:
    return next(c["status"] for c in rep["checks"] if c["check_id"] == cid)


# ----------------------------------------------------------------------------- shipped knowledge
def test_shipped_ledger_valid_and_unique():
    es = ship()
    assert len(es) >= 300
    ids = [e["id"] for e in es]
    assert len(ids) == len(set(ids))
    for e in es:
        assert not L.validate_entry(e, public=True), e["id"]
        if L.withheld(e):        # withheld entries keep only lesson and rule
            assert not any(k in e for k in ("question", "approach", "signal", "root_cause", "cost", "methods"))


def test_cues_match_anti_patterns_file():
    cues = json.loads(L.CUES.read_text())["patterns"]
    md = (PLUGIN / "knowledge" / "anti_patterns.md").read_text()
    assert [c["id"] for c in cues] == [f"AP-{i:02d}" for i in range(1, 20)]
    ids = {e["id"] for e in ship()}
    for c in cues:
        assert f"## {c['id']}. {c['name']}" in md
        assert c["stop_rule"] in md
        assert set(c["examples"]) <= ids
        re.compile(c["cue_regex"])


def test_every_cited_ledger_id_exists():
    """Every EXP id cited in the skill's files and the tool resolves in the shipped ledger."""
    ids = {e["id"] for e in ship()}
    texts = [p.read_text() for p in SKILL.rglob("*") if p.is_file() and p.suffix in (".md", ".py", ".yaml")]
    cited = set(re.findall(r"\bEXP-\d{3}\b", "\n".join(texts)))
    assert cited and cited <= ids, sorted(cited - ids)


# Machine paths, home folders and addresses in every published file of the plugin (this skill and
# knowledge/ included): tests/test_no_absolute_paths.py.


# Leak guard of the public build (distill fold tools, build_public.leak). The project-specific patterns (a
# collaborator's catalog labels, private record ids, withheld numbers) are private: they live in a file outside
# git, named by SEISMO_LEAK_PATTERNS (one regex per line, # comments), so this public test does not publish what
# it guards. Without the file, only the generic patterns run. The file is named by the environment or by the
# user's site config (lib/seismo_agents/site.py); several files may be joined by ':'.
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@(?!example\.)[A-Za-z0-9.-]+\.(edu|com|org)\b")


def _private_patterns() -> list[re.Pattern]:
    import os
    from seismo_agents.site import SiteConfigError, Site
    v = os.environ.get("SEISMO_LEAK_PATTERNS")
    if not v:
        try:
            v = Site().get("SEISMO_LEAK_PATTERNS")
        except SiteConfigError:
            v = None
    out = []
    for f in (v or "").split(os.pathsep):
        if f and Path(f).is_file():
            out += [re.compile(l.strip()) for l in Path(f).read_text().splitlines() if l.strip() and not l.startswith("#")]
    return out


def _shipped_files() -> list[Path]:
    return [p for p in PLUGIN.rglob("*") if p.is_file() and ".pixi" not in p.parts and "evals" not in p.parts
            and "evals_local" not in p.parts and p.suffix in (".md", ".csv", ".jsonl", ".json", ".yaml", ".py", ".js")]


def test_no_addresses_in_shipped_text():
    for p in _shipped_files():
        assert not EMAIL.search(p.read_text(errors="replace")), (p, "email address")


def test_no_collaborator_leaks_in_shipped_text():
    pats = _private_patterns()
    if not pats:
        pytest.skip("SEISMO_LEAK_PATTERNS not set (environment or site config): private leak patterns not checked")
    for p in _shipped_files():
        t = p.read_text(errors="replace")
        for pat in pats:
            assert not pat.search(t), (p, pat.pattern)


def test_withheld_entries_carry_no_details():
    by = {e["id"]: e for e in ship()}
    for i in ("EXP-129", "EXP-034", "EXP-069"):
        e = by[i]
        assert e["privacy_public"].startswith("details withheld") and "signal" not in e and "approach" not in e, i


# ----------------------------------------------------------------------------- search and show
def test_search_finds_the_ensemble_loop():
    hits = L.search(ship(), "ensemble before the mean model was validated against external references", k=5)
    assert "EXP-092" in [h["id"] for h in hits]


def test_alias_query_returns_entry_first():
    hits = L.search(ship(), "TB-042", k=3)
    assert hits[0]["id"] == "EXP-092" and hits[0]["entry"] is True


def test_resolve_decision_and_anti_pattern():
    out = L.resolve(ship(), ["D-B162", "AP-17", "EXP-028"])
    assert all(o["entries"] for o in out)
    assert out[2]["entries"][0]["id"] == "EXP-028"


# ----------------------------------------------------------------------------- plan check
def test_ensemble_before_validation_stops():
    rep = L.check_plan(base_plan(), ship(), [], dict(L.DEFAULT_LIMITS))
    assert rep["verdict"] == "stop"
    assert status(rep, "LEDGER_F7_COMPUTE") == "fail"
    f1 = next(c for c in rep["checks"] if c["check_id"] == "LEDGER_F1_PRIOR")
    assert f1["status"] == "fail" and "EXP-092" in f1["evidence"]
    assert any(a["id"] == "AP-17" and a["required"] for a in rep["anti_patterns"])


def test_answered_plan_goes():
    lim = dict(L.DEFAULT_LIMITS)
    first = L.check_plan(base_plan(), ship(), [], lim)
    acks = [{"id": h["id"], "same": "no", "what_differs": "mean model validated first; new start family"}
            for h in first["prior_hits"]]
    aps = [{"id": a["id"], "how_avoided": "mean model passed the external gates first (gate B5, run 12)"}
           for a in first["anti_patterns"]]
    plan = base_plan(external_validation_done=True, cheapest_test_done=True, prior_matches=acks,
                     anti_patterns_checked=aps, external_references=[{"name": "local OBS catalog", "datum":
                     "below sea level", "shares": "none", "known_bias": "unknown"}],
                     literature_gate_done=True)
    rep = L.check_plan(plan, ship(), [], lim)
    assert rep["verdict"] in ("go", "go-with-notes"), [c for c in rep["checks"] if c["status"] != "pass"]


def test_incomplete_plan_is_revise_not_stop():
    plan = base_plan(prediction="", cost_core_hours=2)
    rep = L.check_plan(plan, ship(), [], dict(L.DEFAULT_LIMITS))
    assert status(rep, "LEDGER_PLAN_COMPLETE") == "fail"
    assert rep["verdict"] == "revise"


def test_same_experiment_nothing_changed_stops(tmp_path):
    proj = L.load_ledger(write_jsonl(tmp_path / "l.jsonl", [experiment(1, "k/x", True)]), "p")[0]
    plan = base_plan(experiment_key="k/x", inputs=["model m1.0"], what_changed="nothing", cost_core_hours=1)
    rep = L.check_plan(plan, [], proj, dict(L.DEFAULT_LIMITS))
    assert status(rep, "LEDGER_LOOP") == "fail" and rep["verdict"] == "stop"


def test_two_reruns_without_change_stop(tmp_path):
    rows = [experiment(1, "k/x", False), experiment(2, "k/x", None, outcome="looped")]
    proj = L.load_ledger(write_jsonl(tmp_path / "l.jsonl", rows), "p")[0]
    plan = base_plan(experiment_key="k/x", what_changed="new damping", cost_core_hours=1)
    rep = L.check_plan(plan, [], proj, dict(L.DEFAULT_LIMITS))
    assert status(rep, "LEDGER_LOOP") == "fail"
    rows[0]["changed_decision"] = True
    proj = L.load_ledger(write_jsonl(tmp_path / "l.jsonl", rows), "p")[0]
    rep = L.check_plan(plan, [], proj, dict(L.DEFAULT_LIMITS))
    assert status(rep, "LEDGER_LOOP") == "warn"


def test_pending_escalation_blocks_until_decision(tmp_path):
    esc = {"id": "EL-002", "entry_type": "escalation", "experiment_key": "k/x", "question": "q",
           "triggers": ["LEDGER_LOOP"], "evidence": ["EL-001"], "privacy": "internal"}
    rows = [experiment(1, "k/x", True), esc]
    plan = base_plan(experiment_key="k/x", what_changed="new start model", cost_core_hours=1)
    proj = L.load_ledger(write_jsonl(tmp_path / "l.jsonl", rows), "p")[0]
    assert status(L.check_plan(plan, [], proj, dict(L.DEFAULT_LIMITS)), "LEDGER_LOOP") == "fail"
    rows.append({"id": "EL-003", "entry_type": "decision", "answers": "EL-002", "decision": "run it",
                 "by": "PI", "evidence": ["decision log D-X010"], "privacy": "internal"})
    proj = L.load_ledger(write_jsonl(tmp_path / "l.jsonl", rows), "p")[0]
    assert status(L.check_plan(plan, [], proj, dict(L.DEFAULT_LIMITS)), "LEDGER_LOOP") == "warn"


def test_second_pi_doubt_stops_building_but_allows_diagnosis(tmp_path):
    doubts = [{"id": f"EL-00{i}", "entry_type": "pi-doubt", "date_start": "2026-01-0%d" % i,
               "quantity": "offshore depth", "summary": "are these depths right?",
               "evidence": ["messages#t"], "privacy": "internal"} for i in (1, 2)]
    proj = L.load_ledger(write_jsonl(tmp_path / "l.jsonl", doubts), "p")[0]
    build = base_plan(quantities=["offshore depths"], kind="build", cost_core_hours=1)
    assert status(L.check_plan(build, [], proj, dict(L.DEFAULT_LIMITS)), "LEDGER_F2_PI_DOUBTS") == "fail"
    diag = base_plan(quantities=["offshore depth"], kind="diagnosis", cost_core_hours=1)
    assert status(L.check_plan(diag, [], proj, dict(L.DEFAULT_LIMITS)), "LEDGER_F2_PI_DOUBTS") == "warn"


def _doubt(i, words, key=None):
    d = {"id": f"EL-{i:03d}", "entry_type": "pi-doubt", "date_start": "2026-01-%02d" % i, "quantity": words,
         "summary": "the PI questions the result", "evidence": ["messages#t"], "privacy": "internal"}
    if key:
        d["quantity_key"] = key
    return d


def test_second_doubt_in_other_words_counts_by_key(tmp_path):
    """Doubts in the PI's words ('offshore depths', 'are the events too deep offshore') are one quantity."""
    proj = L.load_ledger(write_jsonl(tmp_path / "l.jsonl", [
        _doubt(1, "offshore depths", "offshore-depth"),
        _doubt(2, "are the events too deep offshore", "offshore-depth")]), "p")[0]
    build = base_plan(quantities=["depths off the coast"], quantity_keys=["offshore-depth"], kind="build",
                      cost_core_hours=1)
    assert status(L.check_plan(build, [], proj, dict(L.DEFAULT_LIMITS)), "LEDGER_F2_PI_DOUBTS") == "fail"
    rep = L.loops(proj, dict(L.DEFAULT_LIMITS))
    assert rep["status"] == "fail" and rep["pi_doubt_stops"] == {"offshore-depth": ["EL-001", "EL-002"]}


def test_doubts_without_key_in_other_words_warn(tmp_path):
    proj = L.load_ledger(write_jsonl(tmp_path / "l.jsonl", [
        _doubt(1, "offshore depths"), _doubt(2, "are the events too deep offshore")]), "p")[0]
    build = base_plan(quantities=["offshore depths"], kind="build", cost_core_hours=1)
    f2 = next(c for c in L.check_plan(build, [], proj, dict(L.DEFAULT_LIMITS))["checks"]
              if c["check_id"] == "LEDGER_F2_PI_DOUBTS")
    assert f2["status"] == "warn" and "EL-002" in f2["evidence"]
    rep = L.loops(proj, dict(L.DEFAULT_LIMITS))
    assert rep["status"] == "warn" and rep["pi_doubt_near"]


def test_record_refuses_doubt_without_controlled_key(tmp_path):
    led = tmp_path / "l.jsonl"
    with pytest.raises(L.LedgerError, match="quantity_key"):
        L.record(_doubt(0, "offshore depths") | {"id": None}, led)
    with pytest.raises(L.LedgerError, match="quantity_key"):
        L.record({k: v for k, v in _doubt(0, "x", "deep-stuff").items() if k != "id"}, led)
    rec = L.record({k: v for k, v in _doubt(0, "x", "deep-stuff").items() if k != "id"}, led,
                   keys=L.quantity_keys({"quantity_keys": ["deep-stuff"]}))
    assert rec["quantity_key"] == "deep-stuff"


def test_signed_off_region_without_project_ledger_fails(tmp_path, capsys):
    cfg = tmp_path / "r.yaml"
    cfg.write_text(f"region_id: r1\nruns_root: {tmp_path / 'runs'}\nsigned_off: {{by: PI, date: '2026-01-01', scope: all}}\n")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(base_plan(cost_core_hours=1, kind="analysis", track="process",
                                         experiment_key="k/one", title="a tiny unique analysis")))
    code = L.main(["check", str(plan), "--no-shipped", "--region-config", str(cfg)])
    out = json.loads(capsys.readouterr().out)
    assert code == 2 and status(out, "LEDGER_LOOP") == "fail"
    cfg.write_text(f"region_id: r1\nruns_root: {tmp_path / 'runs'}\nsigned_off: null\n")
    L.main(["check", str(plan), "--no-shipped", "--region-config", str(cfg)])
    out = json.loads(capsys.readouterr().out)
    assert status(out, "LEDGER_LOOP") == "warn"


def test_filler_answers_do_not_count():
    lim = dict(L.DEFAULT_LIMITS)
    first = L.check_plan(base_plan(), ship(), [], lim)
    acks = [{"id": h["id"], "same": "no", "what_differs": "x"} for h in first["prior_hits"]]
    aps = [{"id": a["id"], "how_avoided": "x"} for a in first["anti_patterns"]]
    plan = base_plan(external_validation_done=True, cheapest_test_done=True, prior_matches=acks,
                     anti_patterns_checked=aps, external_references=[{"name": "c", "datum": "bsl", "known_bias": "b"}],
                     literature_gate_done=True)
    rep = L.check_plan(plan, ship(), [], lim)
    assert status(rep, "LEDGER_F1_PRIOR") == "fail" and status(rep, "LEDGER_ANTI_PATTERNS") == "fail"
    # external_validation_done without any reference is not a validation
    rep = L.check_plan(base_plan(external_validation_done=True, external_references=[]), ship(), [], lim)
    assert status(rep, "LEDGER_F7_COMPUTE") == "fail"


def test_usage_errors_exit_1_and_text_format(tmp_path, capsys):
    with pytest.raises(SystemExit) as ex:
        L.main(["check"])
    assert ex.value.code == 1
    capsys.readouterr()
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(base_plan()))
    assert L.main(["check", str(plan), "--format", "text"]) == 2
    assert capsys.readouterr().out.startswith("verdict: stop")


def test_v0_lesson_ids_resolve():
    out = L.resolve(ship(), ["L046", "L092"])
    assert {e["id"] for e in out[0]["entries"]} >= {"EXP-124"} and "maps to" in out[0]["note"]
    assert out[1]["entries"] == [] or "no shipped entry" in out[1].get("note", "")


def test_pi_decision_restarts_the_rerun_count(tmp_path):
    esc = {"id": "EL-003", "entry_type": "escalation", "experiment_key": "k/x", "question": "q",
           "triggers": ["LEDGER_LOOP"], "evidence": ["EL-001", "EL-002"], "privacy": "internal",
           "recorded_at": "2026-01-03T10:00:00-08:00"}
    dec = {"id": "EL-004", "entry_type": "decision", "answers": "EL-003", "decision": "one more run with a new start",
           "by": "PI", "evidence": ["decision log D-X011"], "privacy": "internal",
           "recorded_at": "2026-01-04T10:00:00-08:00"}
    rows = [experiment(1, "k/x", False), experiment(2, "k/x", False), esc, dec]
    plan = base_plan(experiment_key="k/x", what_changed="new start family", cost_core_hours=1)
    proj = L.load_ledger(write_jsonl(tmp_path / "l.jsonl", rows), "p")[0]
    assert status(L.check_plan(plan, [], proj, dict(L.DEFAULT_LIMITS)), "LEDGER_LOOP") == "warn"
    rows += [experiment(5, "k/x", False), experiment(6, "k/x", False)]
    proj = L.load_ledger(write_jsonl(tmp_path / "l.jsonl", rows), "p")[0]
    assert status(L.check_plan(plan, [], proj, dict(L.DEFAULT_LIMITS)), "LEDGER_LOOP") == "fail"
    assert L.loops(proj, dict(L.DEFAULT_LIMITS))["loops"][0]["status"] == "fail"


@pytest.mark.parametrize("trig,cid", [
    ({"amendments_of_decision": 2}, "LEDGER_F3_AMENDMENTS"),
    ({"variants_missing_same_reference": 3}, "LEDGER_F4_SHARED_MISS"),
    ({"benchmark_missed_versions": 3}, "LEDGER_F5_BENCHMARK"),
    ({"fix_worsens_other_reference": True}, "LEDGER_F5_BENCHMARK"),
    ({"impossible_values": True}, "LEDGER_F6_GATE"),
    ({"root_cause_claimed": True}, "LEDGER_F8_ROOT_CAUSE"),
])
def test_tree_f_triggers(trig, cid):
    rep = L.check_plan(base_plan(triggers=trig, cost_core_hours=1), [], [], dict(L.DEFAULT_LIMITS))
    assert status(rep, cid) == "fail" and rep["verdict"] == "stop"


def test_cheap_run_after_cheapest_test_passes_compute():
    rep = L.check_plan(base_plan(cost_core_hours=500, kind="validation", cheapest_test_done=True),
                       [], [], dict(L.DEFAULT_LIMITS))
    assert status(rep, "LEDGER_F7_COMPUTE") == "pass"


# ----------------------------------------------------------------------------- record and loops
def test_record_is_append_only_with_locked_ids(tmp_path):
    led = tmp_path / "ledger.jsonl"
    e1 = L.record({k: v for k, v in experiment(1, "k/x", True).items() if k != "id"}, led)
    e2 = L.record({k: v for k, v in experiment(2, "k/x", False).items() if k != "id"}, led)
    assert (e1["id"], e2["id"]) == ("EL-001", "EL-002")
    first_line = led.read_text().splitlines()[0]
    with pytest.raises(L.LedgerError):
        L.record(experiment(1, "k/x", True), led)               # duplicate id
    bad = {k: v for k, v in experiment(3, "k/x", True).items() if k not in ("id", "evidence")}
    with pytest.raises(L.LedgerError):
        L.record(bad, led)                                       # no evidence: never invent
    with pytest.raises(L.LedgerError):
        L.record(experiment(9, "k/x", True), L.SHIPPED)          # shipped ledger is read-only
    assert led.read_text().splitlines()[0] == first_line
    assert len(led.read_text().splitlines()) == 2


def test_loops_report(tmp_path):
    rows = [experiment(1, "k/x", False), experiment(2, "k/x", False),
            experiment(3, "k/y", True, title="grid builder thin slow layer test", question="does the grid builder fail",
                       approach="build thin slow layers and compare with exact 1D times"),
            experiment(4, "k/z", True, title="grid builder thin slow layer test", question="does the grid builder fail",
                       approach="build thin slow layers and compare with exact 1D times")]
    proj = L.load_ledger(write_jsonl(tmp_path / "l.jsonl", rows), "p")[0]
    rep = L.loops(proj, dict(L.DEFAULT_LIMITS))
    assert rep["status"] == "fail"
    assert rep["loops"][0]["experiment_key"] == "k/x" and rep["loops"][0]["status"] == "fail"
    assert rep["near_duplicates"] and set(rep["near_duplicates"][0]["ids"]) == {"EL-003", "EL-004"}


def test_cli_check_exit_codes_and_record(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(base_plan()))
    assert L.main(["check", str(plan), "--escalation-out", str(tmp_path / "esc.md")]) == 2
    assert "Why the agent stopped" in (tmp_path / "esc.md").read_text()
    capsys.readouterr()
    led = tmp_path / "ledger.jsonl"
    small = base_plan(cost_core_hours=1, external_validation_done=True, experiment_key="k/new",
                      kind="analysis", track="process",
                      title="tiny unique smoke test", question="does the smoke test pass",
                      approach="run the smoke test", methods=[], prior_matches=[], anti_patterns_checked=[])
    plan.write_text(json.dumps(small))
    code = L.main(["check", str(plan), "--no-shipped", "--ledger", str(led), "--record"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["recorded"] == "EL-001"
    assert json.loads(led.read_text().splitlines()[0])["entry_type"] == "plan"
    # the open plan entry is seen by the next check of the same key (another session's run)
    L.main(["check", str(plan), "--no-shipped", "--ledger", str(led)])
    out = json.loads(capsys.readouterr().out)
    assert status(out, "LEDGER_LOOP") == "warn"
