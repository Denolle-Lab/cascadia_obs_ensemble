#!/usr/bin/env python3
"""Experiment ledger: look up past experiments, check a plan against the ledger, the anti-patterns
and the loop-breaker triggers (decision tree F), record entries, and find loops.

Commands
  ledger.py search "text" [--ledger P ...] [--no-shipped] [-k 8] [--track T] [--outcome O,O]
                   [--ap AP-10] [--format json|text]
  ledger.py show ID [ID ...] [--ledger P ...]            # EXP-092, an alias (TB-042), D-B122 or AP-10
  ledger.py check PLAN [--ledger P ...] [--region-config R] [--limit key=value ...] [--escalation-out FILE] [--record]
  ledger.py record ENTRY --ledger P [--prefix EL] [--region-config R] [--quantity-keys k1,k2]
  ledger.py keys [--region-config R]                     # the controlled quantity keys for pi-doubt entries
  ledger.py loops --ledger P [--limit key=value ...]
  ledger.py validate --ledger P [--public]

The shipped ledger (knowledge/ledger_public.jsonl: lessons of the Cascadia OBS work, EXP-001..)
is always searched unless --no-shipped. The project ledger (one JSON Lines file per region,
usually <runs_root>/<region_id>/experiment_ledger.jsonl) is passed with --ledger; it is
append-only, written only by `record` (and `check --record`) under a file lock.

With --region-config, `check` and `record` take the project ledger from the config (`project_ledger`,
else <runs_root>/<region_id>/experiment_ledger.jsonl) when --ledger is not given; for a signed-off
region a missing project ledger is a failure, not a warning (the loop-breaker has nothing to count).
The config is read with the region loader: ${SEISMO_*} values come from the site config
(lib/seismo_agents/site.py), and a variable set nowhere is an error naming it, never "no ledger".

PI doubts carry a controlled `quantity_key` (DEFAULT_QUANTITY_KEYS plus the region config's
`quantity_keys`) and the PI's own words in `quantity`; F2 counts doubts by key, and warns on doubts
in other words that share content words with the plan's quantities.

Output is one JSON object on stdout (--format text prints a short summary). Exit codes: 0 ran
(go, go-with-notes, valid); 2 stop, revise or invalid; 1 could not run, usage errors included. Search is lexical (BM25 with the kb tokenizer, ids kept whole); for
semantic search over the same files use `seismo kb` (skill project-memory).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
SKILL_DIR = HERE.parents[1]
PLUGIN = HERE.parents[3]
sys.path.insert(0, str(PLUGIN / "lib"))

from seismo_agents._common import (EXIT_ERROR, EXIT_FAIL, EXIT_OK, CheckResult,  # noqa: E402
                                   now_iso, summarize)
from seismo_agents.kb import bm25_scores, build_lexical, tokenize  # noqa: E402
from seismo_agents.site import SiteConfigError  # noqa: E402

SHIPPED = PLUGIN / "knowledge" / "ledger_public.jsonl"
V0_MAP = SKILL_DIR / "references" / "v0_lesson_map.json"
CUES = SKILL_DIR / "references" / "anti_pattern_cues.json"
ESC_TEMPLATE = SKILL_DIR / "templates" / "escalation.md"

TRACKS = ("catalog-build", "catalog-validate", "tomography", "interpretation", "literature",
          "process", "infrastructure")
OUTCOMES = ("worked", "failed", "looped", "superseded", "abandoned", "paused", "partly", "unresolved")
NEGATIVE = frozenset(OUTCOMES) - {"worked"}
GENERALITY = ("general", "setting-specific", "cascadia-only", "region-specific")
CONFIDENCE = ("high", "medium", "low")
PRIVACY = ("public", "internal", "private-unpublished", "copyrighted-private")
ENTRY_TYPES = ("experiment", "plan", "pi-doubt", "escalation", "decision")
KINDS = ("build", "rerun", "model", "validation", "diagnosis", "analysis", "literature")
DIAGNOSTIC_KINDS = frozenset({"validation", "diagnosis", "literature"})
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ID_RE = re.compile(r"\b(?:[A-Z]{1,4}-\d{2,4}|D-[A-Z]{1,2}\d{2,4})\b")
EMPTY = frozenset({"", "nothing", "none", "n/a", "na", "same", "no change", "unchanged", "-", "unknown"})
# Controlled keys for pi-doubt entries (F2 counts by key; the PI's words stay in `quantity`). A region adds
# its own under `quantity_keys` in the region config.
DEFAULT_QUANTITY_KEYS = ("offshore-depth", "onshore-depth", "depth", "epicentre", "origin-time", "magnitude",
                         "b-value", "completeness", "velocity-model", "travel-time", "station-terms", "association",
                         "picks", "focal-mechanism", "clustering", "interpretation", "other")
KEY_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
STOPWORDS = frozenset("the a an and or of in on at to for are is be was were too this that these those with from "
                      "about why how what which our their its it they them we events event".split())
MIN_ANSWER_CHARS = 25          # answers in prior_matches and anti_patterns_checked: no one-word answers

# Limits of tree F and AP-17. The numbers are proposals from the ledger (tree F, "Confidence"), not
# tested rules; only the PI changes them (record the PI's values in the region config local_rules
# and pass them with --limit).
DEFAULT_LIMITS: dict[str, float] = {
    "reruns_without_change": 2,      # F1, AP-10 stop rule: stop after two reruns that changed nothing
    "pi_doubts": 2,                  # F2: second PI doubt about the same quantity
    "amendments": 2,                 # F3: a third amendment is coming
    "variants_same_miss": 2,         # F4: several variants miss one reference by the same amount
    "benchmark_missed_versions": 3,  # F5: a target missed in three versions
    "big_compute_core_h": 24,        # F7, AP-17: about one core-day
    "ack_k": 5,                      # top search hits whose earlier outcome must be answered
    "min_rel_score": 0.5,            # a hit counts when its score is at least this share of the top
    "near_duplicate_jaccard": 0.6,   # loops: same experiment under two keys
}

EXPERIMENT_REQUIRED = ("id", "track", "title", "date_start", "date_end", "question", "approach",
                       "methods", "outcome", "loop_count", "signal", "root_cause", "cost",
                       "decision_refs", "evidence", "lesson", "agent_rule", "generality", "confidence")
TYPE_REQUIRED = {
    "experiment": EXPERIMENT_REQUIRED + ("privacy",),
    "plan": ("id", "experiment_key", "title", "question", "prediction", "what_changed", "privacy"),
    "pi-doubt": ("id", "date_start", "quantity_key", "quantity", "summary", "evidence", "privacy"),
    "escalation": ("id", "experiment_key", "question", "triggers", "evidence", "privacy"),
    "decision": ("id", "answers", "decision", "by", "evidence", "privacy"),
}
PUBLIC_REQUIRED = ("id", "aliases", "track", "title", "date_start", "date_end", "outcome",
                   "loop_count", "lesson", "agent_rule", "generality", "confidence",
                   "decision_refs", "anti_patterns", "links", "evidence_types", "privacy_public")
TEXT_FIELDS = ("title", "title", "question", "approach", "methods", "signal", "root_cause", "lesson",
               "agent_rule", "loop_broken_by", "experiment_key", "quantity", "summary", "prediction",
               "what_changed", "decision")
HIT_FIELDS = ("id", "entry_type", "title", "track", "outcome", "loop_count", "date_start", "date_end",
              "lesson", "agent_rule", "anti_patterns", "decision_refs", "links", "experiment_key",
              "changed_decision", "privacy")


# ----------------------------------------------------------------------------- loading
class LedgerError(Exception):
    pass


def _read_struct(path: str | Path) -> dict[str, Any]:
    """Read a plan card or an entry: YAML (.yaml/.yml) or JSON. '-' reads JSON from stdin."""
    if str(path) == "-":
        return json.loads(sys.stdin.read())
    p = Path(path)
    text = p.read_text()
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml
        obj = yaml.safe_load(text)
    else:
        obj = json.loads(text)
    if not isinstance(obj, dict):
        raise LedgerError(f"{p}: expected a mapping")
    return obj


def read_region_config(path: str | Path) -> dict[str, Any]:
    """A region config through the region loader, so ${SEISMO_*} values come from the site config
    (lib/seismo_agents/site.py). Unset variables stay visible; region_ledger refuses to use them."""
    from seismo_agents.region import load_config
    return load_config(path)


def region_ledger(cfg: dict | None) -> str | None:
    """The project ledger a region config names: project_ledger, else <runs_root>/<region_id>/experiment_ledger.jsonl.
    A value that still holds a site variable set nowhere raises SiteConfigError (never 'no ledger')."""
    from seismo_agents.site import need_path
    if not cfg:
        return None
    if cfg.get("project_ledger"):
        return need_path(cfg["project_ledger"], "project_ledger")
    if cfg.get("runs_root") and cfg.get("region_id"):
        return f"{need_path(cfg['runs_root'], 'runs_root')}/{cfg['region_id']}/experiment_ledger.jsonl"
    return None


def quantity_keys(cfg: dict | None = None, extra: list[str] | None = None) -> list[str]:
    keys = list(DEFAULT_QUANTITY_KEYS)
    for k in list((cfg or {}).get("quantity_keys") or []) + list(extra or []):
        if str(k) not in keys:
            keys.append(str(k))
    return keys


def _content_words(s: Any) -> set[str]:
    words = re.findall(r"[a-z][a-z0-9-]+", norm(s).replace("-", " "))
    return {w[:-1] if w.endswith("s") and len(w) > 4 else w for w in words if w not in STOPWORDS and len(w) > 2}


def _words_overlap(a: Any, b: Any) -> bool:
    return bool(_content_words(a) & _content_words(b))


def load_ledger(path: str | Path, source: str, strict: bool = True) -> tuple[list[dict], list[str]]:
    """Entries of a JSON Lines ledger with `_source` and `_line`; parse errors are returned."""
    p = Path(path)
    entries, errors = [], []
    if not p.exists():
        return entries, errors
    for n, line in enumerate(p.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{p}:{n}: not JSON ({exc.msg})")
            continue
        if not isinstance(e, dict):
            errors.append(f"{p}:{n}: not an object")
            continue
        e["_source"], e["_line"] = source, n
        e.setdefault("entry_type", "experiment")
        entries.append(e)
    if errors and strict:
        raise LedgerError("; ".join(errors[:5]))
    return entries, errors


def load_all(ledgers: list[str], shipped: bool = True) -> tuple[list[dict], list[dict]]:
    """(shipped entries, project entries)."""
    ship = load_ledger(SHIPPED, "shipped")[0] if shipped else []
    proj: list[dict] = []
    for lp in ledgers:
        proj.extend(load_ledger(lp, str(lp))[0])
    return ship, proj


def own_ids(e: dict) -> set[str]:
    return {str(e.get("id", ""))} | {str(a) for a in e.get("aliases", []) or []}


def norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def meaningful(s: Any) -> bool:
    return norm(s) not in EMPTY


def _flat(v: Any) -> str:
    if isinstance(v, (list, tuple)):
        return " ".join(_flat(x) for x in v)
    if isinstance(v, dict):
        return " ".join(f"{k} {_flat(x)}" for k, x in v.items())
    return "" if v is None else str(v)


def entry_text(e: dict) -> str:
    parts = [_flat(e.get(f)) for f in TEXT_FIELDS]
    parts += [_flat(e.get(f)) for f in ("id", "aliases", "decision_refs", "anti_patterns")]
    return "\n".join(p for p in parts if p)


def withheld(e: dict) -> bool:
    return "details" in e and "question" not in e


# ----------------------------------------------------------------------------- search
def search(entries: list[dict], query: str, k: int = 8, track: str | None = None,
           outcomes: set[str] | None = None, ap: str | None = None) -> list[dict]:
    """Entries whose own id or alias is in the query come first, then BM25 order."""
    if not entries:
        return []
    allowed = [i for i, e in enumerate(entries)
               if (not track or e.get("track") == track)
               and (not outcomes or e.get("outcome") in outcomes)
               and (not ap or ap in (e.get("anti_patterns") or []))]
    if not allowed:
        return []
    sub = [entries[i] for i in allowed]
    tf, vocab, lengths = build_lexical([entry_text(e) for e in sub])
    scores = bm25_scores(query, tf, vocab, lengths)
    qids = set(ID_RE.findall(query))
    exact = [i for i, e in enumerate(sub) if qids & own_ids(e)]
    order = exact + [i for i in sorted(range(len(sub)), key=lambda i: -scores[i])
                     if i not in exact and scores[i] > 0]
    top = max([scores[i] for i in order] + [1e-9])
    hits = []
    for i in order[:k]:
        e = sub[i]
        h = {f: e.get(f) for f in HIT_FIELDS if e.get(f) not in (None, "", [], {})}
        h.update({"source": e["_source"], "entry": i in exact, "score": round(float(scores[i]), 3),
                  "rel_score": 1.0 if i in exact else round(float(scores[i]) / top, 3),
                  "withheld": withheld(e)})
        hits.append(h)
    return hits


def resolve(entries: list[dict], ids: list[str]) -> list[dict]:
    """Entries for ids: own id or alias; D-B numbers and AP ids return every entry that cites them."""
    out = []
    v0 = json.loads(V0_MAP.read_text())["map"] if V0_MAP.exists() else {}
    for q in ids:
        found = [e for e in entries if q in own_ids(e)]
        note = None
        if not found and q in v0:       # a v0 lesson id printed by the lib/ tools (L011, L046, ...)
            found = [e for e in entries if e.get("id") in v0[q]]
            note = (f"v0 lesson {q} maps to {', '.join(v0[q])}" if v0[q]
                    else f"v0 lesson {q}: no shipped entry covers it (CONSTITUTION mapping table)")
        if not found:
            found = [e for e in entries if q in (e.get("decision_refs") or [])
                     or q in (e.get("anti_patterns") or [])]
        rec = {"query": q, "entries": [_public(e) for e in found]}
        if note:
            rec["note"] = note
        out.append(rec)
    return out


def _public(e: dict) -> dict:
    return {k: v for k, v in e.items() if not k.startswith("_")} | {"source": e.get("_source")}


# ----------------------------------------------------------------------------- plan checks
def parse_limits(pairs: list[str]) -> tuple[dict[str, float], list[str]]:
    lim = dict(DEFAULT_LIMITS)
    changed = []
    for p in pairs or []:
        key, _, val = p.partition("=")
        if key not in lim or not val:
            raise LedgerError(f"unknown or empty limit {p!r}; known: {sorted(lim)}")
        lim[key] = float(val)
        changed.append(key)
    return lim, changed


def _num(v: Any) -> float | None:
    try:
        return None if v in (None, "", "unknown") else float(v)
    except (TypeError, ValueError):
        return None


def _quantity_match(a: str, b: str) -> bool:
    a, b = norm(a), norm(b)
    return bool(a and b) and (a == b or a in b or b in a)


def plan_query(plan: dict) -> str:
    return "\n".join(_flat(plan.get(f)) for f in ("title", "question", "approach", "methods",
                                                   "experiment_key", "quantities"))


def same_key_runs(plan: dict, proj: list[dict]) -> tuple[list[dict], list[dict]]:
    """(result entries, open plan entries) of the plan's experiment_key in the project ledger."""
    key = norm(plan.get("experiment_key"))
    if not key:
        return [], []
    results = [e for e in proj if e["entry_type"] == "experiment" and norm(e.get("experiment_key")) == key]
    closed = {str((e.get("links") or {}).get("plan")) for e in results}
    plans = [e for e in proj if e["entry_type"] == "plan" and norm(e.get("experiment_key")) == key
             and str(e.get("id")) not in closed]
    return results, plans


def _order(e: dict) -> tuple[str, int]:
    """Chronological order in the project ledger: recorded_at (filled by the tool), then line."""
    return (str(e.get("recorded_at", "")), int(e.get("_line", 0)))


def no_change_since_decision(key: str, results: list[dict], proj: list[dict]) -> tuple[list[str], str | None]:
    """Runs of `key` that changed no decision, counted after the PI's latest decision on an
    escalation of the same key (a PI decision restarts the count). Returns (ids, decision id)."""
    k = norm(key)
    esc_ids = {e.get("id") for e in proj if e["entry_type"] == "escalation" and norm(e.get("experiment_key")) == k}
    decs = [e for e in proj if e["entry_type"] == "decision"
            and set(e.get("answers") if isinstance(e.get("answers"), list) else [e.get("answers")]) & esc_ids]
    last = max(decs, key=_order, default=None)
    after = [e for e in results if last is None or _order(e) > _order(last)]
    ids = [e["id"] for e in after if e.get("changed_decision") is False
           or (e.get("changed_decision") is None and e.get("outcome") == "looped")]
    return ids, (last or {}).get("id")


def open_escalations(key: str, proj: list[dict]) -> list[dict]:
    key = norm(key)
    answered = set()
    for e in proj:
        if e["entry_type"] == "decision":
            a = e.get("answers")
            answered.update(a if isinstance(a, list) else [a])
    return [e for e in proj if e["entry_type"] == "escalation" and key and norm(e.get("experiment_key")) == key
            and e.get("id") not in answered]


def pi_doubt_count(plan: dict, proj: list[dict]) -> tuple[int, list[str], list[str]]:
    """(count, ids, near ids). A doubt counts when its quantity_key is one of the plan's quantity_keys, or (for
    doubts without a key) when its words contain the plan's quantity. Near: other doubts sharing a content word."""
    qs = [q for q in (plan.get("quantities") or []) if meaningful(q)]
    keys = {norm(k) for k in (plan.get("quantity_keys") or []) if meaningful(k)}
    ids, near = [], []
    for e in proj:
        if e["entry_type"] != "pi-doubt":
            continue
        ek = norm(e.get("quantity_key"))
        if (ek and ek in keys) or (not ek and any(_quantity_match(q, e.get("quantity", "")) for q in qs)):
            ids.append(e["id"])
        elif any(_words_overlap(q, e.get("quantity", "")) or _words_overlap(q, ek) for q in qs + sorted(keys)):
            near.append(e["id"])
    manual = int(_num((plan.get("triggers") or {}).get("pi_doubts_same_quantity")) or 0)
    return max(len(ids), manual), ids, near


def field_triggers(plan: dict, ctx: dict) -> dict[str, str]:
    """Plan-card conditions that point at an anti-pattern (name -> reason)."""
    t = plan.get("triggers") or {}
    kind, track = plan.get("kind"), plan.get("track")
    out: dict[str, str] = {}
    if kind in ("build", "rerun", "model") and not plan.get("external_references"):
        out["no_external_references"] = "no external reference will score the product"
    if (track in ("catalog-build", "catalog-validate", "tomography") and kind in ("build", "rerun", "model")
            and not plan.get("literature_gate_done")):
        out["no_literature_gate"] = "the per-region literature priors gate has not been run"
    if meaningful(plan.get("velocity_model")) and not plan.get("start_model_checked"):
        out["start_model_unchecked"] = "the velocity model's unresolved columns were not compared with published structure"
    if plan.get("shared_with_validation") and not meaningful(plan.get("independent_check")):
        out["shared_validation"] = "the validation shares parts with the product and no independent check covers them"
    if (_num(t.get("variants_missing_same_reference")) or 0) >= 2:
        out["variants_miss"] = "several variants miss the same reference"
    if t.get("failed_blocking_gate"):
        out["gate_failed"] = "a blocking gate failed"
    if t.get("impossible_values"):
        out["impossible"] = "impossible values are present"
    if t.get("workaround_constraint_changed"):
        out["workaround_changed"] = "a workaround's constraint changed"
    if ctx["n_runs"] >= 1:
        out["rerun"] = f"{ctx['n_runs']} earlier run(s) of this experiment_key"
    if (_num(t.get("benchmark_missed_versions")) or 0) >= 1 or t.get("fix_worsens_other_reference"):
        out["benchmark"] = "a benchmark is being chased or a fix worsens another reference"
    if t.get("root_cause_claimed"):
        out["root_cause"] = "the plan names a root cause"
    if track == "interpretation" and plan.get("uses_depth") and not plan.get("depth_gate_passed"):
        out["unsettled_catalog"] = "depth-based interpretation before the depth gate passed"
    refs = plan.get("external_references") or []
    if any(not isinstance(r, dict) or not all(r.get(f) for f in ("datum", "known_bias")) for r in refs):
        out["references_unvetted"] = "a reference lacks its datum or known bias"
    cost = _num(plan.get("cost_core_hours"))
    if cost is not None and cost > ctx["limits"]["big_compute_core_h"]:
        out["big_compute"] = f"{cost:g} core-h planned"
    if ctx["n_doubts"] >= 1:
        out["pi_doubts"] = f"{ctx['n_doubts']} PI doubt(s) about this quantity"
    return out


def match_anti_patterns(plan: dict, hits: list[dict], ctx: dict) -> list[dict]:
    cues = json.loads(CUES.read_text())["patterns"]
    text = plan_query(plan) + "\n" + _flat(plan.get("prediction"))
    ftrig = field_triggers(plan, ctx)
    from_hits: dict[str, list[str]] = {}
    for h in hits:
        for ap in h.get("anti_patterns") or []:
            from_hits.setdefault(ap, []).append(h["id"])
    out = []
    for p in cues:
        reasons, required = [], False
        if p["id"] in from_hits:
            reasons.append("seen in similar ledger entries " + ", ".join(from_hits[p["id"]][:4]))
            required = True
        for f in p["field_triggers"]:
            if f in ftrig:
                reasons.append(f"plan card: {ftrig[f]}")
                required = True
        m = re.search(p["cue_regex"], text, flags=re.I)
        if m:
            reasons.append(f"plan text mentions '{m.group(0)}'")
        if reasons:
            out.append({"id": p["id"], "name": p["name"], "required": required, "reasons": reasons,
                        "stop_rule": p["stop_rule"], "examples": p["examples"][:4]})
    return out


def plan_verdict(res: list[CheckResult]) -> str:
    """stop: a tree-F trigger fired (critical fail) -> escalate to the PI.
    revise: the plan card is incomplete or earlier entries / anti-patterns are unanswered -> fix the card.
    go-with-notes: warnings only. go: all clear. A check that could not run is a stop (rule A4)."""
    if any(r.severity == "critical" and r.status in ("fail", "error") for r in res):
        return "stop"
    if any(r.status in ("fail", "error") for r in res):
        return "revise"
    if any(r.status == "warn" for r in res):
        return "go-with-notes"
    return "go"


def check_plan(plan: dict, ship: list[dict], proj: list[dict], limits: dict[str, float],
               project_ledgers: list[str] | None = None, require_project: bool = False) -> dict[str, Any]:
    """project_ledgers: the --ledger paths (None when the caller passes entries directly). With no
    existing project ledger, reruns and PI doubts cannot be counted: LEDGER_LOOP warns, or fails when
    require_project (a signed-off region config)."""
    res: list[CheckResult] = []
    no_project = project_ledgers is not None and not any(Path(p).exists() for p in project_ledgers)
    t = plan.get("triggers") or {}
    kind = plan.get("kind")

    # Plan card complete (AP-10 stop rule: write the new prediction that would change the decision)
    must = ("prediction", "decision_it_changes", "what_changed", "experiment_key")
    should = ("title", "track", "kind", "question", "approach", "inputs", "quantities", "quantity_keys",
              "cheapest_test")
    miss_must = [f for f in must if not meaningful(plan.get(f)) and not (f == "what_changed" and plan.get(f))]
    miss_should = [f for f in should if not plan.get(f)]
    bad_enum = [f"{f}={plan.get(f)!r}" for f, allowed in (("track", TRACKS), ("kind", KINDS))
                if plan.get(f) and plan.get(f) not in allowed]
    st = "fail" if miss_must or bad_enum else ("warn" if miss_should else "pass")
    res.append(CheckResult("LEDGER_PLAN_COMPLETE", st, ["EXP-123", "EXP-092"], "major",
                           value=miss_must + miss_should + bad_enum,
                           threshold="prediction, decision_it_changes, what_changed, experiment_key filled",
                           message=("missing: " + ", ".join(miss_must + miss_should + bad_enum)) if st != "pass"
                           else "plan card complete"))

    # F1: is the same experiment already in a ledger?
    hits = search(ship + proj, plan_query(plan), k=max(int(limits["ack_k"]), 8))
    considered = [h for h in hits[:int(limits["ack_k"])] if h["rel_score"] >= limits["min_rel_score"]]
    acks = {str(a.get("id")): a for a in (plan.get("prior_matches") or []) if isinstance(a, dict)}
    for e in ship + proj:   # an acknowledgement by alias counts for the entry
        for alias in e.get("aliases") or []:
            if alias in acks and e["id"] not in acks:
                acks[e["id"]] = acks[alias]
    unacked = [h["id"] for h in considered if h.get("outcome") in NEGATIVE and h["id"] not in acks]
    same_nothing = [i for i, a in acks.items() if norm(a.get("same")) in ("yes", "true")
                    and not meaningful(a.get("what_differs"))]
    # an answer must say something: a one-word what_differs does not count as an answer
    thin = sorted({str(i) for i, a in acks.items() if norm(a.get("same")) not in ("yes", "true")
                   and len(norm(a.get("what_differs"))) < MIN_ANSWER_CHARS})
    unacked += [h["id"] for h in considered if h["id"] in thin and h.get("outcome") in NEGATIVE
                and h["id"] not in unacked]
    reuse = [h["id"] for h in considered if h.get("outcome") == "worked"
             and norm((acks.get(h["id"]) or {}).get("same")) in ("yes", "true")]
    if unacked or same_nothing:
        st = "fail"
        msg = []
        if unacked:
            msg.append("read and answer these earlier entries in prior_matches (same?, what differs, at least "
                       f"{MIN_ANSWER_CHARS} characters): " + ", ".join(unacked))
        if same_nothing:
            msg.append("same experiment with nothing changed: " + ", ".join(sorted(set(same_nothing))))
        msg = "; ".join(msg)
    elif reuse:
        st, msg = "warn", "an earlier run of the same experiment worked; reuse its result: " + ", ".join(reuse)
    else:
        st, msg = "pass", f"{len(considered)} close entries answered"
    res.append(CheckResult("LEDGER_F1_PRIOR", st, ["EXP-123", "EXP-202", "EXP-110"],
                           "critical" if same_nothing else "major",
                           value=len(considered), threshold=f"top {int(limits['ack_k'])} hits answered",
                           message=msg, evidence=[h["id"] for h in considered]))

    # Loop: reruns of this experiment_key in the project ledger
    results, open_plans = same_key_runs(plan, proj)
    n_runs = len(results) + len(open_plans)
    no_change, pi_decision = no_change_since_decision(plan.get("experiment_key", ""), results, proj)
    esc = open_escalations(plan.get("experiment_key", ""), proj)
    latest = max(results + open_plans, key=_order, default=None)
    same_inputs = bool(latest) and sorted(map(norm, latest.get("inputs") or [])) == \
        sorted(map(norm, plan.get("inputs") or [])) and not meaningful(plan.get("what_changed"))
    if esc:
        st, msg = "fail", "an escalation for this experiment waits for the PI: " + ", ".join(e["id"] for e in esc)
    elif len(no_change) >= limits["reruns_without_change"]:
        st, msg = "fail", (f"{len(no_change)} earlier runs did not change the decision "
                           f"({', '.join(no_change)}"
                           + (f", counted after the PI decision {pi_decision}" if pi_decision else "")
                           + "); stop and escalate")
    elif same_inputs:
        st, msg = "fail", f"same inputs as {latest['id']} and nothing changed: same experiment twice"
    elif open_plans:
        st, msg = "warn", ("a run of this experiment has no result entry yet (running elsewhere or lost): "
                           + ", ".join(e["id"] for e in open_plans))
    elif n_runs:
        st, msg = "warn", f"run {n_runs + 1} of this experiment; what changed: {plan.get('what_changed')}"
    elif no_project:
        st = "fail" if require_project else "warn"
        msg = ("no project ledger found " + (str(project_ledgers) if project_ledgers else "(none given)")
               + ": earlier runs and PI doubts could not be counted"
               + ("; the region config is signed off, so this blocks: create the project ledger named by the "
                  "config (seed it with the region's PI doubts and open escalations, `seismo ledger record`)"
                  if require_project else "; pass --ledger <runs_root>/<region_id>/experiment_ledger.jsonl or "
                  "--region-config (it is created by the first record)"))
    else:
        st, msg = "pass", "first run of this experiment_key"
    res.append(CheckResult("LEDGER_LOOP", st, ["EXP-123", "EXP-125", "EXP-143", "EXP-092"], "critical",
                           value={"runs": n_runs, "without_change": len(no_change)},
                           threshold=f"stop at {int(limits['reruns_without_change'])} runs without change",
                           message=msg, evidence=[e["id"] for e in results + open_plans + esc]))

    # F2: PI doubts about the same quantity
    n_doubts, doubt_ids, near_ids = pi_doubt_count(plan, proj)
    if n_doubts >= limits["pi_doubts"]:
        st = "warn" if kind in DIAGNOSTIC_KINDS else "fail"
        msg = (f"{n_doubts} PI doubts about {plan.get('quantity_keys') or plan.get('quantities')}: stop building; "
               "compare region by region with published studies and independent catalogs and trace the cause"
               + (" (this plan is that comparison)" if st == "warn" else ""))
    elif near_ids and n_doubts + len(near_ids) >= limits["pi_doubts"]:
        st = "warn"
        msg = (f"{n_doubts} PI doubt(s) under this quantity key, and {len(near_ids)} more in other words that share "
               f"words with it ({', '.join(near_ids)}): read them; if they are about the same quantity, this is the "
               "second doubt (F2): stop building and give the plan the same quantity_key")
    else:
        st, msg = "pass", f"{n_doubts} PI doubt(s) logged for these quantities"
    if not plan.get("quantity_keys") and plan.get("quantities") and st == "pass":
        st, msg = "warn", msg + "; set quantity_keys (seismo ledger keys) so doubts in other words are counted"
    res.append(CheckResult("LEDGER_F2_PI_DOUBTS", st, ["EXP-047", "EXP-208"], "critical", value=n_doubts,
                           threshold=f"< {int(limits['pi_doubts'])}", message=msg, evidence=doubt_ids + near_ids))

    # F3: third amendment of one decision
    am = _num(t.get("amendments_of_decision")) or 0
    st = "fail" if am >= limits["amendments"] and not t.get("shared_cause_test_done") else "pass"
    res.append(CheckResult("LEDGER_F3_AMENDMENTS", st, ["EXP-098"], "critical", value=am,
                           threshold=f"< {int(limits['amendments'])} earlier amendments, or a shared-cause test done",
                           message="write the shared-cause hypothesis and test it before amending again"
                           if st == "fail" else "ok"))

    # F4: several variants miss one reference by about the same amount
    vm = _num(t.get("variants_missing_same_reference")) or 0
    st = "fail" if vm >= limits["variants_same_miss"] and not t.get("shared_component_checked") else "pass"
    res.append(CheckResult("LEDGER_F4_SHARED_MISS", st, ["EXP-066", "EXP-129"], "critical", value=vm,
                           threshold=f"< {int(limits['variants_same_miss'])}, or the shared component checked",
                           message="look for the shared component (forward code, corrections, the reference) "
                           "before another variant" if st == "fail" else "ok"))

    # F5: single-benchmark chase
    bm = _num(t.get("benchmark_missed_versions")) or 0
    worse = bool(t.get("fix_worsens_other_reference"))
    st = "fail" if bm >= limits["benchmark_missed_versions"] or worse else "pass"
    res.append(CheckResult("LEDGER_F5_BENCHMARK", st, ["EXP-052", "EXP-113"], "critical",
                           value={"missed_versions": bm, "worsens_other": worse},
                           threshold=f"< {int(limits['benchmark_missed_versions'])} versions; no fix that worsens another reference",
                           message="stop tuning to the benchmark; ask whether the metric can see the larger error, "
                           "escalate with both numbers" if st == "fail" else "ok"))

    # F6: failed gate, impossible value, workaround whose constraint changed
    f6 = [k for k in ("failed_blocking_gate", "impossible_values", "workaround_constraint_changed") if t.get(k)]
    st = ("warn" if kind == "diagnosis" else "fail") if f6 else "pass"
    res.append(CheckResult("LEDGER_F6_GATE", st, ["EXP-058", "EXP-212", "EXP-211"], "critical", value=f6,
                           threshold="none set",
                           message=("escalate now: " + ", ".join(f6) +
                                    ("; a diagnosis that traces the cause may run, nothing builds on it" if st == "warn"
                                     else "")) if f6 else "ok"))

    # F7: large compute before external validation or before the cheapest test
    cost = _num(plan.get("cost_core_hours"))
    big = limits["big_compute_core_h"]
    if cost is None:
        st, msg = "warn", "estimate the cost in core-hours"
    elif cost > big and kind not in DIAGNOSTIC_KINDS and (not plan.get("external_validation_done")
                                                         or not plan.get("external_references")):
        st, msg = "fail", (f"{cost:g} core-h before the product passed its external gates; "
                           "validate the mean product first"
                           + (" (external_validation_done is true but external_references is empty)"
                              if plan.get("external_validation_done") else ""))
    elif cost > big and not plan.get("cheapest_test_done"):
        st, msg = "fail", f"{cost:g} core-h before the cheapest test ({plan.get('cheapest_test') or 'not named'})"
    else:
        st, msg = "pass", f"{cost:g} core-h"
    selfrep = {k: plan.get(k) for k in ("external_validation_done", "cheapest_test_done", "literature_gate_done",
                                        "start_model_checked") if k in plan}
    res.append(CheckResult("LEDGER_F7_COMPUTE", st, ["EXP-092", "EXP-028", "EXP-102"], "critical", value=cost,
                           threshold=f"<= {big:g} core-h, or external validation and the cheapest test done",
                           unit="core-h", message=msg + (f"; self-reported: {selfrep}" if selfrep else "")))

    # F8: a root cause stays a candidate until fix-and-rescore
    if t.get("root_cause_claimed") and not t.get("fix_and_score_done"):
        st, msg = "fail", "call it a candidate cause until a fix-and-rescore test moves the target metric"
    elif t.get("root_cause_claimed") and len(plan.get("candidate_causes") or []) < 4:
        st, msg = "warn", "list at least four candidate causes with the signature each predicts"
    else:
        st, msg = "pass", "ok"
    res.append(CheckResult("LEDGER_F8_ROOT_CAUSE", st, ["EXP-267", "EXP-064"], "critical", message=msg,
                           threshold="fix-and-score done before a cause is named"))

    # Anti-patterns: every pattern raised by similar entries or by the plan card must be answered
    ctx = {"n_runs": n_runs, "n_doubts": n_doubts, "limits": limits}
    aps = match_anti_patterns(plan, considered, ctx)
    answered = {str(a.get("id")) for a in (plan.get("anti_patterns_checked") or [])
                if isinstance(a, dict) and meaningful(a.get("how_avoided"))
                and len(norm(a.get("how_avoided"))) >= MIN_ANSWER_CHARS}
    open_aps = [a["id"] for a in aps if a["required"] and a["id"] not in answered]
    res.append(CheckResult("LEDGER_ANTI_PATTERNS", "fail" if open_aps else "pass",
                           [a["id"] for a in aps if a["required"]] or ["EXP-123"], "major",
                           value=open_aps, threshold="every required pattern answered in anti_patterns_checked",
                           message=("answer how the plan avoids (at least "
                                    f"{MIN_ANSWER_CHARS} characters, naming the check or evidence): "
                                    + ", ".join(open_aps)) if open_aps
                           else f"{len(aps)} pattern(s) listed, required ones answered"))

    v = plan_verdict(res)
    return {"schema": "seismo-agents/ledger-check/1", "checked_at": now_iso(),
            "plan": {k: plan.get(k) for k in ("title", "experiment_key", "kind", "track")},
            "verdict": v,
            "summary": summarize(res), "checks": [r.to_dict() for r in res],
            "prior_hits": hits, "anti_patterns": aps}


def render_escalation(plan: dict, report: dict) -> str:
    fired = [c for c in report["checks"] if c["status"] in ("fail", "error") and c["severity"] == "critical"]
    todo = [c for c in report["checks"] if c["status"] in ("fail", "error") and c["severity"] != "critical"]
    trig = "\n".join(f"- {c['check_id']} ({', '.join(c['lesson_ids'])}): {c['message']}" for c in fired) or "- none"
    if todo:
        trig += "\n\nAlso open in the plan card (answer before any run):\n" + "\n".join(
            f"- {c['check_id']}: {c['message']}" for c in todo)
    rows = "\n".join(f"| {h['id']} | {str(h.get('title', ''))[:90]} | {h.get('outcome', '')} | "
                     f"{h.get('loop_count') if h.get('loop_count') is not None else ''} | "
                     f"{str(h.get('lesson', ''))[:120]} |" for h in report["prior_hits"][:8])
    return ESC_TEMPLATE.read_text().format(
        title=plan.get("title", ""), checked_at=report["checked_at"],
        experiment_key=plan.get("experiment_key", ""), question=plan.get("question", ""),
        prediction=plan.get("prediction", ""), triggers=trig, prior_rows=rows or "| | | | | |")


# ----------------------------------------------------------------------------- record, validate, loops
def validate_entry(e: dict, public: bool = False) -> list[str]:
    errs = []
    et = e.get("entry_type", "experiment")
    if public:
        req = PUBLIC_REQUIRED
    elif et not in ENTRY_TYPES:
        return [f"entry_type {et!r} not in {ENTRY_TYPES}"]
    else:
        req = TYPE_REQUIRED[et]
    for f in req:
        if f not in e or (e[f] in (None, "", [], {}) and f not in ("loop_count", "decision_refs", "anti_patterns",
                                                                   "links", "methods", "aliases")):
            errs.append(f"missing {f}")
    if et == "experiment" or public:
        for f, allowed in (("track", TRACKS), ("outcome", OUTCOMES), ("generality", GENERALITY),
                           ("confidence", CONFIDENCE)):
            if f in e and e[f] not in allowed:
                errs.append(f"{f}={e[f]!r} not in {allowed}")
        lc = e.get("loop_count")
        if lc is not None and (not isinstance(lc, int) or lc < 0):
            errs.append("loop_count must be a non-negative integer or null")
        for f in ("methods", "decision_refs"):
            if f in e and not isinstance(e[f], list):
                errs.append(f"{f} must be a list")
    if not public and "evidence" in req and not isinstance(e.get("evidence"), list):
        errs.append("evidence must be a non-empty list of path#section or decision ids")
    if "privacy" in e and e["privacy"] not in PRIVACY:
        errs.append(f"privacy={e['privacy']!r} not in {PRIVACY}")
    ds = e.get("date_start")
    if ds not in (None, "unknown") and not DATE_RE.match(str(ds)):
        errs.append(f"date_start {ds!r} is not YYYY-MM-DD or unknown")
    de = e.get("date_end")
    if de not in (None, "unknown", "open") and not DATE_RE.match(str(de)):
        errs.append(f"date_end {de!r} is not YYYY-MM-DD, open or unknown")
    return errs


def _is_shipped(path: str | Path) -> bool:
    return Path(path).resolve() == SHIPPED.resolve()


def record(entry: dict, ledger: str | Path, prefix: str = "EL", keys: list[str] | None = None) -> dict:
    if _is_shipped(ledger):
        raise LedgerError("the shipped ledger is read-only; record into the project ledger")
    if entry.get("entry_type") == "pi-doubt":
        allowed = keys or list(DEFAULT_QUANTITY_KEYS)
        k = str(entry.get("quantity_key") or "")
        if not KEY_RE.match(k) or k not in allowed:
            raise LedgerError(f"pi-doubt needs quantity_key from the controlled list {allowed} (add region keys "
                              f"under quantity_keys in the region config); got {k!r}. Keep the PI's words in quantity")
    p = Path(ledger)
    p.parent.mkdir(parents=True, exist_ok=True)
    entry = {k: v for k, v in entry.items() if not k.startswith("_")}
    entry.setdefault("entry_type", "experiment")
    with open(str(p) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing, errors = load_ledger(p, str(p), strict=False)
        if errors:
            raise LedgerError("project ledger has unreadable lines; fix them first: " + "; ".join(errors[:3]))
        ids = {e.get("id") for e in existing}
        if entry.get("id"):
            if entry["id"] in ids:
                raise LedgerError(f"id {entry['id']} exists; the ledger is append-only (link a correction "
                                  "with links.corrects)")
        else:
            nums = [int(m.group(1)) for i in ids if (m := re.fullmatch(re.escape(prefix) + r"-(\d+)", str(i)))]
            entry["id"] = f"{prefix}-{(max(nums) + 1 if nums else 1):03d}"
        entry["recorded_at"] = now_iso()
        errs = validate_entry(entry)
        if errs:
            raise LedgerError("entry not recorded: " + "; ".join(errs))
        with open(p, "a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fcntl.flock(lock, fcntl.LOCK_UN)
    return entry


def plan_entry(plan: dict, report: dict) -> dict:
    keep = ("experiment_key", "title", "track", "kind", "question", "approach", "inputs", "quantities",
            "prediction", "decision_it_changes", "what_changed", "cost_core_hours")
    e = {k: plan.get(k) for k in keep if plan.get(k) not in (None, "", [])}
    e.update({"entry_type": "plan", "check_verdict": report["verdict"],
              "privacy": plan.get("privacy", "internal"),
              "prior_matches": [a.get("id") for a in plan.get("prior_matches") or [] if isinstance(a, dict)]})
    return e


def _tokens(e: dict) -> set[str]:
    return set(tokenize(" ".join(_flat(e.get(f)) for f in ("title", "question", "approach"))))


def loops(proj: list[dict], limits: dict[str, float]) -> dict[str, Any]:
    groups: dict[str, list[dict]] = {}
    for e in proj:
        if e["entry_type"] in ("experiment", "plan") and meaningful(e.get("experiment_key")):
            groups.setdefault(norm(e["experiment_key"]), []).append(e)
    out_groups, worst = [], "pass"
    for key, es in groups.items():
        results, plans = same_key_runs({"experiment_key": key}, proj)
        n_runs = len(results) + len(plans)
        no_change, pi_decision = no_change_since_decision(key, results, proj)
        esc = [e["id"] for e in proj if e["entry_type"] == "escalation" and norm(e.get("experiment_key")) == key]
        pending = [e["id"] for e in open_escalations(key, proj)]
        if len(no_change) >= limits["reruns_without_change"] and not pending:
            st = "fail"
        elif n_runs >= 2 or pending:
            st = "warn"
        else:
            continue
        worst = "fail" if st == "fail" else ("warn" if worst == "pass" else worst)
        out_groups.append({"experiment_key": key, "status": st, "runs": n_runs, "without_change": no_change,
                           "outcomes": [e.get("outcome") for e in results], "ids": [e["id"] for e in es],
                           "escalations": esc, "pending_escalations": pending,
                           "last_pi_decision": pi_decision})
    # the same experiment under different keys
    exps = [e for e in proj if e["entry_type"] == "experiment"]
    near = []
    for i in range(len(exps)):
        ti = _tokens(exps[i])
        for j in range(i + 1, len(exps)):
            if norm(exps[i].get("experiment_key")) == norm(exps[j].get("experiment_key")):
                continue
            tj = _tokens(exps[j])
            jac = len(ti & tj) / max(len(ti | tj), 1)
            if jac >= limits["near_duplicate_jaccard"]:
                near.append({"ids": [exps[i]["id"], exps[j]["id"]], "jaccard": round(jac, 2),
                             "keys": [exps[i].get("experiment_key"), exps[j].get("experiment_key")]})
    if near and worst == "pass":
        worst = "warn"
    doubts: dict[str, list[str]] = {}
    words: dict[str, str] = {}
    for e in proj:
        if e["entry_type"] == "pi-doubt":
            k = norm(e.get("quantity_key")) or norm(e.get("quantity"))
            doubts.setdefault(k, []).append(e["id"])
            words[k] = words.get(k, "") + " " + norm(e.get("quantity"))
    hot = {q: ids for q, ids in doubts.items() if len(ids) >= limits["pi_doubts"]}
    if hot:
        worst = "fail"
    # doubts recorded under different keys or words that may be about one quantity
    near_doubts = []
    ks = sorted(doubts)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            if _words_overlap(ks[i] + " " + words[ks[i]], ks[j] + " " + words[ks[j]]):
                near_doubts.append({"quantities": [ks[i], ks[j]], "ids": doubts[ks[i]] + doubts[ks[j]]})
    if near_doubts and worst == "pass":
        worst = "warn"
    return {"schema": "seismo-agents/ledger-loops/1", "checked_at": now_iso(), "status": worst,
            "loops": out_groups, "near_duplicates": near, "pi_doubts": doubts, "pi_doubt_stops": hot,
            "pi_doubt_near": near_doubts}


# ----------------------------------------------------------------------------- command line
def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def _text_hits(hits: list[dict]) -> None:
    for h in hits:
        lc = f", loops {h['loop_count']}" if h.get("loop_count") else ""
        print(f"{h['id']} [{h.get('outcome', h.get('entry_type'))}{lc}] {h.get('title', '')}  ({h['source']}, "
              f"score {h['score']})")
        if h.get("lesson"):
            print(f"    lesson: {h['lesson']}")
        if h.get("agent_rule"):
            print(f"    rule:   {h['agent_rule']}")


class _Parser(argparse.ArgumentParser):
    """Usage errors exit 1 (could not run), never 2 (which means revise, stop or invalid)."""
    def error(self, message: str) -> None:  # type: ignore[override]
        _print({"status": "error", "message": f"usage: {message}", "usage": self.format_usage().strip()})
        sys.exit(EXIT_ERROR)


def _text_report(rep: dict) -> None:
    print(f"verdict: {rep.get('verdict')}  ({rep.get('plan', {}).get('experiment_key')})")
    for c in rep.get("checks", []):
        if c["status"] != "pass":
            print(f"  {c['status']:5s} {c['check_id']}: {c['message']}")
    if rep.get("escalation_draft"):
        print(f"  escalation draft: {rep['escalation_draft']}")


def main(argv: list[str] | None = None) -> int:
    ap = _Parser(prog="ledger.py", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_Parser)
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=8)
    s.add_argument("--track")
    s.add_argument("--outcome", help="comma-separated outcomes")
    s.add_argument("--ap", help="anti-pattern id, e.g. AP-10")
    sh = sub.add_parser("show")
    sh.add_argument("ids", nargs="+")
    c = sub.add_parser("check")
    c.add_argument("plan")
    c.add_argument("--limit", action="append", default=[], help="key=value; PI-set values only")
    c.add_argument("--escalation-out")
    c.add_argument("--record", action="store_true", help="append a plan entry to the first --ledger on go")
    r = sub.add_parser("record")
    r.add_argument("entry", help="entry file (.json/.yaml) or - for JSON on stdin")
    r.add_argument("--prefix", default="EL")
    r.add_argument("--quantity-keys", default="", help="extra controlled quantity keys (comma list)")
    lo = sub.add_parser("loops")
    lo.add_argument("--limit", action="append", default=[])
    va = sub.add_parser("validate")
    va.add_argument("--public", action="store_true", help="the shipped public format")
    ke = sub.add_parser("keys", help="the controlled quantity keys for pi-doubt entries")
    for p in (s, sh, c, r, lo, va, ke):
        p.add_argument("--ledger", action="append", default=[], help="project ledger (JSON Lines); repeatable")
        p.add_argument("--format", default="json", choices=["json", "text"])
        p.add_argument("--region-config", default=None,
                       help="region config: project ledger (project_ledger or runs_root), quantity keys, sign-off")
        if p in (s, sh, c):
            p.add_argument("--no-shipped", action="store_true", help="leave out knowledge/ledger_public.jsonl")
    a = ap.parse_args(argv)
    try:
        cfg = read_region_config(a.region_config) if a.region_config else None
        if cfg is not None and not a.ledger and a.cmd in ("check", "record", "loops", "search", "show"):
            lp = region_ledger(cfg)
            if lp:
                a.ledger = [lp]
        if a.cmd == "keys":
            _print({"quantity_keys": quantity_keys(cfg),
                    "note": "pi-doubt entries take one of these as quantity_key; the PI's words go in quantity"})
            return EXIT_OK
        if a.cmd == "search":
            ship, proj = load_all(a.ledger, not a.no_shipped)
            outs = set(a.outcome.split(",")) if a.outcome else None
            hits = search(ship + proj, a.query, a.k, a.track, outs, a.ap)
            if a.format == "text":
                _text_hits(hits)
            else:
                _print({"query": a.query, "n_entries": len(ship) + len(proj), "hits": hits})
            return EXIT_OK
        if a.cmd == "show":
            ship, proj = load_all(a.ledger, not a.no_shipped)
            _print(resolve(ship + proj, a.ids))
            return EXIT_OK
        if a.cmd == "check":
            limits, changed = parse_limits(a.limit)
            ship, proj = load_all(a.ledger, not a.no_shipped)
            plan = _read_struct(a.plan)
            rep = check_plan(plan, ship, proj, limits, project_ledgers=a.ledger,
                             require_project=bool(cfg and cfg.get("signed_off")))
            rep["limits"] = {"values": limits, "overridden": changed}
            if a.escalation_out and rep["verdict"] == "stop":
                Path(a.escalation_out).write_text(render_escalation(plan, rep))
                rep["escalation_draft"] = str(a.escalation_out)
            if a.record and rep["verdict"] in ("go", "go-with-notes"):
                if not a.ledger:
                    raise LedgerError("--record needs --ledger <project ledger>")
                rep["recorded"] = record(plan_entry(plan, rep), a.ledger[0])["id"]
            if a.format == "text":
                _text_report(rep)
            else:
                _print(rep)
            return EXIT_FAIL if rep["verdict"] in ("stop", "revise") else EXIT_OK
        if a.cmd == "record":
            if len(a.ledger) != 1:
                raise LedgerError("record needs exactly one --ledger")
            keys = quantity_keys(cfg, [k for k in a.quantity_keys.split(",") if k])
            _print({"recorded": record(_read_struct(a.entry), a.ledger[0], a.prefix, keys)})
            return EXIT_OK
        if a.cmd == "loops":
            limits, _ = parse_limits(a.limit)
            proj = load_all(a.ledger, False)[1]
            rep = loops(proj, limits)
            _print(rep)
            return EXIT_FAIL if rep["status"] == "fail" else EXIT_OK
        if a.cmd == "validate":
            paths = a.ledger or ([str(SHIPPED)] if a.public else [])
            if not paths:
                raise LedgerError("validate needs --ledger (or --public for the shipped ledger)")
            report = []
            for lp in paths:
                es, errors = load_ledger(lp, lp, strict=False)
                seen: dict[str, int] = {}
                for e in es:
                    for err in validate_entry(e, public=a.public):
                        errors.append(f"{lp}:{e['_line']} {e.get('id')}: {err}")
                    if e.get("id") in seen:
                        errors.append(f"{lp}:{e['_line']}: duplicate id {e.get('id')} (first at line {seen[e['id']]})")
                    seen.setdefault(e.get("id"), e["_line"])
                report.append({"ledger": lp, "entries": len(es), "errors": errors})
            ok = all(not r["errors"] for r in report)
            _print({"valid": ok, "ledgers": report})
            return EXIT_OK if ok else EXIT_FAIL
    except (LedgerError, OSError, ValueError, SiteConfigError) as exc:
        _print({"status": "error", "message": str(exc)})
        return EXIT_ERROR
    return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
