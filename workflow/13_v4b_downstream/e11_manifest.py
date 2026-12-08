"""Interpretation stage, study 20261207-v4b-downstream (exploratory (v4B), not gated; no v4B number here). Usage:
  python e11_manifest.py <params_json_path>
Write interpret/manifest.json in the seismo-agents contract format (sha256 list) with `seismo provenance manifest
write`. Input list: the paths of the earlier md5 manifest (kept in logs/) plus the verifier tables read by the fixes."""
import json, subprocess, sys
from pathlib import Path

RD = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/interpret")
STUDY = RD.parent
old = json.loads((RD / "logs/manifest_md5_before_contract.json").read_text())


def role(p):
    if "/catalog_v" in p and p.endswith(".csv") and "clusters" not in p:
        return "catalog version file, read for the depth-free version tables"
    if "clusters" in p:
        return "clustering outputs of an earlier version (reference)"
    if "/characterize/" in p:
        return "characterization table (EL-035)"
    if "/literature/" in p:
        return "literature priors and checks (EL-019, EL-022)"
    if "/s1_v4b/scoping/" in p:
        return "S1 scoping README (EL-040), read for C20"
    if "anss_" in p:
        return "ComCat/ANSS reference events"
    return "input"


inputs = [f"{p}::{role(p)}" for p in old["inputs"]]
for p, r in [
        (STUDY / "verify/B/new_test/results/decision_table.csv", "verifier B second-method decision table (EL-041)"),
        (STUDY / "verify/B/new_test/results/primary_W5km1d_per_segment.csv", "verifier B second-method per segment (EL-041)"),
        (STUDY / "verify/B/new_test/results/posthoc_largest_clusters_v61.csv", "verifier B post hoc typing check (EL-041)"),
        (STUDY / "verify/B/new_test/results/swarm_share_second_method.csv", "verifier B second-method shares (EL-041)"),
        (STUDY / "verify/B/new_test/METHOD_DECLARED.md", "verifier B method declaration (EL-041)"),
        (STUDY / "verify/B/README.md", "verifier B report (EL-041)"),
        (STUDY / "verify/B/verification_table.csv", "verifier B verification table (EL-041)"),
        (STUDY / "verify/B/novelty.md", "verifier B novelty note (EL-041)"),
        (STUDY / "verify/B/literature_spotchecks.csv", "verifier B literature spot checks (EL-041)"),
        (STUDY / "verify/A/README.md", "verifier A report (EL-042)"),
        (STUDY / "verify/A/verification_table.csv", "verifier A verification table (EL-042)")]:
    inputs.append(f"{p}::{r}")

skip = {"manifest.json"}
outputs = []
for f in sorted(RD.rglob("*")):
    if f.is_dir() or f.name in skip or f.relative_to(RD).parts[0] == "checks":
        continue
    outputs.append(str(f.relative_to(RD)))

code = list(old["code"].keys()) + [
    "/home/mdenolle/wt_agents_v1/plugins/seismo-agents/skills/catalog-interpret/scripts/interpret_tools.py"]
tools = [{"name": Path(c).name, "path": c} for c in code]
params = {"label": "exploratory (v4B), not gated", "privacy": "PRIVATE (v4B unpublished)", "plan": "EL-036",
          "experiment_key": "interpretation/catalog-v4B/claims-register",
          "ledger": {"first_outcome": "EL-037", "escalation": "EL-038", "verifiers": ["EL-041", "EL-042"],
                     "s1_scoping": "EL-040"},
          "revision": "fixes after verifiers B (EL-041) and A (EL-042), 2026-12-08 00:41-01:00 PST",
          "compute": "under 0.1 core-h in total; fixes under 0.01 core-h; 1 core; nice 10",
          "depth": "not an input of any claim",
          "previous_manifest": "logs/manifest_md5_before_contract.json (path:md5 format, 00:17:31 PST)", "started_at_source": "EL-037 cost field (agent wall time about 23:40 PST)"}
pf = Path(sys.argv[1])
pf.write_text(json.dumps(params))
tf = pf.with_name("manifest_tools.json")
tf.write_text(json.dumps(tools))
cmd = ["/home/mdenolle/wt_agents_v1/plugins/seismo-agents/bin/seismo", "provenance", "manifest", "write", str(RD),
       "--stage", "interpretation", "--agent", "interpretation", "--region", "cascadia",
       "--study", "20261207-v4b-downstream", "--started-at", "2026-12-07T23:40:00-08:00",
       "--code-repo", "/home/mdenolle/wt_v4b_ds", "--params", f"@{pf}", "--tools", f"@{tf}",
       "--notes", "exploratory (v4B), not gated; private; see README.md. Catalog files are listed with descriptive "
                  "roles (read for depth-free tables); the battery's depth checks ran at ingest.",
       "--inputs", *inputs, "--outputs", *outputs]
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.returncode)
print(r.stdout[-2000:])
print(r.stderr[-3000:])
