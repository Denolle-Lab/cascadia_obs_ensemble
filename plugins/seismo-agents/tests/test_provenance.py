"""provenance manifest, downstream and licence-scan on synthetic run trees and repositories."""
from __future__ import annotations

import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures_a2 import GitRepo, by_id, run_cli, status_of  # noqa: E402

from seismo_agents import provenance  # noqa: E402
from seismo_agents._common import sha256  # noqa: E402

FAKE_FORTRAN = "c  tomoDD: double-difference tomography (synthetic stand-in for a test)\n      program main\n      end\n"


def make_run(root: Path, name: str, inputs: list[Path], outputs: dict[str, str], stage: str = "stage") -> Path:
    rd = root / "synthetic" / "20261205-test" / name
    (rd / "outputs").mkdir(parents=True, exist_ok=True)
    outs = []
    for rel, text in outputs.items():
        (rd / rel).write_text(text)
        outs.append(str(rd / rel) + "::product")
    provenance.write_manifest(rd, stage=stage, agent="test", inputs=[str(p) + "::catalog" for p in inputs],
                              outputs=outs)
    return rd


def test_manifest_write_and_verify_catches_modified_file(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text("event_id,lat\n1,45.0\n")
    rd = tmp_path / "runs" / "synthetic" / "20261205-test" / "relocation"
    code, out = run_cli("provenance", "manifest", "start", rd, "--stage", "relocation", "--agent", "relocation")
    assert code == 0
    started = out["started_at"]
    (rd / "outputs").mkdir()
    (rd / "outputs" / "cat.csv").write_text("event_id,lat\n1,45.01\n")
    code, out = run_cli("provenance", "manifest", "write", rd, "--stage", "relocation", "--agent", "relocation",
                        "--inputs", f"{raw}::catalog::CC-BY-4.0", "--outputs", "outputs/cat.csv::catalog",
                        "--params", '{"vel": "1d"}', "--tools", '[{"name": "toy", "version": "1"}]')
    assert code == 0, out
    m = json.loads((rd / "manifest.json").read_text())
    assert m["schema"] == "seismo-agents/manifest/1"
    assert m["started_at"] == started and m["finished_at"]
    assert m["region_id"] == "synthetic" and m["study_id"] == "20261205-test"
    assert m["inputs"][0]["sha256"] == sha256(raw) and m["inputs"][0]["licence"] == "CC-BY-4.0"
    assert m["outputs"][0]["path"] == "outputs/cat.csv"
    assert m["params"] == {"vel": "1d"} and "plugin_version" in m["code"]
    code, out = run_cli("provenance", "manifest", "verify", rd)
    assert code == 0 and status_of(out, "PROVENANCE_MANIFEST") == "pass"
    (rd / "outputs" / "cat.csv").write_text("event_id,lat\n1,45.02\n")          # edited after the fact
    code, out = run_cli("provenance", "manifest", "verify", rd)
    assert code == 2 and status_of(out, "PROVENANCE_MANIFEST") == "fail"
    assert "outputs/cat.csv" in out["checks"][0]["message"]
    raw.unlink()                                                             # missing input
    checks, _ = provenance.verify_manifest(rd)
    assert "input missing" in checks[0].message


def test_manifest_hashes_directories(tmp_path):
    rd = tmp_path / "run"
    (rd / "outputs" / "grid").mkdir(parents=True)
    (rd / "outputs" / "grid" / "a.txt").write_text("a")
    m = provenance.write_manifest(rd, "model", "tomography", outputs=[str(rd / "outputs" / "grid")])
    assert m["outputs"][0]["kind"] == "dir" and m["outputs"][0]["n_files"] == 1
    (rd / "outputs" / "grid" / "b.txt").write_text("b")
    checks, _ = provenance.verify_manifest(rd)
    assert checks[0].status == "fail"


def test_downstream_finds_transitive_dependants(tmp_path):
    runs = tmp_path / "runs"
    raw = tmp_path / "picks_v1.csv"
    raw.write_text("pick data v1\n")
    other = tmp_path / "other.csv"
    other.write_text("unrelated\n")
    a = make_run(runs, "relocation", [raw], {"outputs/cat.csv": "catalog from v1"})
    b = make_run(runs, "characterization", [a / "outputs" / "cat.csv"], {"outputs/mags.csv": "mags", "outputs/mc.csv": "mc"})
    c = make_run(runs, "unrelated", [other], {"outputs/x.csv": "x"})
    code, out = run_cli("provenance", "downstream", raw, "--runs-root", runs, "--out", tmp_path / "table.csv")
    assert code == 2, out
    prods = {Path(r["product"]).name: r for r in out["products"]}
    assert set(prods) == {"cat.csv", "mags.csv", "mc.csv"}
    assert prods["cat.csv"]["depth"] == 1 and prods["mags.csv"]["depth"] == 2
    assert all(c.name not in r["run_dir"] for r in out["products"])
    assert status_of(out, "PROVENANCE_DOWNSTREAM") == "fail"
    assert len(pd.read_csv(tmp_path / "table.csv")) == 3
    # decisions next to the outputs clear the check; a sha prefix works as the target
    (a / "outputs" / "decisions.csv").write_text("product,decision,reason\ncat.csv,rerun,picks corrected\n")
    (b / "outputs" / "decisions.csv").write_text("product,decision,reason\n*,keep,magnitudes do not use locations\n")
    code, out = run_cli("provenance", "downstream", sha256(raw)[:12], "--runs-root", runs)
    assert code == 0, out
    assert {r["decision"] for r in out["products"]} == {"rerun", "keep"}
    # an invalid decision does not count
    (b / "outputs" / "decisions.csv").write_text("product,decision,reason\n*,maybe,\n")
    rows, checks, _ = provenance.downstream(str(raw), runs)
    assert by_id(checks, "PROVENANCE_DOWNSTREAM").status == "fail"


def test_licence_scan_git_index(tmp_path):
    repo = GitRepo(tmp_path / "repo")
    repo.write("tools/run_tomo.py", "# wrapper that calls a bring-your-own tomoDD binary\n")
    repo.write("tools/ph2dt.f", "c  ph2dt from the hypoDD package (allowed)\n")
    repo.commit("clean")
    code, out = run_cli("provenance", "licence-scan", "--git-index", repo.path)
    assert code == 0, out
    assert status_of(out, "LICENCE_SCAN") == "pass"
    repo.write("vendor/src/tomoDD.f", FAKE_FORTRAN)                 # planted, only staged
    repo.write("vendor/src/lsqr.f", "      subroutine lsqr\n      end\n")
    repo.write("vendor/src/hidden.f", FAKE_FORTRAN)
    repo.git("add", "vendor")
    code, out = run_cli("provenance", "licence-scan", "--git-index", repo.path)
    assert code == 2
    assert status_of(out, "LICENCE_SCAN") == "fail" and out["verdict"] == "block"
    hits = {h["path"]: h["reason"] for h in out["hits"]}
    assert hits["vendor/src/tomoDD.f"] == "name"
    assert hits["vendor/src/hidden.f"] == "header"
    assert hits["vendor/src/lsqr.f"] == "same directory as restricted source"
    assert "tools/run_tomo.py" not in hits and "tools/ph2dt.f" not in hits
    assert "tomography" not in json.dumps(out)                     # paths only, never content


def test_licence_scan_tar_and_zip_archives(tmp_path):
    def add(t: tarfile.TarFile, name: str, data: bytes) -> None:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))

    tgz = tmp_path / "bundle.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        add(t, "bundle/bin/tomoDD-SE", b"\x7fELF\x00\x00binary")
        add(t, "bundle/src/solver.f", FAKE_FORTRAN.encode())
        add(t, "bundle/README.md", b"mentions tomoDD in prose only")
        add(t, "bundle/bin/ph2dt", b"\x7fELF\x00allowed")
    code, out = run_cli("provenance", "licence-scan", "--archive", tgz)
    assert code == 2
    assert {h["path"] for h in out["hits"]} == {"bundle/bin/tomoDD-SE", "bundle/src/solver.f"}
    zp = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("deposit/PATCH_01_tomoDD_fix.diff", "--- a\n+++ b\n")
        z.writestr("deposit/data.csv", "a,b\n")
    checks, details = provenance.licence_scan(archive=zp)
    assert checks[0].status == "fail" and details["hits"][0]["path"].endswith(".diff")


def test_licence_scan_dir_with_extra_patterns(tmp_path):
    d = tmp_path / "tree"
    (d / "bin").mkdir(parents=True)
    (d / "bin" / "secretsolver").write_text("binary")
    (d / "bin" / "fine.sh").write_text("echo ok")
    cfg = tmp_path / "region.yaml"
    cfg.write_text(yaml.safe_dump({"tools": [{"name": "secret", "restricted_patterns": ["secretsolver*"]}]}))
    checks, details = provenance.licence_scan(directory=d)
    assert checks[0].status == "pass"
    checks, details = provenance.licence_scan(directory=d, config=cfg)
    assert checks[0].status == "fail" and details["hits"][0]["path"] == "bin/secretsolver"
    pats = tmp_path / "pats.txt"
    pats.write_text("# extra\nfine.*\n!secretsolver\n")
    checks, details = provenance.licence_scan(directory=d, patterns_file=pats, config=cfg)
    assert [h["path"] for h in details["hits"]] == ["bin/fine.sh"]
