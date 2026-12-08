"""Characterization v4B: manifest.json, the list of files written, and a copy of the code state.

1. `seismo provenance manifest write` (sha256 of inputs, outputs, code commit, plugin commit).
2. Adds md5 of every input, the full HEAD commit, the uncommitted diff and untracked files
   (copied to characterize/code/), the commands, the seeds and wall/CPU time from logs/*.time.
3. Writes characterize/files_written.csv (path, bytes, md5) for every file under characterize/.
Exploratory (v4B), not gated. Writes only under characterize/. No numbers in this file.
"""
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

STUDY = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream")
C = STUDY / "characterize"
WT = Path("/home/mdenolle/wt_v4b_ds")
SEISMO = "/home/mdenolle/wt_agents_v1/plugins/seismo-agents/bin/seismo"
INPUTS = [
    (STUDY / "ingest/v4B_events.parquet", "v4B ingest table (event_flag_v4b, seg, R1/R2 bounds, v6.1 link)"),
    (STUDY / "ingest/checks/station_inventory.csv", "station inventory (seafloor flag)"),
    (STUDY / "PI_ANSWERS_2026-12-07.md", "PI exception EL-028 and S1 confirmation EL-029"),
    (Path("/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv"), "v6.1 catalog"),
    (Path("/wd1/mdenolle_data/catalog_v6/v6.1_analysis/clusters"), "v6.1 clustering outputs (reference)"),
    (Path("/wd1/mdenolle_data/magnitude_converged/mc_maps_v61"), "v6.1 Mc maps (reference)"),
    (Path("/wd1/mdenolle_data/magnitude_converged/v6.1/comcat_mt_matched_v61.csv"), "ComCat tensor Mw matched to v6.1"),
    (Path("/home/mdenolle/cascadia_obs_ensemble/data/magnitude_v4/anss_2010-16.csv"), "ANSS ComCat 2010-16"),
    (Path("/home/mdenolle/cascadia_obs_ensemble/data/catalog_v4B/Cascadia_picks_ver_2.csv"), "v4B picks"),
]
SEEDS = {
    "zbz_shuffle_seeds": "100, 101, 102 (v51_clusters_zbz shuffle step)",
    "zbz_null_seeds": "2000 + k (v51_clusters_zbz nulls step, as v6.1)",
    "zbz_variant_eta0_shuf5": "as v6.1 code",
    "migration_permutation": "seeds 1-5, 2000 permutations each (c4_migration.py); seed 1 = v6.1 code",
    "bootstrap_paired_b": "20261207 (c3_paired_b.py), 2000 event and 2000 month-block resamples",
    "bootstrap_shares": "20261207 + zlib.crc32(run|seg) (c2_characterize.py, c6_paired_shares.py)",
    "mc_maps_bootstrap": "200 resamples per node (v4_mc_maps.py, as v6.1)",
    "gmm_kde_subsample": "default_rng(1) in v4_clusters_zbz.gmm1d (only when n >= 20000)",
}
COMMANDS = [
    "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
    "export LD_LIBRARY_PATH=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/lib",
    "PY=/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/bin/python; cd workflow/13_v4b_downstream",
    "taskset -c 12-31 nice -n 10 $PY c0_bundle.py",
    "cd ../06_analysis; taskset -c 12-31 nice -n 10 $PY v4_mc_maps.py --stage compute --nproc 20 --label v4B "
    "--exclude-flagged --catalog <C>/inputs/v4B_bundle_main.csv --picks <C>/inputs/v4B_pickcounts.csv --out <C>/mc_maps/main",
    "taskset -c 12-31 nice -n 10 $PY v51_clusters_zbz.py --catalog v4B --steps main --workers 20",
    "taskset -c 12-31 nice -n 10 $PY v51_clusters_zbz.py --catalog v4B --steps <rest of the v6.1 recipe> --workers 20",
    "$PY v4_mc_maps.py --stage plot ... (see logs/mc_maps_plot.time)",
    "cd ../13_v4b_downstream; $PY c1_magnitudes.py; $PY c3_paired_b.py; ./c_run_zbz.sh 22",
    "$PY c2_characterize.py; $PY c4_migration.py; $PY c5_tables.py; $PY c6_paired_shares.py; $PY c7_mc03.py",
    "$PY c9_gmm_convergence.py; $PY c11_episode_mmax.py; $PY c8_long_table.py",
    "seismo stats seed-spread --cmd \"... c4_migration.py --run <run> --seed {seed} --json\" --seeds 5 --seed-start 1 --key n_migrating --category-key verdict",
    "cd ../06_analysis; $PY v51_clusters_zbz.py --catalog v6.1 --steps main --workers 22 --out <C>/zbz/v61_repro --big <C>/zbz/v61_repro",
    "cd ../13_v4b_downstream; $PY c10_manifest.py",
    "(<C> = " + str(C) + ")",
]


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def tree_md5(p: Path) -> str:
    lines = [f"{f.relative_to(p).as_posix()}\0{md5(f)}\n" for f in sorted(p.rglob("*")) if f.is_file()]
    return hashlib.md5("".join(lines).encode()).hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", str(WT), *a], capture_output=True, text=True).stdout


def timings():
    out = {}
    for t in sorted((C / "logs").glob("*.time")):
        txt = t.read_text()
        g = {k: re.search(rx, txt) for k, rx in [("command", r'Command being timed: "(.*)"'),
                                                 ("user_s", r"User time \(seconds\): ([\d.]+)"),
                                                 ("sys_s", r"System time \(seconds\): ([\d.]+)"),
                                                 ("wall", r"Elapsed \(wall clock\) time.*: ([\d:.]+)"),
                                                 ("max_rss_kb", r"Maximum resident set size \(kbytes\): (\d+)")]}
        out[t.stem] = {k: (m.group(1) if m else "not recorded") for k, m in g.items()}
    return out


def main():
    code = C / "code"
    code.mkdir(exist_ok=True)
    (code / "uncommitted_tracked.diff").write_text(git("diff", "HEAD"))
    status = git("status", "--porcelain")
    (code / "git_status_porcelain.txt").write_text(status)
    untracked = [ln[3:] for ln in status.splitlines() if ln.startswith("??")]
    for u in untracked:
        src = WT / u
        for f in ([src] if src.is_file() else sorted(src.rglob("*"))):
            if f.is_file() and f.suffix in (".py", ".sh"):
                dst = code / "untracked" / f.relative_to(WT)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
    ins = []
    for p, role in INPUTS:
        ins.append(dict(path=str(p), role=role, exists=p.exists(),
                        md5=(md5(p) if p.is_file() else tree_md5(p) if p.is_dir() else "error (missing)"),
                        md5_kind="file" if p.is_file() else "tree (sorted relpath\\0md5 lines)"))
    outs = [d for d in ["README.md", "method_card.md", "inputs", "mc_maps", "zbz", "compare", "checks", "figures",
                        "logs", "code"] if (C / d).exists()]
    params = {"label": "exploratory (v4B), not gated", "plan": "EL-030",
              "experiment_key": "interpretation/catalog-v4B/characterization-zbz",
              "zbz": "v6.1 recipe: rmin 0.5 km, rcap_min 10 km, q 0.5, df 1.6, epicentral, regional Mc and b, eta0 GMM",
              "workers": "20 while probe_calib ran, then 22; taskset 12-31; nice 10; 1 thread per process"}
    cmd = [SEISMO, "provenance", "manifest", "write", str(C), "--stage", "characterize",
           "--agent", "characterization", "--region", "cascadia", "--study", "20261207-v4b-downstream",
           "--inputs", *[f"{p}::{r}" for p, r in INPUTS], "--outputs", *outs,
           "--params", json.dumps(params), "--code-repo", str(WT),
           "--notes", "exploratory (v4B), not gated; private; see README.md"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print("seismo manifest write exit", r.returncode, r.stdout[-400:], r.stderr[-400:])
    m = json.loads((C / "manifest.json").read_text()) if (C / "manifest.json").exists() else {}
    m["seismo_manifest_write_exit"] = r.returncode
    m["inputs_md5"] = ins
    m["git"] = {"head": git("rev-parse", "HEAD").strip(), "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                "uncommitted_diff": str(code / "uncommitted_tracked.diff"),
                "untracked_copied_to": str(code / "untracked"), "status": status.splitlines()}
    m["commands"] = COMMANDS
    m["seeds"] = SEEDS
    m["timings"] = timings()
    m["files_written"] = str(C / "files_written.csv")
    (C / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    rows = ["path,bytes,md5"]
    for f in sorted(C.rglob("*")):
        if f.is_file() and f.name not in ("files_written.csv", "manifest.json"):
            rows.append(f"{f},{f.stat().st_size},{md5(f)}")
    rows.append(f"{C / 'manifest.json'},{(C / 'manifest.json').stat().st_size},(written by this script)")
    (C / "files_written.csv").write_text("\n".join(rows) + "\n")
    print(len(rows) - 1, "files listed")


if __name__ == "__main__":
    main()
