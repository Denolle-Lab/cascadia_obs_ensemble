"""W1 (PRIVATE run folder): write W/manifest.json with `seismo provenance manifest write` (schema seismo-agents/manifest/1,
sha256 of every input, output and script), then add md5 to every entry and the clock times given on the command line
(from `date`). Usage: w1_manifest.py <started_at ISO> <revision_started_at ISO>. Run last, after w1_priors.py and the
ledger entry file are written."""
import glob
import hashlib
import json
import os
import subprocess
import sys

W = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/W"
STORE = "/wd1/mdenolle_data/tomo_v1/rebuild_mins1/start_model_v0.5.2/models/cascadia_obs_tomo"
TG = "/wd4/mdenolle_v63_v052/run/time_v6_v0.5.2"
LIT62 = "/wd1/mdenolle_data/catalog_v6/v6.2_staging/model_inputs/literature"
started, rev_started = sys.argv[1], sys.argv[2]

stations = [l.split(",")[0] for l in open(f"{W}/s_delay_by_station.csv").read().splitlines()[1:]]
inputs = [
    "/wd1/mdenolle_data/paper_plan/cascade_driven/rebuild_mins1/gate/v6.3/followup_nootka_1208/f03_terms_by_class.csv::it0 static terms by class (derived from an unpublished association: private)",
    f"{STORE}/v0.5.2_nll/model.P.mod.buf::v0.5.2 NLL field P (1 km, SLOW_LEN)",
    f"{STORE}/v0.5.2_nll/model.S.mod.buf::v0.5.2 NLL field S (1 km, SLOW_LEN)",
    f"{STORE}/v0.5.2_nll/reference.json::field md5 reference",
    f"{STORE}/v0.5.2_plate.nc::v0.5.2 plate file (domain, seafloor, McCrory slab top)",
    "/wd1/mdenolle_data/catalog_v6/v6.2_staging/model_inputs/deformation_front.csv::deformation front",
    f"{TG}/b4_time_grids_time_v6_v0.5.2.manifest.json::time-grid build manifest",
    "/home/mdenolle/wt_depth_fix/workflow/10_tomography/start_model/literature::start-model literature CSVs (Stone S3, SeaJade, OR3, Morton rows copied)",
    "/wd4/mdenolle_depthfix/W/papers::downloads (LogDB log files, Canales 2023 AM, Ashraf 2025 AM, USGS OFR 2025-1045)::copyrighted-private / data releases",
    "/wd1/mdenolle_data/paper_plan/cascade_driven/depth_lit/sources/jdf_forearc/stone2018.pdf::Stone 2018 full text (domain statement pdf p. 3)::copyrighted-private",
    "/wd1/mdenolle_data/paper_plan/cascade_driven/depth_lit/manual_pdfs/1-s2.0-S0012821X16304459-main.pdf::Chen & McGuire 2016 full text::copyrighted-private",
    "/wd1/mdenolle_data/paper_plan/cascade_driven/depth_lit/manual_pdfs/2023jb026607-sup-0001-supporting information si-s01.pdf::Morton 2023 SI::copyrighted-private",
    "/wd1/mdenolle_data/paper_plan/distill/consolidate/priors_cascadia.csv::priors table format (header only)",
    f"{W}/verify_A/VERIFY.md::verification A (EL-103)",
    f"{W}/verify_B/VERIFY.md::verification B (EL-105)",
    f"{W}/verify_B/tables/t1_summary.csv::verification B reference-position residuals",
    f"{W}/verify_B/tables/t3_exceed.csv::verification B exceedance counts",
    f"{W}/verify_B/tables/t1c_excess_station.csv::verification B Nootka absolute S",
]
for k in ("auclowes1984", "beaudoin1996", "beaudoin1998", "han2016", "horning2016", "nolan2026", "par_10173988"):
    for ext in ("pdf", "txt"):
        inputs.append(f"{LIT62}/{k}.{ext}::full text ({k}; par_10173988 = Zhu 2020 accepted manuscript)::copyrighted-private")
for s in stations:
    for ph in "PS":
        for ext in ("hdr", "buf"):
            f = f"{TG}/cascadia3d.{ph}.{s}.time.{ext}"
            if os.path.exists(f):
                inputs.append(f"{f}::v0.5.2 time grid read straight below the station")
outputs = ["wedge_literature.csv::literature table", "s_delay_by_station.csv::vertical delays by station",
           "s_delay_by_station.png::figure", "priors_wedge_rows.csv::proposed priors (consolidate format)",
           "W1_notes.md::notes", "W1_ledger_entry.json::EL-100 entry file", "W1_revision_ledger_entry.json::revision entry file"]
outputs += [f"{os.path.relpath(p, W)}::derived" for p in sorted(glob.glob(f"{W}/derived/*")) if os.path.isfile(p)]
outputs.append("derived/el100_superseded::EL-100 versions kept")
scripts = sorted(glob.glob(f"{W}/scripts/*.py"))
tools = [{"name": os.path.basename(p), "path": p, "kind": "W1 script (not in git)"} for p in scripts]
tools.append({"name": "python", "path": "/home/mdenolle/cascadia_obs_ensemble/.pixi/envs/default/bin/python",
              "kind": "pixi env (LD_LIBRARY_PATH=.../envs/default/lib), not modified"})
params = {"nice": 15, "cores": 1, "hole_radius_km": 30, "top_default_km": 0.3, "zhu_to_km": 3.5, "vpvs_below": 1.9,
          "shelf_if_station_shallower_than_km": 0.5, "wedge_base_window_bsf_km": [0.5, 25],
          "seajade": "OSF C1 nodes, linear", "time_grid_readout": "trilinear T(x_sta, y_sta, eft(z_sta + h))",
          "run_order": ["w1_logstats", "w1_build_table", "w1_sdelay", "w1_flag_table", "w1_secondary", "w1_priors",
                        "seismo litpriors validate/debt", "w1_manifest"]}
cmd = ["seismo", "provenance", "manifest", "write", W, "--stage", "literature-wedge-W1", "--agent", "W1 literature specialist",
       "--region", "cascadia", "--study", "20261208-depth-fix", "--started-at", started, "--code-repo", W,
       "--params", json.dumps(params), "--tools", json.dumps(tools),
       "--notes", f"W1 (EL-100) and its revision after verification (EL-103, EL-105); revision started {rev_started}. PRIVATE: terms derive from an unpublished association.",
       "--inputs", *inputs, "--outputs", *outputs]
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
if r.returncode != 0:
    sys.exit(r.returncode)


def md5(p):
    if os.path.isdir(p):
        h = hashlib.md5()
        for f in sorted(glob.glob(f"{p}/**/*", recursive=True)):
            if os.path.isfile(f):
                h.update(f"{os.path.relpath(f, p)}\0{md5(f)}\n".encode())
        return "tree:" + h.hexdigest()
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


m = json.load(open(f"{W}/manifest.json"))
for kind in ("inputs", "outputs", "tools"):
    for e in m.get(kind, []):
        p = e.get("path")
        if p:
            q = p if os.path.isabs(p) else os.path.join(W, p)
            if os.path.exists(q):
                e["md5"] = md5(q)
m["revision_started_at"] = rev_started
json.dump(m, open(f"{W}/manifest.json", "w"), indent=2)
print(len(m["inputs"]), "inputs;", len(m["outputs"]), "outputs;", len(m["tools"]), "tools")
