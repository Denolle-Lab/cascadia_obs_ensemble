"""D-B158 pilot: tomoDD started from the v4B hypocentres (Ian McBrearty, GENIE + GraphDD) on two offshore tiles.

Question: started from v4B, does tomoDD keep v4B's offshore depths or drift deep, and does that depend on the
velocity model (v0.4.2 against v0.4.3 column A nominal)?

Tiles (existing B2 inputs, same events, picks, weights, stations, station codes, P-4 station corrections and
D-B028 rescaled frame):
  blanco_m0g       the v0.4.2 Blanco production tile (blanco_v2 box, b1b_balanced_ct), floored (D-B081 surface.dat)
  ridges_north_v2  Juan de Fuca ridges north tile (44.4-50.0 N, 131.0-126.6 W, b1b_balanced_c); covers the
                   Nootka-Explorer box 48.5-50.3 N, 130.5-125.5 W except its northern 0.3 deg; floor written here
                   with the D-B083 writer (30 s, same rule as the v0.4.2 tiles)
Origins: every origin (time, lat, lon, depth below sea level) replaced by its v4B origin through
data/catalog_v4B/compare/master.parquet (v4 ID -> time_b, lat_b, lon_b, depth_b); events without a v4B partner
dropped. Picks unchanged: travel time = pick time - v4B origin time = travel_time_s + (t_v4 - t_v4B).
Differential-time pairs rebuilt with the B2 rule (params tomodd.dt) on the v4B hypocentres.

Arms (suffix s = OBS S statics of the tile kept, as in the tile's B2 inputs; no suffix = statics set to 0, because
column A carries the slow sediment the statics were made to stand in for):
  1s, 1   relocation only (JOINT 0) in v0.4.2 (product Vp, Vs; nodes above the surface rock-continued)
  2s, 2   relocation only in v0.4.3Anom (column A nominal)
  3s, 3   joint Vp + Vs inversion (JOINT 1) from v0.4.3Anom, damping 200, smoothing 20 20 10
All arms: 4 sets x 3 iterations, weighting as the production run blanco_m0g/d200_s20, frozen tomoDD-SE_e10k
(2026-11-26), surface.dat floor, Air_dep -1000.

D-B161 (PI 2026-12-06 19:10, P6): every arm used for depth starts from origin times refit in its own model (t arms);
the v4B-origin joint arms are dropped; joint arms with a velocity-fixed first set (JOINT "f": set 1 relocation only);
velocity-structure tests (Ren 2023 1D as Lange used it, 5 % velocity and Vp/Vs changes of v0.5.0, no P-4 corrections,
v0.4.2 joint) and start tests (v6.1 hypocentres, v4B depths 5 km down or up; START) on the same data.

  python pilot_v4b.py build [--arms a,b]  # inputs for every tile (and the given arms) under /wd4/mdenolle_pilot/<tile>/<arm>/
  python pilot_v4b.py build_start [--arms 12_v61,...]  # START variants: copies of a built arm with another start
  python pilot_v4b.py p6                 # D-B161: build, run, refit, run, score -> scores_p6/
  python pilot_v4b.py build_t [--arms 4t,5t]  # origin-time refit copies from the source arm's initial residuals
  python pilot_v4b.py run [--jobs 10]    # tomoDD runs (at most 10 at once)
  python pilot_v4b.py score              # every iteration of every arm against the references -> scores.csv
  python pilot_v4b.py fig                # figure + table for the README
Run with LD_LIBRARY_PATH=.pixi/envs/default/lib .pixi/envs/default/bin/python from the main repo folder.
v4B is unpublished: nothing derived from it goes into git or Zenodo; outputs live on /wd4 and in paper_plan.

Overrides (D-B162 rerun with the mins-1 tomoDD build and rebuilt P-4). Defaults = the frozen D-B161 tree. Set by
environment variables, by the CLI options of the same meaning, or by configure() after import:
  PILOT_OUT     --out DIR        run root (default /wd4/mdenolle_pilot); the Ren 1D node file moves with it
  PILOT_BIN     --bin FILE       tomoDD-SE binary for every run; ak135.15.SKS and layer-16.dat come from its folder
  PILOT_SCORES  --scores DIR     score folder of p6, p6_m5, score and fig (default scores_p6 for the drivers, REPORT)
  PILOT_STATUS  --status FILE    status log (default status_pilot_v4b.md)
  PILOT_P4      --p4 TILE=CSV[,TILE=CSV]  P-4 table per tile (columns station, phase, corr_s) replacing the
                                 station_corr_s of the tile's picks_used.csv in build(); station-phases missing from the
                                 table get 0, as b2_tomodd_inputs does. Default: the tile's picks_used.csv as built.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from manifest import load_params  # noqa: E402
from b2_fwd_mods import ellipsoid_coords  # noqa: E402
from b2_tomodd_backtransform import inverse  # noqa: E402

P = load_params()
T = P["tomodd"]
RUNS = Path(T["runs"])
OUT = Path("/wd4/mdenolle_pilot")
REPORT = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/pilot_v4b")
STATUS = Path("/wd1/mdenolle_data/paper_plan/cascade_driven/status_pilot_v4b.md")
REPO_MAIN = Path("/home/mdenolle/cascadia_obs_ensemble")
MASTER = REPO_MAIN / "data/catalog_v4B/compare/master.parquet"
LOCAL = REPO_MAIN / "data/catalog_v4B/compare/local_matches.parquet"
MODELS = {"v042": Path("/wd1/mdenolle_data/tomo_v1/models/cascadia_obs_tomo/v0.4.2.nc"),
          "Anom": Path("/wd4/mdenolle_v62/sens/models/cascadia_obs_tomo/v0.4.3Anom.nc"),   # read only
          # D-B160 (pilot proposal P2): node values averaged in slowness over each node's depth cell
          # (b5_start_model.py nodes, model/start-v050 ca479c24); same coordinates and variables as the products
          "Anomc": Path("/wd4/mdenolle_model05/tomodd_nodes/v0.4.3Anom_tomodd_nodes.nc"),
          "v050c": Path("/wd1/mdenolle_data/model_v050_staging/tomodd_nodes/v0.5.0_tomodd_nodes.nc"),
          # P2 second form: the slow top of oceanic columns (sediment + column A's 0.5 km crust-top ramp) out of the
          # nodes (b5_start_model.py nodes --strip-sediment); its vertical time goes to per-station delays (SEDDELAY)
          "v050s": Path("/wd1/mdenolle_data/model_v050_staging/tomodd_nodes/v0.5.0_tomodd_nodes_nosed.nc"),
          # v2 (model/start-v050 after the 2026-12-06 node check): the shallowest rock node's cell starts at the
          # seafloor; seddelay reads station.dat in tomoDD's frame through forward.json
          "v050c2": Path("/wd1/mdenolle_data/model_v050_staging/tomodd_nodes_v2/v0.5.0_tomodd_nodes.nc"),
          "v050s2": Path("/wd1/mdenolle_data/model_v050_staging/tomodd_nodes_v2/v0.5.0_tomodd_nodes_nosed.nc")}
MODELS["ren1d"] = OUT / "models/ren2023_1d_tomodd_nodes.nc"   # D-B161 (P10): ren1d_nodes() writes it
# D-B161: uniform scalings of v0.5.0 v2 cell nodes (base, Vp factor, Vs factor): Vs alone = Vp/Vs change of 5 %
PERTURB = {"v050c2_s95": ("v050c2", 1.0, 0.95), "v050c2_s105": ("v050c2", 1.0, 1.05),
           "v050c2_a95": ("v050c2", 0.95, 0.95), "v050c2_a105": ("v050c2", 1.05, 1.05)}
REN_CSV = Path("/home/mdenolle/wt_model05/workflow/10_tomography/start_model/literature/blanco_models.csv")
SEDDELAY = {"v050s": "/wd1/mdenolle_data/model_v050_staging/tomodd_nodes/seddelay_v0.5.0_{tile}.csv",  # seddelay
            "v050s2": "/wd1/mdenolle_data/model_v050_staging/tomodd_nodes_v2/seddelay_v0.5.0_{tile}.csv"}
BIN = Path("/wd1/mdenolle_data/tomo_v1/src/frozen_2026-11-26_inv/bin/tomoDD-SE_e10k")
ENSFIX = Path("/home/mdenolle/wt_ensfix/workflow/10_tomography")        # D-B083 floor writer (read only)
TILES = {"blanco_m0g": {"floor": RUNS / "blanco_m0g/inputs/surface.dat", "b1b": "b1b_balanced_ct"},
         "ridges_north_v2": {"floor": None, "b1b": "b1b_balanced_c"}}
ARMS = {"1s": ("v042", True, 0), "1": ("v042", False, 0),
        "2s": ("Anom", True, 0), "2": ("Anom", False, 0),
        "3s": ("Anom", True, 1), "3": ("Anom", False, 1),
        # D-B160: cell-averaged nodes. 4/7 = column A (the node fix alone, against 2/3); 5/6 = start model v0.5.0
        "4": ("Anomc", False, 0), "7": ("Anomc", False, 1),
        "5": ("v050c", False, 0), "6": ("v050c", False, 1),
        # statics "sed": tt - the model's per-station vertical delay of the stripped layer (SEDDELAY)
        "8": ("v050s", "sed", 0), "9": ("v050s", "sed", 1),
        # v2 inputs (node check fixes): 10/11 = 8/9, 12 = 5
        "10": ("v050s2", "sed", 0), "11": ("v050s2", "sed", 1), "12": ("v050c2", False, 0),
        # D-B161 (P6). JOINT "f": set 1 relocation only (velocity fixed), sets 2-4 joint. Built as templates for
        # their t copies; only the t copies run.
        "13": ("v050c2", False, 1), "13f": ("v050c2", False, "f"),
        "3f": ("Anom", False, "f"), "7f": ("Anomc", False, "f"), "6f": ("v050c", False, "f"),
        "11f": ("v050s2", "sed", "f"),
        "14": ("v042", True, 1), "14f": ("v042", True, "f"),              # the joint arm v0.4.2 never had
        # velocity-structure tests (relocation unless f)
        "15": ("ren1d", False, 0), "16f": ("ren1d", False, "f"),         # Ren 2023 1D from the seafloor (P10)
        "17a": ("v050c2_s95", False, 0), "17b": ("v050c2_s105", False, 0),   # Vs -5 % / +5 % (Vp/Vs +5 % / -5 %)
        "17c": ("v050c2_a95", False, 0), "17d": ("v050c2_a105", False, 0),   # Vp and Vs -5 % / +5 %
        "18": ("v050c2", "nocorr", 0)}                                   # P-4 station corrections set to 0
# D-B161 start tests (P7): name -> (built arm whose data are kept, start). v61 = v6.1 hypocentre and origin time
# (events without v6.1 keep v4B); p5 / m5 = v4B depth 5 km deeper / shallower (shallower start kept 0.5 km below
# the local surface). Origin times then refit in the t copy.
START = {f"{a}_{s}": (a, s) for a in ("12", "13f", "1s") for s in ("v61", "p5", "m5")}
ARMS.update({k: ARMS[b] for k, (b, _) in START.items()})
# D-B161 station terms (the shallow delay under each station, as Lange's iterated station corrections): name -> (built
# arm whose data are kept, arm whose final residuals give the terms). Term = median final absolute residual
# (obs - pred) of the station and phase (weight > 0, at least 5 picks; else 0), subtracted from its travel times.
TERMS = {"19": ("12", "12t"), "19f": ("13f", "12t"), "20": ("1s", "1st")}
ARMS.update({k: ARMS[b] for k, (b, _) in TERMS.items()})
# variants t: start hypocentre kept, start origin time refit to our picks at that hypocentre in the arm's model
# (start time + median initial absolute residual of the event, from tomoDD-SE.res.ini of the source arm)
T_ARMS = {"1st": "1s", "2t": "2", "3t": "2",      # t arm -> arm whose initial residuals give the refit (same start)
          "4t": "4", "7t": "4", "5t": "5", "6t": "5", "8t": "8", "9t": "8", "10t": "10", "11t": "10",
          # D-B161
          "12t": "12", "13t": "12", "13ft": "12", "3ft": "2", "7ft": "4", "6ft": "5", "11ft": "10",
          "14t": "1s", "14ft": "1s", "15t": "15", "16ft": "15",
          "17at": "17a", "17bt": "17b", "17ct": "17c", "17dt": "17d", "18t": "18",
          **{f"{a}_{s}t": f"{'12' if a == '13f' else a}_{s}" for a in ("12", "13f", "1s") for s in ("v61", "p5", "m5")},
          "19t": "19", "19ft": "19", "20t": "20"}
ALL_ARMS = {**ARMS, **{k: ARMS[k[:-1]] for k in T_ARMS}}
# D-B161 run waves: sources (relocation runs whose initial residuals give a refit), then the t copies
P6_SOURCES = ["15", "17a", "17b", "17c", "17d", "18"] + [k for k in START if not k.startswith("13f")]
P6_T1 = ["12t", "13t", "13ft", "3ft", "7ft", "6ft", "11ft", "14t", "14ft"]          # sources already run
P6_T2 = ["15t", "16ft", "17at", "17bt", "17ct", "17dt", "18t"] + [f"{k}t" for k in START]
SETS = [(3, 1.0, 1.0, -9, -9, 10.0), (3, 1.0, 1.0, 8, -9, 10.0), (3, 1.0, 1.0, 6, 10, 1.0), (3, 1.0, 1.0, 6, 10, 0.1)]
DAMP, SMOOTH, THRES = 200, (20, 20, 10), 0.2
AIR_DEP = -1000.0
SCORES = None          # score folder override (configure); None = the drivers' defaults
P4 = {}                # tile -> P-4 table override (configure); empty = picks_used.csv station_corr_s as built


def configure(out=None, binary=None, scores=None, status=None, p4=None):
    """Point the module at another run root, binary, score folder, status log or P-4 tables (see the docstring).
    p4: dict tile -> csv path, or the string 'tile=csv,tile=csv'. Arguments left None keep the current value."""
    global OUT, BIN, SCORES, STATUS, P4
    if out:
        OUT = Path(out)
        MODELS["ren1d"] = OUT / "models/ren2023_1d_tomodd_nodes.nc"
    if binary:
        BIN = Path(binary)
        assert BIN.exists() and (BIN.parent / "ak135.15.SKS").exists() and (BIN.parent / "layer-16.dat").exists(), \
            f"binary or its ak135.15.SKS / layer-16.dat missing: {BIN}"
    if scores:
        SCORES = Path(scores)
    if status:
        STATUS = Path(status)
    if p4:
        if isinstance(p4, str):
            p4 = dict(kv.split("=", 1) for kv in p4.split(",") if kv)
        bad = set(p4) - set(TILES)
        assert not bad, f"P-4 override for unknown tiles {bad}"
        P4 = {k: Path(v) for k, v in p4.items()}
        for v in P4.values():
            assert v.exists(), f"P-4 table missing: {v}"


configure(out=os.environ.get("PILOT_OUT"), binary=os.environ.get("PILOT_BIN"), scores=os.environ.get("PILOT_SCORES"),
          status=os.environ.get("PILOT_STATUS"), p4=os.environ.get("PILOT_P4"))


def apply_p4(tile, pk):
    """P-4 override: station_corr_s (and tt_abs) of picks_used.csv from the tile's table in P4; returns pk and a record
    for build.json (None without an override)."""
    if tile not in P4:
        return pk, None
    import hashlib
    t = pd.read_csv(P4[tile])
    assert not t.duplicated(["station", "phase"]).any(), f"duplicate station-phase in {P4[tile]}"
    c = t.set_index(["station", "phase"]).corr_s
    old = pk.station_corr_s.values.copy()
    pk = pk.copy()
    pk["station_corr_s"] = pd.MultiIndex.from_frame(pk[["station", "phase"]]).map(c).fillna(0.0).values
    pk["tt_abs"] = pk.tt + pk.station_corr_s
    d = pk.station_corr_s.values - old
    rec = dict(table=str(P4[tile]), md5=hashlib.md5(P4[tile].read_bytes()).hexdigest(), station_phases=len(t),
               picks_without_table_entry=int((~pd.MultiIndex.from_frame(pk[["station", "phase"]]).isin(c.index)).sum()),
               **{f"change_{ph}_s_median": float(np.median(d[pk.phase.values == ph])) for ph in ("P", "S")})
    return pk, rec


def status(msg):
    t = subprocess.run(["date", "+%Y-%m-%d %H:%M %Z"], capture_output=True, text=True).stdout.strip()
    with open(STATUS, "a") as f:
        f.write(f"- {t}: {msg}\n")
    print(f"[{t}] {msg}", flush=True)


# ---------------------------------------------------------------- inputs
def v4b_origins(ids):
    m = pd.read_parquet(MASTER, columns=["ID", "time_4", "time_b", "lat_b", "lon_b", "depth_b"])
    return m[m.ID.isin(ids)].set_index("ID")


def pairs_dt(e, p):
    """B2 catalog differential times (b2_tomodd_inputs.diff_times) on the given hypocentres."""
    D = T["dt"]
    lat0 = np.deg2rad(e.lat.mean())
    xyz = np.c_[e.lon.values * 111.19 * np.cos(lat0), e.lat.values * 111.19, e.depth_bsl_km.values]
    ids = e.ID.values
    dd, ii = cKDTree(xyz).query(xyz, k=D["max_neighbours"] + 1, distance_upper_bound=D["max_sep_km"])
    pairs = set()
    for a in range(len(ids)):
        for d_, b in zip(dd[a, 1:], ii[a, 1:]):
            if np.isfinite(d_):
                pairs.add((min(a, b), max(a, b)))
    key = {k: dict(zip(zip(v.code, v.phase), zip(v.tt, v.w))) for k, v in p.groupby("event_ID")}
    out, n_pairs = [], 0
    for a, b in sorted(pairs):
        A, B_ = key.get(ids[a], {}), key.get(ids[b], {})
        common = [k for k in A if k in B_]
        if len(common) < D["min_common"]:
            continue
        n_pairs += 1
        out.append(f"#  {ids[a]}  {ids[b]}")
        out += [f"{k[0]:<7s} {A[k][0]:9.4f} {B_[k][0]:9.4f} {min(A[k][1], B_[k][1]):6.3f} {k[1]}" for k in common]
    return out, n_pairs, len(out) - n_pairs


def product_mod(model, lon, lat, z, center, path):
    """MOD on the tile's interior nodes from a cascadia_obs_tomo product. On the product lattice, water and air
    nodes take the shallowest rock node of their column (rock continuation, as in the inversion); the result is
    interpolated bilinearly to the tile's nodes (ridges_north_v2 sits on the product lattice: values exact; the
    blanco_m0g lattice is offset by 0.025 deg in longitude). Boundary nodes as b2_tomodd_inputs.write_mod."""
    base, sp, ss = PERTURB.get(model, (model, 1.0, 1.0))
    if model == "ren1d" and not MODELS["ren1d"].exists():
        ren1d_nodes()
    d = xr.open_dataset(MODELS[base])
    zoff = np.abs(d.depth.sel(depth=z, method="nearest").values - z).max()
    assert zoff < 1e-6, "tile depth nodes differ from the product's"
    d = d.sel(depth=z, method="nearest").sel(longitude=slice(lon.min() - 0.2, lon.max() + 0.2),
                                             latitude=slice(lat.min() - 0.2, lat.max() + 0.2))
    vp = d.Vp.transpose("longitude", "latitude", "depth").values.astype(float)
    vs = d.Vs.transpose("longitude", "latitude", "depth").values.astype(float)
    vp, vs = vp * sp, vs * ss                                      # D-B161 PERTURB (1, 1 otherwise)
    rock = d.medium.transpose("longitude", "latitude", "depth").values == 0
    assert rock[:, :, -1].all(), "a column without rock at the bottom"
    k0 = np.argmax(rock, axis=2)                                   # shallowest rock node per column
    ix, iy = np.meshgrid(np.arange(vp.shape[0]), np.arange(vp.shape[1]), indexing="ij")
    above = np.arange(len(z))[None, None, :] < k0[:, :, None]
    assert (rock | above).all(), "non-rock node below rock"
    vp = np.where(above, vp[ix, iy, k0][:, :, None], vp)
    vs = np.where(above, vs[ix, iy, k0][:, :, None], vs)
    assert np.isfinite(vp).all() and np.isfinite(vs).all() and (vs > 0).all()
    g = xr.Dataset({"vp": (("longitude", "latitude", "depth"), vp), "vs": (("longitude", "latitude", "depth"), vs),
                    "above": (("longitude", "latitude", "depth"), above.astype(float))},
                   coords={"longitude": d.longitude.values, "latitude": d.latitude.values, "depth": z})
    gi = g.interp(longitude=lon, latitude=lat, method="linear")
    vp, vs = gi.vp.values, gi.vs.values
    assert np.isfinite(vp).all() and np.isfinite(vs).all(), "tile node outside the product"
    above = gi.above.values > 0
    ratio = vp / vs
    E = T["edge_deg"]
    xn = np.r_[lon[0] - E, lon, lon[-1] + E]
    yn = np.r_[lat[0] - E, lat, lat[-1] + E]
    zt, zb = T["edge_z"]
    zn = np.r_[zt, z, zb]
    yn, xn = ellipsoid_coords(yn, xn, *center)
    vpf = np.pad(vp, ((1, 1), (1, 1), (0, 0)), mode="edge")
    rf = np.pad(ratio, ((1, 1), (1, 1), (0, 0)), mode="edge")
    vpf = np.concatenate([vpf[:, :, :1], vpf, np.full(vpf.shape[:2] + (1,), T["deep_vp"][int(zb)])], axis=2)
    rf = np.concatenate([rf[:, :, :1], rf, rf[:, :, -1:]], axis=2)
    lines = [f"0.01 {len(xn)} {len(yn)} {len(zn)}",
             " ".join(f"{v:.4f}" for v in xn), " ".join(f"{v:.4f}" for v in yn), " ".join(f"{v:.3f}" for v in zn)]
    for arr, fmt in ((vpf, "{:.3f}"), (rf, "{:.4f}")):
        for k in range(len(zn)):
            for j in range(len(yn)):
                lines.append(" ".join(fmt.format(v) for v in arr[:, j, k]))
    path.write_text("\n".join(lines) + "\n")
    np.savez_compressed(path.with_name(f"start_{path.name}.npz"), lon=lon, lat=lat, z=z, vp=vp, vpvs=ratio,
                        n_filled=int(above.sum()))
    return dict(vp_min=float(vp.min()), vp_max=float(vp.max()), vpvs_min=float(ratio.min()),
                vpvs_max=float(ratio.max()), nodes_rock_continued=int(above.sum()), nodes=int(vp.size))


def ren1d_nodes():
    """D-B161 (P10): Ren et al. 2023's VELEST minimum 1D for the Blanco transform (also Lange 2026's location model),
    layers measured from the seafloor (literature table on model/start-v050, digitized, marked not verified), hung
    from the solid surface of the v0.5.0 v2 node file on its lattice and depth nodes. Node values are the slowness mean
    of the layered model over the node's depth cell (the file's cell edges; the shallowest rock node's cell starts at
    the surface, as b5_start_model.py nodes v2); nodes above the surface get medium 1 (rock-continued in product_mod).
    Below the deepest layer top the last layer continues."""
    t = pd.read_csv(REN_CSV)
    t = t[t.paper_key == "ren2023"].sort_values("layer_top_km")
    assert (t.datum == "bsf").all() and len(t) == 6
    tops, lvp, lvs = t.layer_top_km.values, t.vp_kms.values, t.vs_kms.values
    ref = xr.open_dataset(MODELS["v050c2"])
    z = ref.depth.values
    edges = np.asarray(json.loads(ref.attrs["cell_edges_km"]) if isinstance(ref.attrs["cell_edges_km"], str)
                       else ref.attrs["cell_edges_km"], dtype=float)
    assert len(edges) == len(z) + 1 and np.all((edges[:-1] < z) & (z < edges[1:]))
    zsf = -ref.surface_elevation.values.astype(float)               # km below sea level of the solid surface
    rock = z[:, None, None] > zsf[None]                              # node below the surface
    first = rock & ~np.concatenate([np.zeros((1,) + zsf.shape, bool), rock[:-1]], axis=0)
    vp = np.full(rock.shape, np.nan)
    vs = np.full(rock.shape, np.nan)
    sub = 0.025
    for k in range(len(z)):
        top = np.where(first[k], zsf, edges[k])
        n = int(np.ceil((edges[k + 1] - min(top.min(), edges[k])) / sub))
        f = (np.arange(n) + 0.5) / n                                 # n samples between top and the cell bottom
        zz = top[None] + f[:, None, None] * (edges[k + 1] - top)[None]
        j = np.clip(np.searchsorted(tops, zz - zsf[None], side="right") - 1, 0, len(tops) - 1)
        vp[k] = np.where(rock[k], 1.0 / np.mean(1.0 / lvp[j], axis=0), np.nan)
        vs[k] = np.where(rock[k], 1.0 / np.mean(1.0 / lvs[j], axis=0), np.nan)
    vp = np.where(rock, vp, 1.0)                                     # placeholders above the surface (medium 1)
    vs = np.where(rock, vs, 1.0)
    ds = xr.Dataset({"Vp": (("depth", "latitude", "longitude"), vp.astype("float32")),
                     "Vs": (("depth", "latitude", "longitude"), vs.astype("float32")),
                     "medium": (("depth", "latitude", "longitude"), np.where(rock, 0, 1).astype("int8")),
                     "surface_elevation": ref.surface_elevation},
                    coords={"depth": z, "latitude": ref.latitude.values, "longitude": ref.longitude.values},
                    attrs={"title": "Ren et al. 2023 VELEST 1D (Blanco), from the solid surface, cell slowness means",
                           "source": str(REN_CSV), "lattice": str(MODELS["v050c2"]),
                           "cell_edges_km": json.dumps(edges.tolist()), "sub_sample_km": sub})
    MODELS["ren1d"].parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(MODELS["ren1d"])
    status(f"wrote {MODELS['ren1d']}: Ren 2023 1D on the v0.5.0 lattice, Vp {np.nanmin(vp[rock]):.2f}-"
           f"{np.nanmax(vp[rock]):.2f}, Vs {np.nanmin(vs[rock]):.2f}-{np.nanmax(vs[rock]):.2f} km/s")


def ridges_floor(inp, od):
    """surface.dat for ridges_north_v2 with the D-B083 writer (wt_ensfix, read only), 30 s like the v0.4.2 tiles."""
    R = T["regions"]["ridges_north_v2"]
    code = (f"import sys, json; sys.path.insert(0, {str(ENSFIX)!r}); import b2_tomodd_floor as F; "
            f"R = F.T['regions']['ridges_north_v2']; "
            f"assert R['node_lon'] == {R['node_lon']!r} and R['node_lat'] == {R['node_lat']!r}; "
            f"R['floor_spacing_s'] = 30; "      # in memory only; same rule as the floored v0.4.2 tiles
            f"info, _ = F.write_surface('ridges_north_v2', inputs={str(inp)!r}, outdir={str(od)!r}); "
            f"print(json.dumps(info))")
    env = {**__import__("os").environ, "LD_LIBRARY_PATH": str(REPO_MAIN / ".pixi/envs/default/lib")}
    r = subprocess.run([sys.executable, "-c", code], cwd=ENSFIX, capture_output=True, text=True, env=env)
    if r.returncode:
        raise SystemExit(f"floor writer failed:\n{r.stderr}")
    return od / "surface.dat", json.loads(r.stdout.strip().splitlines()[-1])


def build(arms=None):
    """arms: subset of ARMS to (re)build; the other arms' directories are left as they are."""
    arms = {k: ARMS[k] for k in (arms or ARMS) if k not in START and k not in TERMS}   # build_start / build_terms
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for tile, cfg in TILES.items():
        inp = RUNS / tile / "inputs"
        fw = json.loads((inp / "forward.json").read_text())
        center = tuple(fw["center"])
        ev = pd.read_csv(inp / "events.csv")
        pk, p4rec = apply_p4(tile, pd.read_csv(inp / "picks_used.csv"))
        sm = np.load(inp / "start_model.npz")
        lon, lat, z = sm["lon"], sm["lat"], sm["z"]
        o = v4b_origins(ev.ID)
        has = o.time_b.notna() & o.lat_b.notna() & o.depth_b.notna()
        keep = ev.ID[ev.ID.map(has).fillna(False).astype(bool)]
        n_drop = len(ev) - len(keep)
        e = ev[ev.ID.isin(keep)].copy()
        t_old = pd.to_datetime(e.origin_time, utc=True)          # the tile's v4-NLL3D origin (B1 reference)
        e["shift_s"] = ((t_old.values - o.loc[e.ID, "time_b"].values) / np.timedelta64(1, "ns")) / 1e9
        e["origin_time"] = o.loc[e.ID, "time_b"].values
        e["lat"], e["lon"], e["depth_bsl_km"] = (o.loc[e.ID, c].values for c in ("lat_b", "lon_b", "depth_b"))
        p = pk[pk.event_ID.isin(keep)].copy()
        b1b = pd.read_csv(Path(P["paths"]["base"]) / cfg["b1b"] / "picks.csv",
                          usecols=["event_ID", "station", "phase", "pick_time"])
        p = p.merge(b1b[b1b.event_ID.isin(keep)], on=["event_ID", "station", "phase"], how="left", validate="1:1")
        assert p.pick_time.notna().all(), "pick without B1b pick_time"
        tt = (pd.to_datetime(p.pick_time, utc=True).values
              - p.event_ID.map(e.set_index("ID").origin_time).values) / np.timedelta64(1, "ns") / 1e9
        tt_shift = p.travel_time_s + p.event_ID.map(e.set_index("ID").shift_s)
        assert np.abs(tt - tt_shift).max() < 1e-3, "pick time - v4B origin disagrees with the shifted travel time"
        p["travel_time_s"] = tt                                  # pick time - v4B origin time
        n_neg = int((p.travel_time_s <= 0).sum())
        tdir = OUT / tile
        tdir.mkdir(exist_ok=True)
        if cfg["floor"] is None:
            surf, finfo = ridges_floor(inp, tdir / "floor")
        else:
            surf, finfo = cfg["floor"], json.loads((inp / "floor.json").read_text())
        e_w = e.copy()
        e_w["lat"], e_w["lon"] = ellipsoid_coords(e.lat.values, e.lon.values, *center)
        ev_lines = event_lines(e_w)
        e[["ID", "origin_time", "lat", "lon", "depth_bsl_km", "shift_s"]].to_csv(tdir / "events_v4b.csv", index=False)
        mods = {}
        for model in sorted({a[0] for a in arms.values()}):
            mp = tdir / f"MOD_{model}"
            mods[model] = product_mod(model, lon, lat, z, center, mp)
        S = {"events_tile": len(ev), "events_v4b": len(e), "dropped_no_v4b": int(n_drop), "picks": len(p),
             "picks_tt_nonpositive": n_neg, "origin_shift_s_median": float(e.shift_s.median()),
             "origin_shift_s_p05_p95": [float(e.shift_s.quantile(.05)), float(e.shift_s.quantile(.95))],
             "floor": str(surf), "floor_info": {k: finfo.get(k) for k in ("spacing_s", "nodes", "tomodd_header")},
             "mods": mods, "arms": {}}
        if p4rec is not None:
            S["p4_override"] = p4rec
            S["binary"] = str(BIN)
        for arm, (model, statics, joint) in arms.items():
            a = tdir / arm
            if a.exists():
                shutil.rmtree(a)
            (a / "Input_Files").mkdir(parents=True)
            (a / "Output_Files").mkdir()
            q = p.copy()
            if statics == "sed":
                dd = pd.read_csv(SEDDELAY[model].format(tile=tile)).set_index(["code", "phase"]).delay_s
                st = pd.MultiIndex.from_frame(q[["code", "phase"]]).map(dd).fillna(0.0).values
            else:
                st = q.static_s if statics is True else 0.0
            q["tt"] = q.travel_time_s - st
            q["tt_abs"] = q.tt + (0.0 if statics == "nocorr" else q.station_corr_s)   # D-B161 arm 18: no P-4
            dt_lines, n_pairs, n_dt = pairs_dt(e, q)
            with open(a / "Input_Files/absolute.dat", "w") as f:
                for eid, d in q.groupby("event_ID"):
                    f.write(f"#  {eid}\n")
                    for r in d.itertuples():
                        f.write(f"{r.code:<7s} {r.tt_abs:9.4f} {r.w:6.3f} {r.phase}\n")
            (a / "Input_Files/dt.ct").write_text("\n".join(dt_lines) + "\n")
            (a / "Input_Files/event.dat").write_text("\n".join(ev_lines) + "\n")
            shutil.copy(inp / "station.dat", a / "Input_Files/station.dat")
            shutil.copy(tdir / f"MOD_{model}", a / "MOD")
            shutil.copy(surf, a / "surface.dat")
            for f in ("ak135.15.SKS", "layer-16.dat"):
                shutil.copy(BIN.parent / f, a / f)
            (a / "grid.dat").touch()
            (a / "tomoDD-SE.inp").write_text(inp_file(tile, arm, joint, center))
            n_data = len(q) + n_dt
            assert len(e) <= T["limits"]["MAXEVE"] and n_data <= T["limits"]["MAXDATA"]
            S["arms"][arm] = dict(model=model, statics=statics, joint=joint, dt_pairs=n_pairs, dt_data=n_dt,
                                  abs_data=len(q))
        bj = tdir / "build.json"
        if bj.exists():                                  # keep the records of arms not rebuilt now
            old = json.loads(bj.read_text())
            S["mods"] = {**old.get("mods", {}), **S["mods"]}
            S["arms"] = {**old.get("arms", {}), **S["arms"]}
        bj.write_text(json.dumps(S, indent=1))
        summary[tile] = S
        a0 = next(iter(arms))
        status(f"built {tile} arms {','.join(arms)}: {len(e)} events with v4B ({n_drop} dropped, no v4B partner), "
               f"{len(p)} picks ({n_neg} with travel time <= 0), dt pairs {S['arms'][a0]['dt_pairs']}, "
               "MOD rock-continued nodes " + " / ".join(f"{mods[m]['nodes_rock_continued']} ({m})" for m in mods)
               + ("" if p4rec is None else f"; P-4 from {p4rec['table']} (per-pick change median P "
                                            f"{p4rec['change_P_s_median']:+.3f} s, S {p4rec['change_S_s_median']:+.3f} s)"))
    return summary


def inp_file(tile, arm, joint, center):
    jl = [0] + [1] * (len(SETS) - 1) if joint == "f" else [joint] * len(SETS)   # D-B161 "f": set 1 velocity fixed
    rows = "\n".join(f"  {s[0]:<3d}  -9    -9    -9   -9  {s[1]:5.2f} {s[2]:5.2f} {s[3]:4g} {s[4]:4g} {s[5]:6g} "
                     f"{DAMP:6g}   {j}  {THRES:g}" for s, j in zip(SETS, jl))
    return f"""* tomoDD-SE.inp written by pilot_v4b.py (D-B158 pilot: {tile} / arm {arm})
*--- input file selection
* cross correlation diff times:

*
*catalog diff times:
Input_Files/dt.ct
*
* event file:
Input_Files/event.dat
*
* station file:
Input_Files/station.dat
*
*--- output file selection
* original locations:
Output_Files/tomoDD.loc
* relocations:
Output_Files/tomoDD.reloc
* station information:
Output_Files/tomoDD.sta
* residual information:
Output_Files/tomoDD.res
* source paramater information:
Output_Files/tomoDD.src
* Velocity file
Output_Files/tomoDD.vel
* Vp Model
Output_Files/Vp_model.dat
* Vs Model
Output_Files/Vs_model.dat
* Absolute file
Input_Files/absolute.dat
*
*--- data type selection:
* IDAT   IPHA   DIST
   2      3     8000
*
*--- event clustering:
* OBSCC  OBSCT   Air_dep
    0      0     {AIR_DEP:.3f}
*
*--- solution control:
*  ISTART  ISOLV  NSET
     2       2     {len(SETS)}
* iuses iuseq invdel  stepl
    2     0     0       1
* wlat   wlon   rota
  {center[0]}  {center[1]}   0
* weight1 weight2  weight3  CC_format
    {SMOOTH[0]}    {SMOOTH[1]}    {SMOOTH[2]}       1
*
*--- data weighting and re-weighting:
* NITER WTCCP WTCCS WRCC WDCC WTCTP WTCTS WRCT WDCT WTCD DAMP JOINT THRES
{rows}
*--- event selection:
* CID
    0
* ID
"""


# ---------------------------------------------------------------- runs
def run_one(d):
    if (d / "time.txt").exists():
        return d, "done before"
    t0 = time.time()
    with open(d / "stdout.txt", "w") as so:
        r = subprocess.run(["/usr/bin/time", "-f", "%e s %U user %M KB", "-o", "time.txt", str(BIN), "tomoDD-SE.inp"],
                           cwd=d, stdout=so, stderr=subprocess.STDOUT)
    return d, f"exit {r.returncode}, {time.time() - t0:.0f} s"   # tomoDD-SE.res.ini kept: initial residuals


def run(jobs=10, arms=None):
    assert jobs <= 10
    dirs = [OUT / t / a for t in TILES for a in (arms or ALL_ARMS)]
    status(f"launching {len(dirs)} tomoDD runs, {jobs} at a time ({BIN})")
    with ThreadPoolExecutor(jobs) as ex:
        for d, msg in ex.map(run_one, dirs):
            n = len(list((d / "Output_Files").glob("tomoDD.reloc.001.*")))
            status(f"run {d.parent.name}/{d.name}: {msg}, {n} iteration files")


# ---------------------------------------------------------------- scoring
def read_reloc(path, fw):
    c = pd.read_csv(path, sep=r"\s+", header=None, usecols=[0, 1, 2, 3], names=["ID", "lat_w", "lon_w", "depth"])
    c["lat"], c["lon"] = inverse(c.lat_w.values, c.lon_w.values, fw)
    return c[["ID", "lat", "lon", "depth"]]


def iteration_rms(d):
    """Unweighted and weighted data RMS (s) of each iteration from tomoDD-SE.log ('Residual summary'); element 0 is
    the initial data (start hypocentres and origin times), element k after iteration k."""
    out, cur = [], None
    for ln in (d / "tomoDD-SE.log").read_text(errors="replace").splitlines():
        if ln.startswith("Residual summary"):
            cur = {}
            out.append(cur)
        elif cur is not None and "absolute ct rms" in ln:
            cur["rms_s"] = float(ln.split("=")[1].split()[0])
        elif cur is not None and "weighted ct rms" in ln:
            cur["wrms_s"] = float(ln.split("=")[1].split()[0])
    return out


def initial_residuals(d):
    """Absolute-data initial residuals (s) per pick from tomoDD-SE.res.ini; entries tomoDD printed as asterisks
    (|residual| >= 10 s, format overflow) are NaN and counted."""
    r = pd.read_csv(d / "tomoDD-SE.res.ini", sep=r"\s+", skiprows=1, header=None, dtype=str,
                    names=["STA", "DT", "C1", "C2", "IDX", "QUAL", "RES", "WT", "OFFS"])
    for c in ("DT", "C1", "C2", "IDX", "RES"):
        r[c] = pd.to_numeric(r[c], errors="coerce")
    r = r[r.C1 == r.C2]
    r["res_s"] = r.RES / 1000.0
    r["phase"] = np.where(r.IDX == 3, "P", "S")
    return r.rename(columns={"C1": "event_ID", "STA": "code"})[["event_ID", "code", "phase", "res_s"]]


def build_t(t_arms=None, record="build.json"):
    """Arms 1st, 2t, 3t: copies of 1s, 2, 3 with each event's start origin time moved by the median of its initial
    absolute residuals (obs - pred at the v4B hypocentre in that model); travel times in absolute.dat and dt.ct
    shifted accordingly (tt' = tt - shift)."""
    for tile in TILES:
        inp = RUNS / tile / "inputs"
        center = tuple(json.loads((inp / "forward.json").read_text())["center"])
        tdir = OUT / tile
        e = pd.read_csv(tdir / "events_v4b.csv")
        info = json.loads((tdir / record).read_text())
        for t_arm, src in ((k, T_ARMS[k]) for k in (t_arms or T_ARMS)):
            base = t_arm[:-1]
            r = initial_residuals(tdir / src)
            sh = r.groupby("event_ID").res_s.median()
            n_over = int(r.res_s.isna().sum())
            sh = sh.reindex(e.ID)
            n_none = int(sh.isna().sum())
            sh = sh.fillna(0.0)
            a = tdir / t_arm
            if a.exists():
                shutil.rmtree(a)
            shutil.copytree(tdir / base, a, ignore=shutil.ignore_patterns("Output_Files", "stdout.txt", "time.txt",
                                                                           "tomoDD-SE.log", "tomoDD-SE.res.ini"))
            (a / "Output_Files").mkdir()
            e0 = e                                       # D-B161: a START base carries its own start
            if (tdir / base / "events_start.csv").exists():
                e0 = pd.read_csv(tdir / base / "events_start.csv")
                assert (e0.ID.values == e.ID.values).all()
            et = e0.copy()
            et["origin_time"] = pd.to_datetime(et.origin_time, utc=True) + pd.to_timedelta(sh.values, unit="s")
            et["shift_t_s"] = sh.values
            et.to_csv(a / "events_start.csv", index=False)
            et["lat"], et["lon"] = ellipsoid_coords(e0.lat.values, e0.lon.values, *center)
            (a / "Input_Files/event.dat").write_text("\n".join(event_lines(et)) + "\n")
            S = dict(sh.items())
            for name, ncol in (("absolute.dat", 1), ("dt.ct", 2)):
                out, ids = [], None
                for ln in (a / "Input_Files" / name).read_text().splitlines():
                    t = ln.split()
                    if not t:
                        continue
                    if t[0] == "#":
                        ids = [int(x) for x in t[1:]]
                        out.append(ln)
                        continue
                    if ncol == 1:
                        out.append(f"{t[0]:<7s} {float(t[1]) - S[ids[0]]:9.4f} {t[2]:>6s} {t[3]}")
                    else:
                        out.append(f"{t[0]:<7s} {float(t[1]) - S[ids[0]]:9.4f} {float(t[2]) - S[ids[1]]:9.4f} "
                                   f"{t[3]:>6s} {t[4]}")
                (a / "Input_Files" / name).write_text("\n".join(out) + "\n")
            info["arms"][t_arm] = dict(info["arms"][base], origin_refit_from=src,
                                       shift_s_median=float(sh.median()),
                                       shift_s_p05_p95=[float(sh.quantile(.05)), float(sh.quantile(.95))],
                                       residuals_overflowed=n_over, events_without_residual=n_none)
            status(f"built {tile}/{t_arm}: origin times moved by median {sh.median():+.2f} s "
                   f"(5-95 % {sh.quantile(.05):+.2f} to {sh.quantile(.95):+.2f}); {n_over} overflowed residuals "
                   f"(>= 10 s) ignored; {n_none} events without a residual kept at the start time")
        (tdir / record).write_text(json.dumps(info, indent=1))


def build_start(names=None):
    """D-B161 start tests (P7): copy a built arm (same absolute and differential data) and give it another start.
    v61: v6.1 hypocentre and origin time where the event has one (master.parquet *_61), else v4B; travel times moved by
    (v4B time - v6.1 time) so that pick times are unchanged. p5 / m5: v4B depth +5 / -5 km, the shallower start kept
    at least 0.5 km below the local surface (GMT 30 s); origin time unchanged. The t copy then refits origin times."""
    for tile in TILES:
        center = tuple(json.loads((RUNS / tile / "inputs/forward.json").read_text())["center"])
        tdir = OUT / tile
        e = pd.read_csv(tdir / "events_v4b.csv")
        info = json.loads((tdir / "build.json").read_text())
        for name in names or START:
            base, start = START[name]
            a = tdir / name
            if a.exists():
                shutil.rmtree(a)
            shutil.copytree(tdir / base, a, ignore=shutil.ignore_patterns("Output_Files", "stdout.txt", "time.txt",
                                                                           "tomoDD-SE.log", "tomoDD-SE.res.ini"))
            (a / "Output_Files").mkdir()
            es = e.copy()
            t_b = pd.to_datetime(e.origin_time, utc=True)
            sh = np.zeros(len(e))                        # new origin - v4B origin (s)
            note = {}
            if start == "v61":
                m = pd.read_parquet(MASTER, columns=["ID", "time_61", "lat_61", "lon_61", "depth_61"]).set_index("ID")
                m = m.reindex(e.ID)
                ok = m[["time_61", "lat_61", "lon_61", "depth_61"]].notna().all(axis=1).values
                t61 = pd.to_datetime(m.time_61, utc=True).values
                sh[ok] = (t61[ok] - t_b.values[ok]) / np.timedelta64(1, "ns") / 1e9
                es.loc[ok, "lat"], es.loc[ok, "lon"] = m.lat_61.values[ok], m.lon_61.values[ok]
                es.loc[ok, "depth_bsl_km"] = m.depth_61.values[ok]
                es.loc[ok, "origin_time"] = pd.to_datetime(m.time_61.values[ok], utc=True)
                es["start_from"] = np.where(ok, "v6.1", "v4B")
                note = dict(with_v61=int(ok.sum()), without_v61=int((~ok).sum()),
                            origin_shift_s_median=float(np.median(sh[ok])) if ok.any() else None,
                            depth_change_km_median=float(np.median(m.depth_61.values[ok] - e.depth_bsl_km.values[ok])))
            else:
                dz = 5.0 if start == "p5" else -5.0
                z = e.depth_bsl_km.values + dz
                if dz < 0:
                    # shallower start: at least 0.5 km below the local surface, but never deeper than the v4B depth
                    # (v4B events already shallower than that keep their depth). Fixed 2026-12-06 after review P16:
                    # the first version kept every held event at its v4B depth.
                    zb = e.depth_bsl_km.values
                    zmin = -elevation(e.lon.values, e.lat.values) + 0.5
                    held = z < zmin
                    z = np.maximum(z, np.minimum(zmin, zb))
                    note = dict(shallow_start_held_below_surface=int(held.sum()),
                                not_moved=int(np.sum(np.abs(z - zb) < 1e-6)),
                                moved_less_than_5km=int(np.sum((zb - z > 1e-6) & (zb - z < 5 - 1e-6))))
                es["depth_bsl_km"] = z
                es["start_from"] = f"v4B {dz:+.0f} km"
            es["shift_start_s"] = sh
            es.to_csv(a / "events_start.csv", index=False)
            ew = es.copy()
            ew["lat"], ew["lon"] = ellipsoid_coords(es.lat.values, es.lon.values, *center)
            (a / "Input_Files/event.dat").write_text("\n".join(event_lines(ew)) + "\n")
            S = dict(zip(e.ID.values, sh))
            for fname, ncol in (("absolute.dat", 1), ("dt.ct", 2)):
                out, ids = [], None
                for ln in (a / "Input_Files" / fname).read_text().splitlines():
                    t = ln.split()
                    if not t:
                        continue
                    if t[0] == "#":
                        ids = [int(x) for x in t[1:]]
                        out.append(ln)
                        continue
                    if ncol == 1:
                        out.append(f"{t[0]:<7s} {float(t[1]) - S[ids[0]]:9.4f} {t[2]:>6s} {t[3]}")
                    else:
                        out.append(f"{t[0]:<7s} {float(t[1]) - S[ids[0]]:9.4f} {float(t[2]) - S[ids[1]]:9.4f} "
                                   f"{t[3]:>6s} {t[4]}")
                (a / "Input_Files" / fname).write_text("\n".join(out) + "\n")
            info["arms"][name] = dict(info["arms"][base], start=start, start_from_arm=base, **note)
            status(f"built {tile}/{name}: arm {base} data, start {start} {note}")
        (tdir / "build.json").write_text(json.dumps(info, indent=1))


def final_residuals(d):
    """Absolute-data final residuals (s) per pick from Output_Files/tomoDD.res (same layout as tomoDD-SE.res.ini)."""
    r = pd.read_csv(d / "Output_Files/tomoDD.res", sep=r"\s+", skiprows=1, header=None, dtype=str,
                    names=["STA", "DT", "C1", "C2", "IDX", "QUAL", "RES", "WT", "OFFS"])
    for c in ("DT", "C1", "C2", "IDX", "RES", "WT"):
        r[c] = pd.to_numeric(r[c], errors="coerce")
    r = r[r.C1 == r.C2]
    r["res_s"] = r.RES / 1000.0
    r["phase"] = np.where(r.IDX == 3, "P", "S")
    return r.rename(columns={"C1": "event_ID", "STA": "code", "WT": "wt"})[["event_ID", "code", "phase", "res_s", "wt"]]


def build_terms(names=None):
    """D-B161 station terms (TERMS): copy a built arm and subtract each station-phase's term from its travel times
    (absolute.dat and both members of dt.ct). Records in build_terms.json (build.json belongs to the p6 driver)."""
    for tile in TILES:
        tdir = OUT / tile
        rec = tdir / "build_terms.json"
        info = json.loads(rec.read_text()) if rec.exists() else {"arms": {}}
        for name in names or TERMS:
            base, src = TERMS[name]
            r = final_residuals(tdir / src)
            r = r[(r.wt > 0) & r.res_s.notna()]
            g = r.groupby(["code", "phase"]).res_s
            term = g.median().where(g.size() >= 5, 0.0).rename("term_s")
            term.reset_index().assign(n=g.size().values).to_csv(tdir / f"terms_{name}.csv", index=False)
            a = tdir / name
            if a.exists():
                shutil.rmtree(a)
            shutil.copytree(tdir / base, a, ignore=shutil.ignore_patterns("Output_Files", "stdout.txt", "time.txt",
                                                                           "tomoDD-SE.log", "tomoDD-SE.res.ini"))
            (a / "Output_Files").mkdir()
            T_ = term.to_dict()
            for fname, ncol in (("absolute.dat", 1), ("dt.ct", 2)):
                out = []
                for ln in (a / "Input_Files" / fname).read_text().splitlines():
                    t = ln.split()
                    if not t:
                        continue
                    if t[0] == "#":
                        out.append(ln)
                        continue
                    c = T_.get((t[0], t[-1]), 0.0)
                    if ncol == 1:
                        out.append(f"{t[0]:<7s} {float(t[1]) - c:9.4f} {t[2]:>6s} {t[3]}")
                    else:
                        out.append(f"{t[0]:<7s} {float(t[1]) - c:9.4f} {float(t[2]) - c:9.4f} {t[3]:>6s} {t[4]}")
                (a / "Input_Files" / fname).write_text("\n".join(out) + "\n")
            b = json.loads((tdir / "build.json").read_text())["arms"][base]
            q = term.reset_index()
            info["arms"][name] = dict(b, terms_from=src, data_from_arm=base,
                                      **{f"term_{ph}_s_median": float(q[q.phase == ph].term_s.median())
                                         for ph in ("P", "S")},
                                      **{f"term_{ph}_s_p05_p95": [float(q[q.phase == ph].term_s.quantile(x))
                                                                  for x in (.05, .95)] for ph in ("P", "S")})
            status(f"built {tile}/{name}: arm {base} data with station terms from {src} final residuals; "
                   f"median P {info['arms'][name]['term_P_s_median']:+.2f} s, S {info['arms'][name]['term_S_s_median']:+.2f} s")
        rec.write_text(json.dumps(info, indent=1))


def p6_m5():
    """Review P16: rerun the shallower-start tests with the fixed build_start; the first runs are kept as <name>_v1."""
    names = [k for k in START if k.endswith("_m5")]
    for tile in TILES:
        for k in names + [f"{k}t" for k in names]:
            d = OUT / tile / k
            if d.exists() and not (OUT / tile / f"{k}_v1").exists():
                d.rename(OUT / tile / f"{k}_v1")
    build_start(names)
    run(10, [k for k in names if not k.startswith("13f")])
    build_t([f"{k}t" for k in names])
    run(10, [f"{k}t" for k in names])
    S = score(SCORES or REPORT / "scores_p6")
    table(S, SCORES or REPORT / "scores_p6")
    status("review P16: m5 start tests rerun with the fixed start; first runs kept as *_v1")


def p6_terms():
    """D-B161 station-term arms: wait for 12t on both tiles (p6 driver), build TERMS, run 19 and 20, refit, run."""
    while not all((OUT / t / "12t/time.txt").exists() and (OUT / t / "12t/time.txt").stat().st_size > 0
                  for t in TILES):
        time.sleep(60)
    build_terms()
    run(3, ["19", "20"])
    build_t(["19t", "19ft", "20t"], record="build_terms.json")
    run(3, ["19t", "19ft", "20t"])
    status("D-B161 station-term arms done (19, 19t, 19ft, 20, 20t)")


def event_lines(e_w):
    out = []
    for r in e_w.itertuples():
        t = pd.Timestamp(r.origin_time)
        cs = int(round((t.second + t.microsecond / 1e6) * 100))
        if cs >= 6000:                                  # 59.995 s and up: tomoDD reads SSSS as centiseconds
            t, cs = t.floor("min") + pd.Timedelta(minutes=1), cs - 6000
        out.append(f"{t.strftime('%Y%m%d')}  {t.hour:02d}{t.minute:02d}{cs:04d} {r.lat:10.6f} {r.lon:11.6f} "
                   f"{r.depth_bsl_km:8.3f} 1.0 0.0 0.0 0.0 {r.ID:10d} 0")
    return out


_GRID = {}


def elevation(lon, lat):
    """GMT earth_relief 30 s (gridline), as master.parquet's elev_* columns (compare/scripts/b_master.py)."""
    if "g" not in _GRID:
        import pygmt
        _GRID["g"] = pygmt.datasets.load_earth_relief(resolution="30s", region=[-133, -118, 38, 52.5],
                                                      registration="gridline")
    g = _GRID["g"]
    return g.interp(lon=xr.DataArray(np.asarray(lon), dims="p"), lat=xr.DataArray(np.asarray(lat), dims="p")).values / 1e3


def ref_sets(ids):
    """Reference depths (km below sea level) for the given event IDs."""
    L = pd.read_parquet(LOCAL, columns=["ID", "loc_src", "loc_z_bsl", "loc_elev"])
    L = L[L.ID.isin(ids)]
    m = pd.read_parquet(MASTER, columns=["ID", "z_mtc", "region"])
    m = m[m.ID.isin(ids)]
    R = {}
    h = L[L.loc_src.str.startswith("Hutchinson")]
    R["Hutchinson 2023 seaward"] = h[h.loc_elev < -2].set_index("ID").loc_z_bsl
    R["Hutchinson 2023 landward"] = h[h.loc_elev >= -2].set_index("ID").loc_z_bsl
    R["Lange 2026"] = L[L.loc_src.str.startswith("Lange")].set_index("ID").loc_z_bsl
    R["Ren 2023"] = L[L.loc_src.str.startswith("Ren")].set_index("ID").loc_z_bsl
    R["MT centroid"] = m.dropna(subset=["z_mtc"]).set_index("ID").z_mtc
    return R, m.set_index("ID").region


def score_cat(c, R, region, label):
    """c: ID, lat, lon, depth (km bsl). One row per reference + seafloor rows."""
    c = c.set_index("ID")
    rows = []
    for name, ref in R.items():
        d = (c.depth.reindex(ref.index) - ref).dropna()
        rows.append(dict(label, metric=name, n=len(d), median=d.median() if len(d) else np.nan,
                         median_abs=d.abs().median() if len(d) else np.nan))
    el = elevation(c.lon.values, c.lat.values)
    bss = c.depth.values + el                       # below the local surface (land or seafloor)
    bsf = c.depth.values + np.minimum(el, 0)        # below the seafloor offshore
    rows.append(dict(label, metric="above surface (share)", n=len(c), median=float(np.mean(bss < 0)), median_abs=np.nan))
    reg = region.reindex(c.index).values
    for rg in ("Blanco", "Explorer"):
        s = reg == rg
        rows.append(dict(label, metric=f"{rg}: depth below seafloor", n=int(s.sum()),
                         median=float(np.median(bsf[s])) if s.any() else np.nan, median_abs=np.nan))
    return rows


def score(out=None):
    out = Path(out) if out else (SCORES or REPORT)
    rows = []
    for tile in TILES:
        inp = RUNS / tile / "inputs"
        fw = json.loads((inp / "forward.json").read_text())
        e = pd.read_csv(OUT / tile / "events_v4b.csv")
        R, region = ref_sets(e.ID)
        base = {"tile": tile}
        rows += score_cat(e[["ID", "lat", "lon", "depth_bsl_km"]].rename(columns={"depth_bsl_km": "depth"}), R, region,
                          dict(base, arm="v4B start", iteration=0))
        m = pd.read_parquet(MASTER, columns=["ID", "lat_61", "lon_61", "depth_61"])
        m = m[m.ID.isin(e.ID)].dropna().rename(columns={"lat_61": "lat", "lon_61": "lon", "depth_61": "depth"})
        rows += score_cat(m, R, region, dict(base, arm="v6.1", iteration=0))
        for arm in ALL_ARMS:
            d = OUT / tile / arm
            if not (d / "tomoDD-SE.log").exists():
                continue
            rms = iteration_rms(d)
            files = sorted((d / "Output_Files").glob("tomoDD.reloc.001.[0-9][0-9][0-9]"))
            for f in files:
                it = int(f.name.split(".")[-1])
                c = read_reloc(f, fw)
                r = rms[it] if it < len(rms) else {}
                rows += score_cat(c, R, region, dict(base, arm=arm, iteration=it, rms_s=r.get("rms_s", np.nan),
                                                     wrms_s=r.get("wrms_s", np.nan), n_events=len(c)))
            if rms:                                     # iteration 0 of the arm: its start, with the start data RMS
                st = pd.read_csv(d / "events_start.csv") if (d / "events_start.csv").exists() else e
                rows += score_cat(st[["ID", "lat", "lon", "depth_bsl_km"]].rename(columns={"depth_bsl_km": "depth"}),
                                  R, region, dict(base, arm=arm, iteration=0, rms_s=rms[0].get("rms_s", np.nan),
                                                  wrms_s=rms[0].get("wrms_s", np.nan), n_events=len(st)))
    S = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    S.to_csv(out / "scores.csv", index=False)
    status(f"scored: {len(S)} rows -> {out / 'scores.csv'}")
    return S


# ---------------------------------------------------------------- figure and table
PRIMARY = {"1s": "arm 1: v0.4.2, relocation", "2": "arm 2: column A, relocation", "3": "arm 3: column A, joint Vp+Vs"}
REFS = ["Hutchinson 2023 seaward", "Hutchinson 2023 landward", "Lange 2026", "Ren 2023"]


FIGS = {"fig_depth_vs_iteration.png": None,
        "fig_depth_vs_iteration_cellnodes.png": {"2": "arm 2: column A, point nodes, relocation",
                                                 "4": "arm 4: column A, cell nodes, relocation",
                                                 "5": "arm 5: v0.5.0, cell nodes, relocation",
                                                 "6": "arm 6: v0.5.0, cell nodes, joint Vp+Vs"},
        "fig_depth_vs_iteration_seddelay.png": {"5": "arm 5: v0.5.0, cell nodes, relocation",
                                                "8": "arm 8: v0.5.0, slow top as station delays, relocation",
                                                "9": "arm 9: v0.5.0, slow top as station delays, joint Vp+Vs"}}


def fig(S=None, name="fig_depth_vs_iteration.png"):
    sys.path.insert(0, str(REPO_MAIN / "data/catalog_v4B/compare/scripts"))
    import style                                        # noqa: E402  (compare/scripts palette)
    import matplotlib.pyplot as plt
    style.setup()
    fdir = SCORES or REPORT
    S = pd.read_csv(fdir / "scores.csv") if S is None else S
    lab_of = FIGS[name] or PRIMARY
    if FIGS[name] is None:
        col = {"1s": style.RED, "2": style.BLUES[2], "3": style.BLUES[4]}
    elif "8" in FIGS[name]:
        col = {"5": style.RED, "8": style.BLUES[2], "9": style.BLUES[4]}
    else:
        col = {"2": style.BLUES[1], "4": style.BLUES[4], "5": style.RED, "6": style.TXT2}   # v4B/v6.1 lines keep their own
    panels = [("ridges_north_v2", "Hutchinson 2023 seaward"), ("ridges_north_v2", "Hutchinson 2023 landward"),
              ("ridges_north_v2", "Explorer: depth below seafloor"), ("blanco_m0g", "Lange 2026"),
              ("blanco_m0g", "Ren 2023"), ("blanco_m0g", "Blanco: depth below seafloor")]
    f, ax = plt.subplots(2, 3, figsize=(7.2, 4.9), sharex=True)
    for a, (tile, met) in zip(ax.ravel(), panels):
        g = S[(S.tile == tile) & (S.metric == met)]
        for base, c, lab in (("v4B start", style.C["v4B"], "v4B start"), ("v6.1", style.C["v6.1"], "v6.1")):
            v = g[g.arm == base]["median"]
            if len(v):
                a.axhline(float(v.iloc[0]), color=c, lw=1.2, ls=(0, (4, 2)), label=lab)
        for arm, c in col.items():
            for suf, ls, lw in (("", "-", 1.6), ("t", (0, (1.5, 1.2)), 1.2)):
                k = arm + suf
                h = g[g.arm == k].sort_values("iteration")
                if len(h):
                    lab = lab_of[arm] + (" (origin times refit)" if suf else "")
                    a.plot(h.iteration, h["median"], color=c, ls=ls, lw=lw, marker="o" if not suf else None,
                           ms=2.2, label=lab)
        n = int(g[g.arm == "v4B start"].n.iloc[0]) if len(g[g.arm == "v4B start"]) else 0
        tl = "Nootka-Explorer tile" if tile.startswith("ridges") else "Blanco tile"
        a.set_title(f"{met}\n{tl}, n = {n}", fontsize=8, loc="left")
        if "seafloor" not in met:
            a.axhline(0, color=style.REF, lw=0.6)
    for a in ax[:, 0]:
        a.set_ylabel("median depth minus\nreference (km)")
    ax[0, 2].set_ylabel("median depth below\nseafloor (km)")
    ax[1, 2].set_ylabel("median depth below\nseafloor (km)")
    for a in ax[1]:
        a.set_xlabel("tomoDD iteration (0 = start)")
        a.set_xticks([0, 3, 6, 9, 12])
    h, l = ax[0, 0].get_legend_handles_labels()
    f.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.1))
    f.tight_layout()
    fdir.mkdir(parents=True, exist_ok=True)
    f.savefig(fdir / name)
    status(f"figure {fdir / name}")


def table(S=None, out=None):
    out = Path(out) if out else (SCORES or REPORT)
    S = pd.read_csv(out / "scores.csv") if S is None else S
    rows_out = []
    for tile in TILES:
        g = S[S.tile == tile]
        last = g.groupby("arm").iteration.max()
        rows = ["v4B start", "v6.1", "1s", "2", "3", "1", "2s", "3s", "1st", "2t", "3t",
                "4", "4t", "7", "7t", "5", "5t", "6", "6t", "8", "8t", "9", "9t", "12", "10", "10t", "11", "11t"]
        rows += [a for a in P6_SOURCES + P6_T1 + P6_T2 + ["19", "19t", "19ft", "20", "20t"] if a not in rows]
        for arm in rows:
            if arm not in last.index:
                continue
            h = g[(g.arm == arm) & (g.iteration == last[arm])].set_index("metric")
            r = {"tile": tile, "arm": arm, "iteration": int(last[arm])}
            for m in REFS + ["MT centroid"]:
                if m in h.index and h.loc[m, "n"] > 0:
                    r[m] = f"{h.loc[m, 'median']:+.1f} / {h.loc[m, 'median_abs']:.1f} ({int(h.loc[m, 'n'])})"
                else:
                    r[m] = "none"
            r["above surface %"] = f"{100 * h.loc['above surface (share)', 'median']:.1f}"
            for rg in ("Blanco", "Explorer"):
                m = f"{rg}: depth below seafloor"
                r[f"{rg} bsf (n)"] = (f"{h.loc[m, 'median']:.1f} ({int(h.loc[m, 'n'])})" if h.loc[m, "n"] > 0
                                      else "none")
            z = g[(g.arm == arm) & (g.iteration == 0)]
            r["RMS s start -> end"] = (f"{z.rms_s.iloc[0]:.3f} -> {h.rms_s.iloc[0]:.3f}"
                                       if "rms_s" in h and len(z) and pd.notna(h.rms_s.iloc[0]) else "")
            rows_out.append(r)
    t = pd.DataFrame(rows_out)
    t.to_csv(out / "score_table.csv", index=False)
    return t


def p6():
    """D-B161 driver: Ren 1D nodes, templates, start variants, first refits, run sources + first t copies, second
    refits, run them, score everything into scores_p6/."""
    new = [k for k in ARMS if k not in START and k not in
           ("1s", "1", "2s", "2", "3s", "3", "4", "7", "5", "6", "8", "9", "10", "11", "12")]
    status(f"D-B161 p6: building {','.join(new)}")
    build(new)
    build_start()
    build_t(P6_T1)
    run(10, P6_SOURCES + P6_T1)
    build_t(P6_T2)
    run(10, P6_T2)
    out = SCORES or REPORT / "scores_p6"
    S = score(out)
    table(S, out)
    status(f"D-B161 p6 done: {out}/scores.csv, score_table.csv")


if __name__ == "__main__":
    cmd = sys.argv[1]
    arms = sys.argv[sys.argv.index("--arms") + 1].split(",") if "--arms" in sys.argv else None
    opt = {k: sys.argv[sys.argv.index(f"--{k}") + 1] for k in ("out", "bin", "scores", "status", "p4")
           if f"--{k}" in sys.argv}
    configure(out=opt.get("out"), binary=opt.get("bin"), scores=opt.get("scores"), status=opt.get("status"),
              p4=opt.get("p4"))
    if cmd == "build":
        print(json.dumps(build(arms), indent=1))
    elif cmd == "build_t":
        build_t(arms)
    elif cmd == "run":
        run(int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 10, arms)
    elif cmd == "build_start":
        build_start(arms)
    elif cmd == "p6":
        p6()
    elif cmd == "p6_terms":
        p6_terms()
    elif cmd == "p6_m5":
        p6_m5()
    elif cmd == "score":
        S = score()
        print(table(S).to_string())
        for name in FIGS:
            fig(S, name)
    else:
        raise SystemExit(__doc__)
