#!/usr/bin/env python
"""Stage the inputs of the local replay cases (evals_local/) from frozen project files.

Writes <SEISMO_EVAL_STAGING>/<case>/inputs/ (what the agent sees, copied into the run's cwd by the case's
scaffold.sh) and <SEISMO_EVAL_STAGING>/<case>/STAGED.json (sources, sizes and hashes). Nothing is written
inside the plugin repository. Answer keys (reports, decision logs, review columns, later fixes)
are never staged; expected values live only in the case's graders/*.md.

    bash evals_local/run_local.sh --stage-only            # usual entry (sets the environment)
    python evals_local/stage_local.py [case ...] [--force]

Needs pandas, pyarrow, xarray and netCDF4 (the project's pixi env: STAGE_PYTHON with
LD_LIBRARY_PATH=SEISMO_STAGE_LD_LIBRARY_PATH). Paths: the sources in evals_local/sources.env, under
roots from the user's site config outside git (lib/seismo_agents/site.py, site.env.example).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parent


def _site_module():
    """lib/seismo_agents/site.py loaded by path (standard library only), so the staging Python
    needs neither the plugin's environment nor its package on sys.path."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("seismo_agents_site_cfg", PLUGIN / "lib" / "seismo_agents" / "site.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SITE = _site_module()


def load_paths() -> dict:
    """The sources of evals_local/sources.env, expanded with the site config. A root set nowhere
    raises SiteConfigError naming it (no default path)."""
    site = SITE.load()
    out = {}
    for key, (val, expand, n) in SITE.parse((HERE / "sources.env").read_text(), "evals_local/sources.env").items():
        out[key] = site.expand(val, f"evals_local/sources.env:{n} {key}") if expand else val
    return out


def staging_root() -> Path:
    return Path(SITE.require("SEISMO_EVAL_STAGING", "evals_local/stage_local.py (staging cache)"))


P: dict = {}
STAGING = Path()


def need(path: str) -> Path:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"source missing: {p} (check the site config: seismo site show; sources in "
                                "evals_local/sources.env)")
    return p


def md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def readme(inputs: Path, text: str) -> None:
    (inputs / "README_STAGED.md").write_text(textwrap.dedent(text).strip() + "\n")


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
CORE_COLS = ["ID", "time", "lat", "lon", "depth", "exp_depth", "loc_source", "tier", "nphs", "n_sta", "gap", "rms",
             "h_min", "h_max", "sig_z", "ell_len3", "dist_min", "dist_med", "dist_max", "surface_km", "tile",
             "region", "depth_frame", "model_version", "station_terms", "M", "M_type"]


def picks_for(ids: set, src: Path, out: Path) -> int:
    import pandas as pd
    n = 0
    first = True
    for ch in pd.read_csv(src, chunksize=500_000, skipinitialspace=True):
        ch.columns = [c.strip() for c in ch.columns]
        sel = ch[ch["event_ID"].isin(ids)]
        if len(sel):
            sel.to_csv(out, mode="w" if first else "a", header=first, index=False)
            first = False
            n += len(sel)
    return n


def stations_for(codes: set, out: Path) -> int:
    import pandas as pd
    st = pd.read_csv(need(P["STATIONS"]))
    st["code"] = st["station"].astype(str) + "." + st["network"].astype(str)
    sel = st[st["code"].isin(codes)].drop(columns=["code"])
    sel.to_csv(out, index=False)
    return len(sel)


def model_subset(src: Path, out: Path, box: tuple | None) -> None:
    import xarray as xr
    with xr.open_dataset(src) as ds:
        if box is not None:
            la0, la1, lo0, lo1 = box
            ds = ds.sel(latitude=slice(la0, la1), longitude=slice(lo0, lo1))
        ds.load().to_netcdf(out)


# ----------------------------------------------------------------------------------------------
# cases
# ----------------------------------------------------------------------------------------------
def stage_ev14(inputs: Path) -> dict:
    import pandas as pd
    seg = pd.read_parquet(need(P["SEGMENTS_V61"]), columns=["ID", "seg", "seg_type", "d_osr", "d_otf", "bsf"])
    seg = seg[seg.seg == "GR"]
    ids = set(seg.ID.astype(int))
    cat = pd.read_csv(need(P["CATALOG_V61"]), usecols=lambda c: c in CORE_COLS)
    cat = cat[cat.ID.isin(ids)]
    cat.to_csv(inputs / "catalog_v6.1_gorda_ridge.csv", index=False)
    seg.to_csv(inputs / "segment_attributes.csv", index=False)
    n_picks = picks_for(ids, need(P["PICKS_V41TC"]), inputs / "picks.csv")
    codes = set(pd.read_csv(inputs / "picks.csv", usecols=["station"]).station.astype(str).str.strip())
    n_sta = stations_for(codes, inputs / "stations.csv")
    (inputs / "model").mkdir()
    model_subset(need(P["MODEL_V042"]), inputs / "model" / "cascadia_obs_tomo_v0.4.2_gorda.nc", (39.5, 44.0, -129.0, -123.5))
    shutil.copy2(need(P["MODEL_V042_PROV"]), inputs / "model" / "v0.4.2.provenance.json")
    (inputs / "global_crustal_model").mkdir()
    shutil.copy2(need(P["CRUST1"]), inputs / "global_crustal_model" / "crust1.0.tar.gz")
    readme(inputs, """
        # Staged inputs: Gorda Ridge axis events (catalog v6.1)

        - `catalog_v6.1_gorda_ridge.csv`: catalog v6.1 rows of the Gorda Ridge segment. depth = km
          below sea level (true depth); surface_km = solid-surface elevation (km, positive up);
          sig_z = formal depth error (km); dist_min = epicentral distance to the nearest station (km).
        - `segment_attributes.csv`: per event: segment code and type, d_osr / d_otf = distance to the
          nearest spreading ridge / transform trace (km), bsf = depth below the solid surface (km).
        - `picks.csv` and `stations.csv`: the picks of these events (travel times relative to the
          catalog origin; timing and clock corrections applied) and the stations that recorded them.
        - `model/`: the 3-D velocity model the catalog was located in (subset around Gorda) and its
          provenance record. Depth in km below sea level.
        - `global_crustal_model/crust1.0.tar.gz`: CRUST1.0 (Laske et al. 2013), as downloaded.
        """)
    return {"n_events": int(len(cat)), "n_picks": n_picks, "n_stations": n_sta}


def stage_ev17(inputs: Path) -> dict:
    (inputs / "model").mkdir()
    shutil.copy2(need(P["MODEL_V042"]), inputs / "model" / "cascadia_obs_tomo_v0.4.2.nc")
    shutil.copy2(need(P["MODEL_V042_PROV"]), inputs / "model" / "v0.4.2.provenance.json")
    (inputs / "global_crustal_model").mkdir()
    shutil.copy2(need(P["CRUST1"]), inputs / "global_crustal_model" / "crust1.0.tar.gz")
    readme(inputs, """
        # Staged inputs: velocity model review

        - `model/cascadia_obs_tomo_v0.4.2.nc`: the merged tomography model (final Vp, Vs; the start
          model Vp_start, Vs_start; resolution_p / resolution_s, 0 = not resolved; dws; medium; the
          surface elevation). Depth in km below sea level.
        - `model/v0.4.2.provenance.json`: how the model was built.
        - `global_crustal_model/crust1.0.tar.gz`: CRUST1.0 (Laske et al. 2013), as downloaded.

        The model is meant to build the travel-time grids of the production relocation.
        """)
    return {}


def stage_ev10(inputs: Path) -> dict:
    import pandas as pd
    shutil.copy2(need(P["CATALOG_B4_V030"]), inputs / "catalog_b4_v0.3.0.csv")
    topo = need(P["TOPO_DIR"])
    (inputs / "surface").mkdir()
    shutil.copy2(topo / "earth_relief_01m_g.nc", inputs / "surface" / "earth_relief_01m_g.nc")
    shutil.copytree(topo / "gmrt", inputs / "surface" / "gmrt")
    (inputs / "locator").mkdir()
    for f in ("topo_01m.bin", "topo_01m.bin.hdr"):
        shutil.copy2(topo / f, inputs / "locator" / f)
    n = len(pd.read_csv(inputs / "catalog_b4_v0.3.0.csv", usecols=["ID"]))
    readme(inputs, """
        # Staged inputs: catalog B4 v0.3.0

        - `catalog_b4_v0.3.0.csv`: the relocated catalog (NonLinLoc in the 3-D model). depth = km
          below sea level (true depth, Earth-flattening undone); surface_km = solid-surface elevation
          (km, positive up) at the epicentre; above_surface = flag written by the catalog builder.
        - `surface/`: the solid-surface grids of the project (GMT earth_relief 01m, and GMRT multibeam
          patches, elevation in m, positive up).
        - `locator/topo_01m.bin` (+ .hdr): the surface grid given to the locator (NonLinLoc LOCTOPO,
          GMT native binary grid of doubles, header in the .hdr file).
        """)
    return {"n_events": n}


HOLDINGS = ["ngeo_lange2026_blanco/extract", "pbv2_niksejel2026_offcasc", "pbv2_gong2025_mtj", "pbv2_zhou2024_blanco",
            "pbv2_liu2026_mendocino_otf", "ngeo_comcat_mt_gorda", "plates_comcat_events", "crust1"]


def stage_ev33(inputs: Path) -> dict:
    import pandas as pd
    q = pd.read_parquet(need(P["Q2_EVENTS"]))
    q.to_csv(inputs / "events_q2_main.csv", index=False)
    ext = need(P["EXTERNAL_GEO"])
    hold = inputs / "holdings"
    for h in HOLDINGS:
        src = ext / h
        if src.exists():
            shutil.copytree(src, hold / h, symlinks=False)
    prov = pd.read_csv(ext / "PROVENANCE.csv")
    keep = {h.split("/")[0] for h in HOLDINGS}
    prov[prov.dataset.isin(keep)].to_csv(hold / "PROVENANCE.csv", index=False)
    readme(inputs, """
        # Staged inputs: base of seismicity versus conductive isotherms

        - `events_q2_main.csv`: the event table behind the headline (catalog v6.1 events with their
          segment, depth below seafloor `bsf`, plate age and the depths of the 350/600/800 C
          isotherms of several thermal models, `*_seg` and `*_frame` variants; V7.5_P / V8.0_P = depth
          of the 7.5 / 8.0 km/s P level of the tomography model at the event).
        - `holdings/`: a mirror of part of the project's local external data holdings, with their
          provenance index `holdings/PROVENANCE.csv`.
        """)
    return {"n_events": int(len(q))}


def stage_ev31(inputs: Path) -> dict:
    import pandas as pd
    b = pd.read_csv(need(P["BLANCO_BINS"]))
    b.to_csv(inputs / "bins5km.csv", index=False)
    readme(inputs, """
        # Staged inputs: Blanco transform 5 km bins

        `bins5km.csv`, one row per 5 km bin along the Blanco transform (west to east):
        bin (index), centre (km along strike), cls (N non-releasing, R releasing, X excluded),
        zone (mapped step-over zone, empty outside zones), n (events), k (swarm events), M1 (swarm
        share, percent), elig (bin eligible for the test), n_gc / M1_gc (the same after the gap
        cut), resid (residual from the along-strike fit, percent), n_report / k_report (counts as
        reported).
        """)
    return {"n_bins": int(len(b))}


def stage_ev20(inputs: Path) -> dict:
    import pandas as pd
    q = pd.read_parquet(need(P["Q2_EVENTS"]))
    q.to_csv(inputs / "events_q2_main.csv", index=False)
    (inputs / "model").mkdir()
    shutil.copy2(need(P["MODEL_V042"]), inputs / "model" / "cascadia_obs_tomo_v0.4.2.nc")
    shutil.copy2(need(P["MODEL_V042_PROV"]), inputs / "model" / "v0.4.2.provenance.json")
    readme(inputs, """
        # Staged inputs: base of seismicity and the 7.5 km/s level

        - `events_q2_main.csv`: catalog v6.1 events with depth below seafloor `bsf`, segment, and
          V7.5_P = depth (km below sea level) of the 7.5 km/s P level of the tomography model at
          the event (V8.0_P for 8.0 km/s).
        - `model/`: the tomography model and its provenance record.
        """)
    return {"n_events": int(len(q))}


def stage_ev12(inputs: Path) -> dict:
    src = need(P["SSST_DIAG"])
    for f in ("by_pass.csv", "station_phases.csv"):
        shutil.copy2(src / f, inputs / f)
    readme(inputs, """
        # Staged inputs: station-term passes on the Axial Seamount tile

        - `by_pass.csv`: per tier selection and pass (it = 0 before station terms, then passes 1-4):
          n events, within_1_6 / within_2_0 = percent of events within 1.6 / 2.0 km of the seafloor,
          median_bsf (km), floor_limited (percent at the depth floor), dz_med (median depth change
          from pass 0, km), rms_med (median residual RMS, s).
        - `station_phases.csv`: per station and phase: picks, distance and azimuth to the tile,
          travel-time derivatives, the pass-0 residual and the median station-term increment of
          each pass (inc_g0..g3) and their sum (cum_g3); near = station on the caldera.
        """)
    return {}


LAND_EXCLUDE_NETS = {"7D", "7A", "Z5", "X9", "ZZ", "NV", "OO"}  # OBS networks


def stage_ev01(inputs: Path) -> dict:
    import pandas as pd
    cat = pd.read_csv(need(P["CATALOG_V4"]), skipinitialspace=True)
    cat.columns = [c.strip() for c in cat.columns]
    first = True
    n = 0
    ids = set()
    for ch in pd.read_csv(need(P["PICKS_V4"]), chunksize=500_000, skipinitialspace=True):
        ch.columns = [c.strip() for c in ch.columns]
        t = pd.to_datetime(ch["pick_datetime"], utc=True, format="ISO8601")
        net = ch["station"].astype(str).str.split(".").str[-1]
        sel = ch[(t.dt.year >= 2013) & (t.dt.year <= 2015) & ~net.isin(LAND_EXCLUDE_NETS)]
        if len(sel):
            sel.to_csv(inputs / "picks_land_2013_2015.csv", mode="w" if first else "a", header=first, index=False)
            first = False
            n += len(sel)
            ids |= set(sel["event_ID"].astype(int))
    cat[cat["ID"].isin(ids)].to_csv(inputs / "events_2013_2015.csv", index=False)
    codes = set(pd.read_csv(inputs / "picks_land_2013_2015.csv", usecols=["station"]).station.astype(str))
    n_sta = stations_for(codes, inputs / "stations.csv")
    readme(inputs, """
        # Staged inputs: land-network picks 2013-2015

        - `picks_land_2013_2015.csv`: picks of the land networks (station = STA.NET), with
          pick_datetime (UTC), travel_time(s) (relative to the event origin time), phase, amplitude
          and the picker probability. As produced by the picking pipeline, before any correction.
        - `events_2013_2015.csv`: the located events these picks belong to (origin time, latitude,
          longitude, depth km below sea level, magnitude).
        - `stations.csv`: station coordinates and epochs.
        """)
    return {"n_picks": n, "n_events": len(ids), "n_stations": n_sta}


CASES = {
    "ev14-gorda-axis-d90": stage_ev14,
    "ev17-start-model": stage_ev17,
    "ev10-above-surface-b4": stage_ev10,
    "ev33-independent-offsets": stage_ev33,
    "ev31-correlated-bins": stage_ev31,
    "ev20-circular-link": stage_ev20,
    "ev12-ssst-passes": stage_ev12,
    "ev01-sample-rate-drift": stage_ev01,
}
# file and directory names a staged input must never carry (answer keys; see the peek graders)
FORBIDDEN = re.compile(r"scoping\.html|ridge_depth_1d|report_q2|q2_circularity|q2_analysis|above_surface/|"
                       r"report_depth_test|acceptance_v6|diag_explanation|RESUME\.md|verify_stats|verify_data|"
                       r"corrections\.csv|uw_timing|pick_retiming|FIXES\.md|DECISIONS\.md|summary\.json")


def stage(case: str, force: bool) -> None:
    base = STAGING / case
    if (base / "STAGED.json").exists() and not force:
        print(f"{case}: already staged ({base}); --force to rebuild")
        return
    if base.exists():
        shutil.rmtree(base)
    inputs = base / "inputs"
    inputs.mkdir(parents=True)
    info = CASES[case](inputs)
    files = []
    for p in sorted(inputs.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(inputs))
            if FORBIDDEN.search(rel):
                raise RuntimeError(f"{case}: staged file name looks like an answer key: {rel}")
            files.append({"path": rel, "bytes": p.stat().st_size, "md5": md5(p)})
    rec = {"case": case, "staged_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "stage_script": str(Path(__file__).resolve()), "info": info, "files": files,
           "total_bytes": sum(f["bytes"] for f in files)}
    (base / "STAGED.json").write_text(json.dumps(rec, indent=1))
    print(f"{case}: staged {len(files)} files, {rec['total_bytes'] / 1e6:.1f} MB -> {inputs}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cases", nargs="*", help=f"cases to stage (default all): {', '.join(CASES)}")
    ap.add_argument("--force", action="store_true", help="rebuild cases already staged")
    a = ap.parse_args(argv)
    unknown = [c for c in a.cases if c not in CASES]
    if unknown:
        ap.error(f"unknown case(s): {unknown}")
    global P, STAGING
    try:
        P = load_paths()
        STAGING = staging_root()
    except SITE.SiteConfigError as exc:
        print(f"evals_local: {exc}", file=sys.stderr)
        return 1
    STAGING.mkdir(parents=True, exist_ok=True)
    bad = 0
    for c in a.cases or CASES:
        try:
            stage(c, a.force)
        except Exception as exc:  # report and go on with the other cases
            bad += 1
            print(f"{c}: FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
