"""Shared synthetic fixtures (planted truth only; no project data).

Toy oceanic region: 3 km of water, 6 km of crust, a mantle at 8.0 km/s ("true"), a slow start
model with no Moho (7.1-7.3 km/s below 9 km), and an alternative model with a 4 km thicker crust
and the same mantle ("alt"). One station 5 km from the test epicentres, the others 40-150 km
away ("sparse"), or three more stations within 16 km ("dense"). Catalogs, surfaces, model grids
and run directories are built in tmp_path by the `toy` fixture.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

PLUGIN = Path(__file__).resolve().parents[1]
LIB = PLUGIN / "lib"
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

LAT0, LON0 = 5.0, -150.0           # toy coordinates in open ocean, not a study area
KM_PER_DEG = np.pi * 6371.0 / 180.0
WATER_KM = 3.0

TRUE_MODEL = pd.DataFrame({"depth_km": [0.0, 3.0, 5.0, 9.0], "vp": [1.5, 5.0, 6.7, 8.0],
                           "vs": [0.0, 2.8, 3.8, 4.6]})
SLOW_MODEL = pd.DataFrame({"depth_km": [0.0, 3.0, 5.0, 9.0, 16.0, 23.0],
                           "vp": [1.5, 5.0, 6.7, 7.1, 7.2, 7.3], "vs": [0.0, 2.8, 3.8, 4.0, 4.05, 4.1]})
ALT_MODEL = pd.DataFrame({"depth_km": [0.0, 3.0, 5.0, 13.0], "vp": [1.5, 5.0, 6.7, 8.0],
                          "vs": [0.0, 2.8, 3.8, 4.6]})
MODELS = {"true": TRUE_MODEL, "slow": SLOW_MODEL, "alt": ALT_MODEL}

SPARSE = [("N01", 5.0, 30.0), ("F01", 40.0, 80.0), ("F02", 60.0, 120.0), ("F03", 85.0, 200.0),
          ("F04", 110.0, 260.0), ("F05", 150.0, 320.0), ("F06", 70.0, 10.0)]
DENSE = SPARSE + [("N02", 8.0, 150.0), ("N03", 12.0, 260.0), ("N04", 16.0, 330.0)]
PICK_EVENTS = [("E000", 8.0), ("E001", 10.0), ("E002", 12.0)]   # at (LAT0, LON0)
ORIGIN = pd.Timestamp("2026-01-01T00:00:00Z")


def offset_point(dist_km: float, az_deg: float, lat0: float = LAT0, lon0: float = LON0):
    lat = lat0 + dist_km * np.cos(np.radians(az_deg)) / KM_PER_DEG
    lon = lon0 + dist_km * np.sin(np.radians(az_deg)) / (KM_PER_DEG * np.cos(np.radians(lat0)))
    return float(lat), float(lon)


def oceanic_reference(unit_type, age_myr=None, water_depth_km=None, crust_thickness_km=None, overrides=None):
    """Stand-in for priors.reference_profile: water, 6.5 km crust, mantle 8.0-8.2 km/s."""
    if unit_type not in ("oceanic_plate", "ridge_axis", "transform"):
        raise KeyError(f"no toy prior for {unit_type}")
    wd = WATER_KM if water_depth_km is None else float(water_depth_km)
    hc = 6.5 if crust_thickness_km is None else float(crust_thickness_km)
    rows = [(0.0, 1.5, 0.0, "water", 0.0), (wd, 5.0, 2.8, "crust", 0.3), (wd + 2.0, 6.6, 3.7, "crust", 0.3),
            (wd + hc, 8.0, 4.6, "mantle", 0.15), (60.0, 8.2, 4.7, "mantle", 0.15)]
    return pd.DataFrame(rows, columns=["depth_km", "vp", "vs", "layer", "sigma_vp"])


def step_column(model: pd.DataFrame, z: np.ndarray, col: str = "vp") -> np.ndarray:
    k = np.searchsorted(model.depth_km.to_numpy(), z, side="right") - 1
    return model[col].to_numpy()[np.clip(k, 0, None)]


# ---------------------------------------------------------------------------------------------
class Toy:
    lat0, lon0, water_km = LAT0, LON0, WATER_KM
    models = MODELS
    reference = staticmethod(oceanic_reference)
    offset_point = staticmethod(offset_point)

    def __init__(self, tmp: Path):
        self.tmp = Path(tmp)

    # ---- 1-D models, stations, picks
    def write_models(self, names=("true", "slow", "alt"), where: Path | None = None) -> dict[str, Path]:
        d = Path(where or self.tmp)
        d.mkdir(parents=True, exist_ok=True)
        out = {}
        for n in names:
            out[n] = d / f"model_{n}.csv"
            MODELS[n].to_csv(out[n], index=False)
        return out

    def stations(self, geometry: str = "sparse") -> pd.DataFrame:
        geo = SPARSE if geometry == "sparse" else DENSE
        rows = []
        for s, d, a in geo:
            la, lo = offset_point(d, a)
            rows.append(dict(station=s, lat=la, lon=lo, elev_m=-1000 * WATER_KM))
        return pd.DataFrame(rows)

    def picks(self, geometry: str = "sparse", model: str = "true", noise: float = 0.02, seed: int = 0,
              phases: str = "P") -> pd.DataFrame:
        from seismo_agents.locate1d import first_arrival, haversine_km, model_from_frame

        rng = np.random.default_rng(seed)
        st = self.stations(geometry)
        rows = []
        for i, (eid, z) in enumerate(PICK_EVENTS):
            t0 = ORIGIN + pd.Timedelta(hours=i)
            for _, s in st.iterrows():
                x = float(haversine_km(LAT0, LON0, s.lat, s.lon))
                for ph in phases:
                    tt, _ = first_arrival(model_from_frame(MODELS[model], ph), z, WATER_KM, [x])
                    t = t0 + pd.Timedelta(seconds=float(tt[0] + rng.normal(0, noise)))
                    rows.append(dict(event_id=eid, station=s.station, phase=ph,
                                     time=t.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), err=0.05))
        return pd.DataFrame(rows)

    def epicentres(self) -> pd.DataFrame:
        return pd.DataFrame([dict(event_id=e, lat=LAT0, lon=LON0, depth_km=z) for e, z in PICK_EVENTS])

    # ---- grids
    def model_grid(self, path: Path, kind: str = "oceanic") -> Path:
        """kind 'oceanic': start = true oceanic column, final perturbed and resolved.
        kind 'slow': start = slow column (no Moho); below 9 km final equals start and is unresolved."""
        import xarray as xr

        z = np.arange(0.0, 41.0, 1.0)
        lat = LAT0 + np.array([-0.5, 0.0, 0.5])
        lon = LON0 + np.array([-0.5, 0.0, 0.5, 1.0])
        base = TRUE_MODEL if kind == "oceanic" else SLOW_MODEL
        col = step_column(base, z)
        if kind == "oceanic":
            col = np.where(z >= 9.0, 8.0 + 0.005 * (z - 9.0), col)
        start = np.broadcast_to(col[:, None, None], (z.size, lat.size, lon.size)).copy()
        rock = (z >= WATER_KM)[:, None, None]
        if kind == "oceanic":
            final = np.where(rock, start + 0.05, start)
            res = np.full(start.shape, 0.8)
        else:
            shallow = ((z >= WATER_KM) & (z < 9.0))[:, None, None]
            final = np.where(shallow, start + 0.05, start)
            res = np.where((z < 9.0)[:, None, None], 0.8, 0.1) * np.ones_like(start)
        ds = xr.Dataset({"Vp": (("depth", "latitude", "longitude"), final),
                         "Vp_start": (("depth", "latitude", "longitude"), start),
                         "resolution_p": (("depth", "latitude", "longitude"), res)},
                        coords={"depth": z, "latitude": lat, "longitude": lon})
        ds.depth.attrs["units"] = "km"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(path)
        return path

    def surface_grid(self, path: Path, kind: str = "flat", units: str = "m") -> Path:
        """'flat': seafloor at -WATER_KM. 'slope': coarse 0.1 deg nodes, elevation (km) =
        -3 + 20 * (lon - LON0), i.e. 2 km per node in longitude."""
        import xarray as xr

        if kind == "flat":
            lat = LAT0 + np.arange(-1.0, 1.01, 0.25)
            lon = LON0 + np.arange(-1.0, 1.51, 0.25)
            el = np.full((lat.size, lon.size), -WATER_KM)
        else:
            lat = LAT0 + np.arange(-0.3, 0.31, 0.1)
            lon = LON0 + np.arange(-0.3, 0.31, 0.1)
            el = np.broadcast_to(-3.0 + 20.0 * (lon - LON0), (lat.size, lon.size)).copy()
        scale = 1000.0 if units == "m" else 1.0
        ds = xr.Dataset({"elevation": (("lat", "lon"), el * scale)}, coords={"lat": lat, "lon": lon})
        ds.elevation.attrs["units"] = units
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(path)
        return path

    # ---- catalogs
    def catalog(self, kind: str = "clean", n: int = 120, seed: int = 1) -> pd.DataFrame:
        """Canonical catalog. 'clean': consistent depths, no trend, near stations. 'planted': events
        above the seafloor, clamped depths, a depth trend with nearest-station distance."""
        rng = np.random.default_rng(seed)
        ids = [f"E{i:03d}" for i in range(n)]
        lat = LAT0 + rng.uniform(-0.4, 0.4, n)
        lon = LON0 + rng.uniform(-0.4, 0.4, n)
        if kind == "clean":
            depth = rng.uniform(8.0, 15.0, n)
            dmin = rng.uniform(0.5, 7.0, n)
        else:
            dmin = rng.uniform(5.0, 80.0, n)
            depth = 6.0 + 0.1 * dmin + rng.normal(0, 0.5, n)
        for i, (_, z) in enumerate(PICK_EVENTS):       # the events with picks
            lat[i], lon[i], depth[i], dmin[i] = LAT0, LON0, z, 5.0
        raw = depth.copy()
        cat = pd.DataFrame(dict(event_id=ids,
                                time=[(ORIGIN + pd.Timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M:%SZ")
                                      for i in range(n)],
                                lat=lat, lon=lon, depth_km=depth, depth_datum="sea_level", raw_depth_km=raw,
                                sig_z_km=1.0, tier=np.where(np.arange(n) % 2 == 0, "A", "B"), n_sta=8,
                                n_phase=12, gap_deg=120.0, dist_min_km=dmin, magnitude=2.0, mag_type="ml",
                                unit="plate_a"))
        if kind == "planted":
            above = np.arange(10, 16)                    # 2 km above the seafloor (in the water)
            cat.loc[above, "depth_km"] = 1.0
            cat.loc[above, "raw_depth_km"] = 1.0
            clamp = np.arange(20, 25)                    # raw above the seafloor, catalog clamped to it
            cat.loc[clamp, "raw_depth_km"] = 0.5
            cat.loc[clamp, "depth_km"] = WATER_KM
        return cat

    def independent(self, cat: pd.DataFrame, kind: str = "clean", seed: int = 2) -> pd.DataFrame:
        """Independent catalog: 'clean' offsets unimodal (~1 km); 'planted' offsets bimodal by
        nearest-station distance (near: ~0.5 km, beyond 30 km: ~8 km)."""
        rng = np.random.default_rng(seed)
        n = len(cat)
        if kind == "clean":
            off = 1.0 + rng.normal(0, 0.8, n)
        else:
            far = cat.dist_min_km.to_numpy() > 30.0
            off = np.where(far, 8.0 + rng.normal(0, 0.7, n), 0.5 + rng.normal(0, 0.5, n))
        return pd.DataFrame(dict(event_id=cat.event_id, lat=cat.lat, lon=cat.lon,
                                 depth_km=cat.depth_km.to_numpy() - off, depth_datum="sea_level"))

    # ---- run directory with manifest and region config
    def run_dir(self, kind: str = "clean") -> SimpleNamespace:
        """A relocation run: outputs/catalog.csv plus inputs (model grid, surface, independent
        catalog, picks, stations, two 1-D models), manifest.json with hashes, and a region config."""
        import yaml
        from seismo_agents._common import sha256

        root = self.tmp / f"runs_{kind}"
        rd = root / "toy" / "20261205-toy" / "relocation"
        (rd / "outputs").mkdir(parents=True, exist_ok=True)
        (rd / "inputs").mkdir(parents=True, exist_ok=True)
        cat = self.catalog("clean" if kind == "clean" else "planted")
        cat.to_csv(rd / "outputs" / "catalog.csv", index=False)
        self.independent(cat, kind).to_csv(rd / "inputs" / "independent.csv", index=False)
        self.model_grid(rd / "inputs" / "model.nc", "oceanic" if kind == "clean" else "slow")
        self.surface_grid(rd / "inputs" / "surface.nc", "flat")
        geometry = "dense" if kind == "clean" else "sparse"
        self.picks(geometry).to_csv(rd / "inputs" / "picks.csv", index=False)
        self.stations(geometry).to_csv(rd / "inputs" / "stations.csv", index=False)
        mpaths = self.write_models(("true", "alt"), rd / "inputs")
        pd.DataFrame({"depth_bins_km": ["<=15", "15-30", ">30"], "n": [1, 2, 3]}).to_csv(
            rd / "outputs" / "summary_table.csv", index=False)

        def entry(rel, role, **kw):
            return dict(path=rel, sha256=sha256(rd / rel), role=role, **kw)

        inputs = [entry("inputs/model.nc", "model"), entry("inputs/surface.nc", "surface"),
                  entry("inputs/independent.csv", "independent_catalog"), entry("inputs/picks.csv", "picks"),
                  entry("inputs/stations.csv", "stations"),
                  entry(f"inputs/{mpaths['true'].name}", "model_1d", name="true"),
                  entry(f"inputs/{mpaths['alt'].name}", "model_1d", name="alt")]
        outputs = [entry("outputs/catalog.csv", "catalog"), entry("outputs/summary_table.csv", "table")]
        manifest = {"schema": "seismo-agents/manifest/1", "region_id": "toy", "study_id": "20261205-toy",
                    "stage": "relocation", "agent": "relocation", "started_at": "2026-12-05T10:31:02-08:00",
                    "finished_at": "2026-12-05T10:40:00-08:00",
                    "code": {"repo": "toy", "commit": "abc1234", "dirty": False, "plugin_version": "0.1.0"},
                    "tools": [], "inputs": inputs, "outputs": outputs,
                    "params": {"locator": "toy-1d", "depth_transform": {"type": "none"}},
                    "supersedes": [], "notes": "synthetic test run"}
        if kind != "clean":
            manifest["params"]["clamp_depths_to_surface"] = True
        (rd / "manifest.json").write_text(json.dumps(manifest, indent=2))
        poly = [[LON0 - 2, LAT0 - 2], [LON0 + 2, LAT0 - 2], [LON0 + 2, LAT0 + 2], [LON0 - 2, LAT0 + 2]]
        cfg = {"schema": "seismo-agents/region/1", "region_id": "toy", "name": "Toy ocean",
               "signed_off": None,
               "bounds": {"lat_min": LAT0 - 2, "lat_max": LAT0 + 2, "lon_min": LON0 - 2, "lon_max": LON0 + 2},
               "projection": {"type": "latlon"}, "time_window": {"start": "2026-01-01", "end": "2026-12-31"},
               "runs_root": str(root),
               "catalogs": [{"id": "toy_primary", "path": str(rd / "outputs" / "catalog.csv"), "role": "primary",
                             "depth_datum": "sea_level", "licence": "CC0-1.0"}],
               "velocity": {"start_model": {"id": "toy_start", "path": str(rd / "inputs" / "model.nc"),
                                            "variable_map": {"Vp": "Vp_start"}},
                            "final_model": {"id": "toy_final", "path": str(rd / "inputs" / "model.nc")},
                            "variable_map": {"Vp": "Vp", "Vp_start": "Vp_start", "resolution_p": "resolution_p"},
                            "resolution_threshold": 0.5, "resolution_sense": "higher_is_better"},
               "tectonic_units": [{"id": "plate_a", "type": "oceanic_plate",
                                   "geometry": {"kind": "polygon", "coordinates": poly}}],
               "surfaces": {"topography": {"path": str(rd / "inputs" / "surface.nc"), "variable": "elevation",
                                           "units": "m", "positive": "up"}},
               "gates": {"approval_dir": str(self.tmp / "approvals"), "actions": ["merge", "publish"]},
               "x_checks": {"swap_test": {"zmin": 3.0, "zmax": 30.0, "dz": 0.25}}}
        cfg_path = self.tmp / f"toy_{kind}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        return SimpleNamespace(run_dir=rd, config_path=cfg_path, config=cfg, catalog=cat, manifest=manifest)


@pytest.fixture
def toy(tmp_path) -> Toy:
    return Toy(tmp_path)


@pytest.fixture
def cli():
    """Run `python -m seismo_agents.<module> ...`; return (exit code, parsed JSON stdout)."""
    def run(module: str, *args) -> tuple[int, dict]:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(LIB) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        p = subprocess.run([sys.executable, "-m", f"seismo_agents.{module}", *map(str, args)],
                           capture_output=True, text=True, env=env)
        try:
            payload = json.loads(p.stdout)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"stdout is not one JSON object: {p.stdout!r}\nstderr: {p.stderr}") from exc
        return p.returncode, payload
    return run
