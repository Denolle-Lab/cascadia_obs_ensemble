"""Catalog v4B ingest (study 20261207-v4b-downstream, stage ingest): shared paths and readers.

Catalog v4B is I. McBrearty's second catalog (GENIE association + station terms + GraphDD relocation; unpublished,
private, rule D6). Nothing in this folder holds v4B data: every table goes to the private run directory RUN. Draft,
exploratory, v4B not gated (region config signed_off: null).

Read only: the v4B, v4 and v6.1 files, the region config, the v6.1 flag work files. Never moves, clamps or drops an
event (CONSTITUTION A1, A3): every script keeps the row index of the file as received.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]                                   # git worktree (code only)
DATA = Path("/home/mdenolle/cascadia_obs_ensemble/data")
RUN = Path(os.environ.get("V4B_INGEST_RUN",
                          "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream/ingest"))
WORK, CHECKS = RUN / "work", RUN / "checks"

V4B_EVENTS = DATA / "catalog_v4B/Cascadia_relocated_file_ver_2.csv"
V4B_PICKS = DATA / "catalog_v4B/Cascadia_picks_ver_2.csv"
V4_EVENTS = DATA / "catalog_v4/Cascadia_relocated_catalog_v4.csv"      # v4.1 event list (with the +1 day fix)
V4_PICKS = DATA / "catalog_v4/Cascadia_picks_catalog_v4.csv"
VER1_EVENTS = DATA / "Cascadia_relocated_file_ver_1.csv"                 # v4 as received (before the fix)
FIX_SCRIPT = Path("/home/mdenolle/cascadia_obs_ensemble/utils/fix_catalog_v4.py")
V61 = Path("/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv")
V61_MD5 = "1cd909b59cb8493bc823ad60a07fbcde"
V61_PICKS_TC = Path("/wd1/mdenolle_data/catalog_v6/v6.1/Cascadia_picks_catalog_v4.1tc.csv.gz")
STATIONS = Path("/wd1/mdenolle_data/picks_share/stations/stations_ver5_v6.csv")
NONQUAKE = WT / "data/tomo_v1/ref_models/comcat_nonquake_2010-2016.csv"   # the D-B071 matcher's file (b4_catalog.py)
ANSS = DATA / "magnitude_v4/anss_2010-16.csv"
REGION = Path("/home/mdenolle/wt_agents_v1/plugins/seismo-agents/regions/cascadia.yaml")
MSH_WORK = Path("/wd1/mdenolle_data/reloc_v61/flags/work")                # v6.1 D-B108 windows and signal stations
SURFACE_GRID = Path("/wd1/mdenolle_data/reloc_v5/topo/earth_relief_01m_g.nc")   # region config surfaces.topography
LABEL = "draft, exploratory, v4B not gated"


def md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def git_commit() -> dict:
    def g(*a):
        return subprocess.run(["git", "-C", str(WT), *a], capture_output=True, text=True).stdout.strip()
    return {"repo": str(WT), "branch": g("rev-parse", "--abbrev-ref", "HEAD"), "commit": g("rev-parse", "HEAD"),
            "dirty": bool(g("status", "--porcelain"))}


def read_genie(path) -> pd.DataFrame:
    """A GENIE/GraphDD event file (", " separated, 'nan' strings) with the original column names stripped."""
    d = pd.read_csv(path, skipinitialspace=True, na_values=["nan"])
    d.columns = [c.strip() for c in d.columns]
    return d


def read_picks(path, usecols=None) -> pd.DataFrame:
    p = pd.read_csv(path, skipinitialspace=True, na_values=["nan"], usecols=usecols, low_memory=False)
    p.columns = [c.strip() for c in p.columns]
    return p


def fix_module():
    """utils/fix_catalog_v4.py of the main tree, imported read-only: its SHIFT ids and plus_one_day (the documented
    fix, applied as is; never re-implemented)."""
    spec = importlib.util.spec_from_file_location("fix_catalog_v4", FIX_SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon2) - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=str))


class Counts:
    """Rows in and out of every step (counts.csv: step, n_in, n_out, n_flagged, note)."""

    def __init__(self, path):
        self.path = Path(path)
        self.rows = pd.read_csv(self.path).to_dict("records") if self.path.exists() else []

    def add(self, step, n_in, n_out, n_flagged="", note=""):
        self.rows = [r for r in self.rows if r["step"] != step]
        self.rows.append(dict(step=step, n_in=int(n_in), n_out=int(n_out), n_flagged=n_flagged, note=note))
        pd.DataFrame(self.rows).to_csv(self.path, index=False)
