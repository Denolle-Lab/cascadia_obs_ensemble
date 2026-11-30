"""Inputs of the Nature Geoscience figures, storyline Blanco: configuration, gate outputs (read only, with their git
status in the gate worktree), the label-free pre-registration tables, events, families, mechanisms and frames.

Nothing here computes a gate statistic. The test panels read the tables written by ngeo_blanco_test.py --real
(names in ngeo_blanco.yaml, gate_outputs); a missing table returns None and the panel draws a placeholder.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "11_paper_plan"))
from paper_v2.data import Cfg, load_config as _load_config  # noqa: E402,F401
import pbv2_common as C  # noqa: E402
import pb_common as P  # noqa: E402

ROOT = HERE.parents[2]
BL = C.SECTIONS["BL"]
MFZ = C.SECTIONS["MFZ"]
L_BL = 351.64                  # km, s of the Cleft corner on the v2 trace (RULES 4.1)
BUF = 2.5                      # zone buffer (RULES 4.4)
T_OBS = ("2012-09-01", "2015-10-01")
T_X9 = ("2012-09-01", "2013-11-01")


def load_config(path=None):
    return _load_config(path or HERE / "ngeo_blanco.yaml")


# ------------------------------------------------------------------ gate outputs
def gate_status(cfg, path):
    """'missing', 'uncommitted' (exists, not in git or modified in the gate worktree) or 'committed <hash>'."""
    p = Path(path)
    if not p.exists():
        return "missing"
    wt = Path(cfg["gate_worktree"])
    try:
        rel = p.resolve().relative_to(wt.resolve())
    except ValueError:
        return f"on disk (outside git), written {datetime.fromtimestamp(p.stat().st_mtime):%Y-%m-%d %H:%M}"
    r = subprocess.run(["git", "-C", str(wt), "status", "--porcelain", "--", str(rel)], capture_output=True, text=True)
    if r.stdout.strip():
        return f"uncommitted, written {datetime.fromtimestamp(p.stat().st_mtime):%Y-%m-%d %H:%M}"
    h = subprocess.run(["git", "-C", str(wt), "log", "-1", "--format=%h", "--", str(rel)], capture_output=True,
                       text=True).stdout.strip()
    return f"committed {h}" if h else "untracked"


def gate(cfg, key):
    """A gate output by its key in gate_outputs: DataFrame (csv), dict (json), NpzFile (npz) or None if missing."""
    p = Path(cfg["gate_outputs"][key])
    if not p.exists():
        return None
    if p.suffix == ".csv":
        return pd.read_csv(p)
    if p.suffix == ".json":
        return json.loads(p.read_text())
    if p.suffix == ".npz":
        return np.load(p)
    return p


def gate_path(cfg, key):
    return Path(cfg["gate_outputs"][key])


def coding_table(cfg):
    """Rows (basin, source, code, kind, val) of the class coding table (RULES.md section 4.2) at the rules commit,
    read from the gate worktree. kind: yes / no (counted source), listed (Journeau et al. 2026, listed, not counted).
    Every depression must have exactly three counted sources (Embley & Wilson 1992, Braunmiller & Nabelek 2008,
    Ren et al. 2023)."""
    rel = "data/paper_plan/ngeo_gates/blanco_bends/RULES.md"
    txt = subprocess.run(["git", "-C", str(cfg["gate_worktree"]), "show", f"{cfg['gate_rules_commit']}:{rel}"],
                         capture_output=True, text=True).stdout
    if not txt:
        txt = (Path(cfg["gate_small"]) / "RULES.md").read_text()
    sources = {"E&W 1992", "B&N 2008", "Ren 2023", "Journeau 2026"}
    rows = []
    for ln in txt.splitlines():
        p = [x.strip() for x in ln.split("|")]
        if len(p) >= 8 and p[1] in ("GD", "CAS", "SUR", "EBD", "WBD") and p[2] in sources:
            code = p[6]
            val = "yes" if code.upper().startswith("YES") else "no"
            kind = "listed" if "not counted" in code else val
            rows.append(dict(basin=p[1], source=p[2], code=code, kind=kind, val=val))
    ct = pd.DataFrame(rows)
    counted = ct[ct.kind != "listed"].groupby("basin").size()
    assert len(counted) == 5 and (counted == 3).all(), f"coding table: counted sources per basin {counted.to_dict()}"
    return ct


# ------------------------------------------------------------------ geometry (label free)
def extents(cfg):
    return pd.read_csv(cfg.path("basin_extents")).set_index("basin")


def zones_primary(cfg):
    """Primary zones (RULES 4.4): basin extent +- 2.5 km; GD, CAS, SUR releasing, EBD excluded, WBD non-releasing."""
    e = extents(cfg)
    lab = {"GD": "R", "CAS": "R", "SUR": "R", "EBD": "X", "WBD": "N"}
    return {k: (float(e.loc[k, "s_lo"]) - BUF, float(e.loc[k, "s_hi"]) + BUF, lab[k]) for k in e.index}


def class_maps(cfg):
    return pd.read_csv(cfg.path("class_maps"))


def trace_su(cfg, code="BL"):
    """The v2 trace of a transform in its frame: list of (section name, s, u) arrays, steps included."""
    ax = pd.read_csv(cfg.path("plate_axes"))
    sec = C.SECTIONS[code]
    out = []
    for name, g in ax[ax.section.str.startswith(code)].groupby("section", sort=False):
        s, u = sec.su(g.lon.values, g.lat.values)
        out.append((name, np.asarray(s), np.asarray(u)))
    return out


def trace_lonlat(cfg, code="BL"):
    ax = pd.read_csv(cfg.path("plate_axes"))
    g = ax[ax.section.str.startswith(code)]
    return np.vstack([P._densify(x[["lon", "lat"]].values) for _, x in g.groupby("section", sort=False)])


def breaks(cfg, code="BL"):
    b = pd.read_csv(cfg.path("breaks"))
    return b[(b.section == code) & (b.kind == "step-over")]


def strands(cfg):
    return pd.read_csv(cfg.path("strands"))


# ------------------------------------------------------------------ events and families
@lru_cache(maxsize=1)
def _events_geom(path):
    return pd.read_parquet(path)


def events_e0(cfg, primary=True):
    """E0 events (Q1 event set within 15 km of the v2 trace, 0 <= s <= L; RULES 5) with s, u, M, t; primary = the
    two OBS deployments, origin time in [2012-09-01, 2015-10-01) (RULES 5: 7,902 events). Label-free table of the
    pre-registration. Its obs_window column marks the X9 window only, so the window is applied here from T_OBS."""
    e = _events_geom(str(cfg.path("events_geom")))
    if not primary:
        return e
    t0, t1 = (pd.Timestamp(x, tz="UTC") for x in T_OBS)
    return e[(e.t >= t0) & (e.t < t1)]


@lru_cache(maxsize=1)
def _clusters(root, tag):
    root = Path(root)
    ez = pd.read_csv(root / f"events_zbz_{tag}.csv.gz",
                     usecols=["event_id", "region", "in_analysis", "M", "family_id", "family_type", "cls", "time",
                              "lat", "lon", "depth", "tier", "depth_good"])
    ez["time"] = pd.to_datetime(ez.time, utc=True, format="ISO8601")
    fam = pd.read_csv(root / f"families_zbz_{tag}.csv")
    for c in ("start", "end"):
        fam[c] = pd.to_datetime(fam[c], utc=True, format="ISO8601")
    return ez, fam


def clusters(cfg):
    return _clusters(str(cfg.path("clusters")), cfg.get("cluster_tag", "v61"))


EDGES = np.r_[np.arange(0, 350, 5.0), L_BL]


def events_labelled(cfg):
    """Primary events with their family (v6.1 clustering) and 5 km bin. The swarm count per bin must equal n_swarm of
    the gate table bins_primary.csv in every bin (asserted), so these labels are the ones the test used."""
    ev = events_e0(cfg, primary=True)
    ez, fam = clusters(cfg)
    m = ev.merge(ez[["event_id", "family_id", "family_type"]], left_on="ID", right_on="event_id", how="left")
    m["bin"] = np.clip(np.searchsorted(EDGES, m.s.values, side="right") - 1, 0, len(EDGES) - 2)
    m["swarm"] = m.family_type.eq("swarm")
    b = gate(cfg, "bins")
    if b is not None:
        n_sw = m[m.swarm].groupby("bin").size().reindex(b.bin, fill_value=0).to_numpy()
        n = m.groupby("bin").size().reindex(b.bin, fill_value=0).to_numpy()
        assert (n_sw == b.n_swarm.to_numpy()).all() and (n == b.n.to_numpy()).all(), "labels differ from the gate"
    return m


def swarm_families_per_bin(cfg):
    """Number of distinct swarm families with at least one primary event in each 5 km bin."""
    m = events_labelled(cfg)
    return m[m.swarm].groupby("bin").family_id.nunique().reindex(range(len(EDGES) - 1), fill_value=0)


def family_events(cfg, fid, sec=BL):
    ez, fam = clusters(cfg)
    e = ez[ez.family_id == int(fid)].sort_values("time").copy()
    e["s"], e["u"] = sec.su(e.lon.values, e.lat.values)
    return e, fam[fam.family_id == int(fid)].iloc[0]


def blanco_families(cfg):
    """Families of the Blanco clustering region with the median s, u of their members (BL frame)."""
    ez, fam = clusters(cfg)
    f = fam[fam.region == "BL"].copy()
    e = ez[ez.family_id.isin(f.family_id)].copy()
    e["s"], e["u"] = BL.su(e.lon.values, e.lat.values)
    g = e.groupby("family_id").agg(s_med=("s", "median"), u_med=("u", "median"), n_members=("s", "size"))
    return f.merge(g, on="family_id")


# ------------------------------------------------------------------ mechanisms
def comcat(cfg):
    m = pd.read_csv(cfg.path("focal"))
    m["time"] = pd.to_datetime(m.time, utc=True, format="ISO8601")
    return m


def frohlich(m):
    """Frohlich (1992) class from the moment tensor (as ngeo_blanco_prereg_inventory.py): plunges of P, B, T."""
    def axes(r):
        M = np.array([[r.mrr, r.mrt, r.mrp], [r.mrt, r.mtt, r.mtp], [r.mrp, r.mtp, r.mpp]], float)
        w, v = np.linalg.eigh(M)
        pl = lambda vec: np.degrees(np.arcsin(abs(vec[0]) / np.linalg.norm(vec)))  # noqa: E731
        return pl(v[:, 0]), pl(v[:, 1]), pl(v[:, 2])
    pp = np.array([axes(r) for r in m.itertuples()]) if len(m) else np.zeros((0, 3))
    m = m.copy()
    m["plP"], m["plB"], m["plT"] = pp[:, 0], pp[:, 1], pp[:, 2]
    m["frohlich"] = np.where(m.plP >= 60, "normal", np.where(m.plT >= 50, "thrust",
                                                             np.where(m.plB >= 60, "strike-slip", "oblique")))
    return m


def mechanisms(cfg, code="BL", dmax=25.0):
    """ComCat moment tensors within dmax km of the v2 trace of a transform, with s, u and the Frohlich class."""
    m = comcat(cfg)
    tr = trace_lonlat(cfg, code)
    m["d_tr"] = P.dist_to_trace(m.lon.values, m.lat.values, tr)
    sec = C.SECTIONS[code]
    m["s"], m["u"] = sec.su(m.lon.values, m.lat.values)
    smax = L_BL if code == "BL" else float(np.max(sec.su(tr[:, 0], tr[:, 1])[0]))
    m = m[(m.d_tr <= dmax) & (m.s >= -5) & (m.s <= smax + 5)]
    m = frohlich(m)
    comp = m[["mrr", "mtt", "mpp", "mrt", "mrp", "mtp"]].to_numpy()
    m0 = np.sqrt((comp[:, :3] ** 2).sum(1) / 2 + (comp[:, 3:] ** 2).sum(1))
    m["Mw"] = 2 / 3 * (np.log10(m0) - 9.1)
    return m


# ------------------------------------------------------------------ stations and Q1
def stations_near(cfg):
    s = pd.read_csv(cfg.path("stations_near"))
    for c in ("start", "end"):
        s[c] = pd.to_datetime(s[c], errors="coerce", utc=True)
    return s


def q1_segments(cfg):
    s = pd.read_csv(cfg.path("q1_segments"))
    return s[s.unit == "seg"].set_index("unit_id")


def q1_nulls(cfg):
    n = pd.read_csv(cfg.path("q1_nulls"))
    return n[n.unit == "seg"]


def seg_burst(cfg):
    m = pd.read_csv(cfg.path("seismicity_metrics")).set_index("seg")
    return m


def burstiness(t_days, nmin=20):
    """(sigma - mu) / (sigma + mu) of inter-event times (pb_seismicity.interevent_stats); NaN below nmin events."""
    t = np.sort(np.asarray(t_days, float))
    if len(t) < nmin:
        return np.nan
    dt = np.diff(t)
    mu, sd = dt.mean(), dt.std()
    return float((sd - mu) / (sd + mu))
