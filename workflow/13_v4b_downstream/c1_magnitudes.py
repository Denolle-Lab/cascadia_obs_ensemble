"""Characterization stage, step 1: magnitude cross-table v4B M against v6.1 M and ComCat (D-B041, EXP-144, EXP-029).

Study 20261207-v4b-downstream (plan EL-030). Label: exploratory (v4B), not gated. v4B is PRIVATE: outputs go to
characterize/compare/ on /wd1 only. No v4B number in this file.

v4B M is used only for v4B; this table states how its scale relates to v6.1 M (Route A ML, Mw above 4.5) and to
ComCat, on the same detections (v4B paired to v6.1 by raw_ID through the bundle ID; ComCat matched to the v6.1 event
of the detection within 3 s and 20 km of the v6.1 origin, as the v6.x matcher does, nearest in time).

Writes compare/:
  mag_v4B_vs_v61_by_bin.csv       unit (box | seg), unit_id, recording class, 0.5-unit bin of v6.1 M: n, median and
                                  quartiles of v4B M - v6.1 M
  mag_v4B_vs_comcat_by_bin.csv    the same against ComCat magnitudes by ComCat type (ml, md, mw*) and tensor Mw
  mag_scale_slope_by_unit.csv     per unit: slope of v4B M on v6.1 M from bin medians (forward) and of v6.1 M on v4B
                                  M (reverse); the b ratio b_v4B / b_v61 a pure scale change would give lies between
                                  s_rev and 1 / s_fwd
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "06_analysis"))
from v4_clusters_zbz import REGIONS  # noqa: E402

STUDY = Path("/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261207-v4b-downstream")
C = STUDY / "characterize"
BUNDLE = C / "inputs/v4B_bundle_main.csv"
PICKS = Path("/home/mdenolle/cascadia_obs_ensemble/data/catalog_v4B/Cascadia_picks_ver_2.csv")
STA = STUDY / "ingest/checks/station_inventory.csv"
V61 = Path("/wd1/mdenolle_data/catalog_v6/v6.1/cascadia_catalog_v6.1.csv")
ANSS = Path("/home/mdenolle/cascadia_obs_ensemble/data/magnitude_v4/anss_2010-16.csv")
MT = Path("/wd1/mdenolle_data/magnitude_converged/v6.1/comcat_mt_matched_v61.csv")
SEGS = ["BL", "GR", "GP", "MFZ", "MTJ", "GS", "AX", "JR", "EXP", "MSH"]
LABEL = "exploratory (v4B), not gated"


def box_of(lon, lat):
    reg = np.full(len(lon), "ON", dtype=object)
    for key, _, (a, b, c, d) in REGIONS[::-1]:
        s = (lon >= a) & (lon <= b) & (lat >= c) & (lat <= d)
        reg[np.asarray(s)] = key
    return reg


def recording_class(ids_v4b: np.ndarray) -> pd.Series:
    p = pd.read_csv(PICKS, usecols=[0, 4], skipinitialspace=True)
    p.columns = ["event_ID", "station"]
    p["station"] = p.station.str.strip()
    s = pd.read_csv(STA, usecols=["station", "seafloor"]).drop_duplicates("station")
    sf = s.set_index("station").seafloor.astype(str).str.lower().eq("true")
    p["obs"] = p.station.map(sf)
    if p.obs.isna().any():
        raise SystemExit(f"{int(p.obs.isna().sum())} picks at stations missing from the inventory")
    g = p.groupby("event_ID").obs.agg(["sum", "size"])
    cls = np.where(g["sum"] == g["size"], "OBS only", np.where(g["sum"] == 0, "land only", "OBS and land"))
    return pd.Series(cls, index=g.index).reindex(ids_v4b)


def binned(df, d_col, unit_cols, ref_col, ref_label):
    rows = []
    df = df[np.isfinite(df[d_col]) & np.isfinite(df[ref_col])].copy()
    df["bin_lo"] = np.floor(df[ref_col] / 0.5) * 0.5
    for keys, g in df.groupby(unit_cols + ["bin_lo"], dropna=False):
        q = g[d_col].quantile([0.25, 0.5, 0.75]).values
        rows.append(dict(zip(unit_cols + ["bin_lo"], keys if isinstance(keys, tuple) else (keys,)),
                         bin=f"[{keys[-1]:.1f}, {keys[-1] + 0.5:.1f})", reference=ref_label, n=len(g),
                         median_diff=q[1], q25=q[0], q75=q[2]))
    return pd.DataFrame(rows)


def slope_bins(x, y, nmin=20):
    """Least-squares slope through the medians of y in 0.2-unit bins of x (bins with >= nmin events)."""
    b = np.floor(x / 0.2)
    t = pd.DataFrame({"b": b, "x": x, "y": y}).groupby("b").agg(n=("y", "size"), x=("x", "median"), y=("y", "median"))
    t = t[t.n >= nmin]
    if len(t) < 4:
        return np.nan, len(t)
    return float(np.polyfit(t.x, t.y, 1)[0]), len(t)


def comcat_matches():
    """ComCat magnitudes matched to v6.1 events: ANSS within 3 s and 20 km (nearest in time; a v6.1 event
    matched twice is dropped), plus ComCat tensor Mw from the v6.1 MT match table. Columns ID, comcat_mag,
    comcat_class."""
    v = pd.read_csv(V61, usecols=["ID", "time", "lat", "lon"], low_memory=False).dropna(subset=["lat"])
    v["t"] = pd.to_datetime(v.time, utc=True, format="ISO8601").astype("int64") / 1e9
    a = pd.read_csv(ANSS, usecols=["time", "latitude", "longitude", "mag", "magType", "type"])
    a = a[a.type.eq("earthquake") & a.mag.notna()].copy()
    a["t"] = pd.to_datetime(a.time, utc=True, format="ISO8601").astype("int64") / 1e9
    v = v.sort_values("t").reset_index(drop=True)
    tv, lov, lav, idv = v.t.values, v.lon.values, v.lat.values, v.ID.values
    ta, loa, laa = a.t.values, a.longitude.values, a.latitude.values
    i0s, i1s = np.searchsorted(tv, ta - 3.0), np.searchsorted(tv, ta + 3.0)
    rows = []
    for k in np.nonzero(i1s > i0s)[0]:
        sl = slice(i0s[k], i1s[k])
        dk = np.hypot((lov[sl] - loa[k]) * 111.195 * np.cos(np.radians(laa[k])), (lav[sl] - laa[k]) * 111.195)
        ok = dk <= 20.0
        if not ok.any():
            continue
        jj = np.nonzero(ok)[0][np.argmin(np.abs(tv[sl][ok] - ta[k]))]
        rows.append(dict(ID=int(idv[sl][jj]), comcat_mag=a.mag.values[k], comcat_type=str(a.magType.values[k]).lower()))
    # a v6.1 event matched by two ComCat events is ambiguous: dropped from the table (counted in checks)
    m = pd.DataFrame(rows).drop_duplicates("ID", keep=False)
    m["comcat_class"] = np.where(m.comcat_type.str.startswith("mw"), "ComCat Mw",
                                 np.where(m.comcat_type.eq("ml"), "ComCat ML",
                                          np.where(m.comcat_type.eq("md"), "ComCat Md", "ComCat other")))
    mt = pd.read_csv(MT, usecols=["event_id", "Mw_mt"]).rename(columns={"event_id": "ID", "Mw_mt": "comcat_mag"})
    mt["comcat_class"] = "ComCat tensor Mw"
    cc = pd.concat([m[["ID", "comcat_mag", "comcat_class"]], mt], ignore_index=True)
    return cc


def main():
    b = pd.read_csv(BUNDLE, usecols=["ID", "v4B_event_id", "lat", "lon", "M", "M_v61", "M_type_v61", "seg", "source",
                                     "event_flag", "offshore"], low_memory=False)
    b["box"] = box_of(b.lon.values, b.lat.values)
    b["rec_class"] = recording_class(b.v4B_event_id.values).values
    b = b[b.event_flag.fillna("").eq("") & b.source.eq("shared")].copy()
    b["dM"] = b.M - b.M_v61
    out = []
    for unit, col in [("box", "box"), ("seg", "seg")]:
        x = b.copy()
        if unit == "seg":
            x = x[x.seg.isin(SEGS)]
        x["unit"], x["unit_id"] = unit, x[col]
        for rc in ["all", "OBS only", "OBS and land", "land only"]:
            y = x if rc == "all" else x[x.rec_class.eq(rc)]
            t = binned(y.assign(rec=rc), "dM", ["unit", "unit_id", "rec"], "M_v61", "v6.1 M (Route A ML; Mw >= 4.5)")
            out.append(t)
    T = pd.concat(out, ignore_index=True)
    T.insert(0, "label", LABEL)
    T.to_csv(C / "compare/mag_v4B_vs_v61_by_bin.csv", index=False, float_format="%.3f")
    cc = comcat_matches()
    j = b.merge(cc, on="ID")
    j["dM_v4B"] = j.M - j.comcat_mag
    j["dM_v61"] = j.M_v61 - j.comcat_mag
    out = []
    for unit, col in [("box", "box"), ("seg", "seg"), ("all", None)]:
        x = j.copy()
        if unit == "seg":
            x = x[x.seg.isin(SEGS)]
        x["unit"], x["unit_id"] = unit, (x[col] if col else "all")
        for rc in ["all", "OBS only", "with land picks"]:
            y = x if rc == "all" else (x[x.rec_class.eq("OBS only")] if rc == "OBS only" else x[x.rec_class.ne("OBS only")])
            for cat, dcol in [("v4B", "dM_v4B"), ("v6.1", "dM_v61")]:
                t = binned(y.assign(rec=rc), dcol, ["unit", "unit_id", "rec", "comcat_class"], "comcat_mag",
                           "ComCat magnitude of the matched event")
                t.insert(0, "catalog", cat)
                out.append(t)
    T2 = pd.concat(out, ignore_index=True)
    T2.insert(0, "label", LABEL)
    T2.to_csv(C / "compare/mag_v4B_vs_comcat_by_bin.csv", index=False, float_format="%.3f")
    # ---- slopes per unit (events with both magnitudes; v6.1 M >= 1.0 to stay above the low tails)
    rows = []
    for unit, col in [("box", "box"), ("seg", "seg"), ("all", None)]:
        groups = [("all", b)] if col is None else list(b.groupby(col))
        for u, g in groups:
            if unit == "seg" and u not in SEGS:
                continue
            g = g[np.isfinite(g.M) & np.isfinite(g.M_v61)]
            sf, nf = slope_bins(g.M_v61.values, g.M.values)
            sr, nr = slope_bins(g.M.values, g.M_v61.values)
            rows.append(dict(label=LABEL, unit=unit, unit_id=u, n=len(g), median_dM=float(np.median(g.M - g.M_v61))
                             if len(g) else np.nan, slope_fwd_v4B_on_v61=sf, nbins_fwd=nf,
                             slope_rev_v61_on_v4B=sr, nbins_rev=nr,
                             b_ratio_scale_lo=min(sr, 1 / sf) if np.isfinite(sf) and np.isfinite(sr) else np.nan,
                             b_ratio_scale_hi=max(sr, 1 / sf) if np.isfinite(sf) and np.isfinite(sr) else np.nan))
    pd.DataFrame(rows).to_csv(C / "compare/mag_scale_slope_by_unit.csv", index=False, float_format="%.3f")
    j[["ID", "comcat_class"]].value_counts("comcat_class").to_csv(C / "checks/comcat_matches_by_class.csv")
    print("done", len(b), len(j))


if __name__ == "__main__":
    main()
