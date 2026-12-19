#!/usr/bin/env python3
"""D-B224: positions of the Juan de Fuca Ridge, Endeavour, Sovanco, Explorer Ridge and Nootka boundaries on v4B epicentres.

Rules: /wd1/mdenolle_data/paper_plan/plate_boundaries_north_1218/RULES.md (written before any pick). Method of D-B116 /
D-B212 (1), imported unchanged from db212_plate_boundaries.py. Epicentres and days only. Output private (/wd1).
"""
import sys
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import db212_plate_boundaries as P
import db218_catalog_compare as K
C = P.C
OUT = "/wd1/mdenolle_data/paper_plan/plate_boundaries_north_1218/"
S = C.Section
SEC = {"JRS": C.SECTIONS["JRS"],
       "JRN": S("JRN", "Juan de Fuca Ridge, Axial to 47.5 N", "ridge", (-130.00, 45.95), (-128.90, 48.40), (-25, 25), "OSR", "crest"),
       "EN": S("EN", "Endeavour and West Valley", "ridge", (-129.30, 47.50), (-128.90, 48.45), (-25, 25), "OSR", "crest"),
       "SOV": S("SOV", "Sovanco transform", "transform", (-128.92, 48.86), (-130.50, 49.48), (-30, 20), "OTF", "mapridges"),
       "EXR": S("EXR", "Explorer Ridge", "ridge", (-130.60, 49.10), (-130.15, 50.30), (-25, 25), "OSR", "crest"),
       "NOO": S("NOO", "Nootka fault zone", "transform", (-128.87, 48.80), (-127.70, 49.12), (-30, 30), "HAST", "none")}
P80 = 22.0417


def refs():
    pts, _, _ = C.pb2002_points()
    r = {k: np.asarray(v) for k, v in pts.items()}
    r["HAST"] = C.densify([h["xy"] for h in C.hasterok() if h["plates"] == "Juan de Fuca-Explorer"][0])
    m = C.mapridges()
    r["axis"] = np.vstack([C.densify(g["xy"]) for g in m if g["type"] == "ridge"])
    r["tz"] = np.vstack([C.densify(g["xy"]) for g in m if g["name"] == "Sovanco"])
    return r


def catalogs():
    e = pd.read_parquet(P.V4B)
    e = e[e.is_earthquake_v4b][["time", "lat", "lon", "spatial_sigma_km"]].copy()
    e["t"] = pd.to_datetime(e.time, utc=True)
    v = C.load_v61()
    D = {"v4B p80": e[e.spatial_sigma_km <= P80], "v4B all": e, "v6.1 A-C": v[v.S2]}
    for n, f in (("ComCat", K.ld_anss), ("NRCan", K.ld_nrcan), ("Niksejel & Zhang 2026", K.ld_niksejel), ("Weekly 2013 (2003-2006)", K.ld_weekly), ("Krauss 2023 (2016 on)", K.ld_krauss)):
        d = f()
        d = d.rename(columns={c: "t" for c in d.columns if c in ("time", "t_utc")}) if "t" not in d else d
        D[n] = d
    out = {}
    for k, d in D.items():
        d = d[["t", "lat", "lon"]].dropna().copy()
        d = d[d.lat.between(44, 50.6) & d.lon.between(-131.6, -127)]
        d["day"] = pd.to_datetime(d.t, utc=True).dt.floor("D")
        out[k] = d
    return out


def one(a):
    code, name, d, R, binkm = a
    C.BIN = binkm
    sec = SEC[code]
    if code == "JRN":
        d = d[d.lat < 47.5]
    m, s, u = P.window(sec, d.lon.values, d.lat.values)
    d, s, u = d[m], s[m], u[m]
    if len(d) < 10:
        return dict(section=code, catalog=name, bin_km=binkm, events=len(d), bins=0), None
    rng = np.random.default_rng(20261218)
    pk = P.pick_set(sec, s, u, list(C.day_weights(d.day, rng, P.NB)))
    lat = sec.lonlat(sec.centres, 0 * sec.centres)[1]
    axial = (lat >= 45.75) & (lat <= 46.15)
    row = dict(section=code, name=sec.name, catalog=name, bin_km=binkm, events=len(d), bins=int(pk["keep"].sum()), bins_possible=len(sec.centres),
               bins_axial=int((pk["keep"] & axial).sum()))
    for rn, pts in (("pb2002", R[sec.pb_class]), ("axis", R["tz"] if code == "SOV" else R["axis"])):
        if code == "NOO" and rn == "axis":
            continue
        ps, pu = sec.su(pts[:, 0], pts[:, 1])
        ok = (ps >= 0) & (ps <= sec.length) & (np.abs(pu) < 60)
        o, bt, n = P.offset(sec, pk, ps[ok], pu[ok], ~axial)
        lo, hi = P.ci(bt)
        row.update({f"off_{rn}": o, f"off_{rn}_lo": lo, f"off_{rn}_hi": hi, f"n_{rn}": n})
        row[f"ref_{rn}"] = None
        pk["ref_" + rn] = P.ref_per_bin(sec, pk["pk"], ps[ok], pu[ok])
    row.pop("ref_pb2002", None); row.pop("ref_axis", None)
    lo_, la_ = sec.lonlat(sec.centres, np.nan_to_num(pk["pk"]))
    T = pd.DataFrame(dict(section=code, catalog=name, bin_km=binkm, s_km=sec.centres, lon=lo_, lat=la_, u_km=pk["pk"], sig_km=pk["sig_boot"], n=pk["n"],
                          used=pk["keep"], axial=axial, ref_pb2002=pk["ref_pb2002"], ref_axis=pk.get("ref_axis")))
    return row, T[T.n > 0]


if __name__ == "__main__":
    R, D = refs(), catalogs()
    jobs = [(c, n, d, R, b) for c in SEC for n, d in D.items() for b in (5.0, 10.0)]
    with ProcessPoolExecutor(24) as ex:
        res = list(ex.map(one, jobs))
    T = pd.DataFrame([r for r, _ in res])
    T.to_csv(OUT + "offsets_north.csv", index=False)
    pd.concat([t for _, t in res if t is not None]).to_csv(OUT + "picks_north.csv", index=False)
    pd.set_option("display.width", 250)
    print(T[T.events >= 10].round(2).drop(columns=["name"]).to_string())
