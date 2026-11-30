#!/usr/bin/env python3
"""Gate test "Gorda depths": secondary and tertiary sources (RULES section 12).

- ComCat moment-tensor products (refetch, every source), depth-grid steps, ours - MT and Niksejel - MT paired offsets,
  the MT weakening rule, share of centroids below their 800 C isotherms.
- Gong & Lee (2025): pair counts and the (b)-type run if computable.
- Liu et al. (2026) S1/S2/S3: D90 of their MFZ events against the same isotherms (distributional only).

  python ngeo_gorda_mt.py [--fetch]
Writes (git) mt_offsets.csv, mt_steps.csv, secondary.csv; (big) mt_pairs.csv.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import ngeo_gorda_common as C
import ngeo_gorda_iso as I

Q = C.Q
MTDIR = C.EXT / "ngeo_comcat_mt_gorda"
BOXQ = "minlatitude=40&maxlatitude=43.2&minlongitude=-128&maxlongitude=-124.3"
LISTURL = ("https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&starttime=2010-01-01&endtime=2017-01-01&"
           f"{BOXQ}&minmagnitude=2.5&producttype=moment-tensor")
PHASE18 = Path("/home/mdenolle/wt_figs2/data/focal/comcat_mt.csv")


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def provenance(name, url, path, note):
    line = (f'{name},USGS ComCat FDSN event web service (live catalog),,"{url}",public domain (USGS),'
            f'"{pd.Timestamp.now(tz="US/Pacific").strftime("%Y-%m-%d %H:%M %Z")} (agent session)",{path},{md5(path)},'
            f'"{note} [job: ngeo gate Gorda depths, science/ngeo-gorda-depths]"')
    subprocess.run(["/usr/bin/bash", "-c", f"( flock 9; cat >> {C.EXT}/PROVENANCE.csv ) 9>{C.EXT}/PROVENANCE.lock"],
                   input=line + "\n", text=True, check=True)


def get(url, out):
    """Plain HTTPS GET with urllib (the pixi LD_LIBRARY_PATH breaks the system curl)."""
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib (research client)"})
    with urllib.request.urlopen(req, timeout=120) as r:
        Path(out).write_bytes(r.read())


def fetch():
    MTDIR.mkdir(parents=True, exist_ok=True)
    lst = MTDIR / "mt_event_list_2010-2016.geojson"
    get(LISTURL, lst)
    provenance("ngeo_comcat_mt_gorda", LISTURL, lst, "event list with moment-tensor products, box 40-43.2 N "
               "128-124.3 W, 2010-2016, M>=2.5")
    ev = json.loads(lst.read_text())["features"]
    rows = []
    for f in ev:
        eid = f["id"]
        url = f["properties"]["detail"]
        out = MTDIR / f"detail_{eid}.geojson"
        if not out.exists():
            get(url, out)
            time.sleep(0.3)
        d = json.loads(out.read_text())
        pr = d["properties"]
        g = d["geometry"]["coordinates"]
        for k, p in enumerate(d["properties"]["products"].get("moment-tensor", [])):
            pp = p.get("properties", {})
            rows.append(dict(event_id=eid, time=pd.to_datetime(pr["time"], unit="ms", utc=True).isoformat(),
                             ev_lon=g[0], ev_lat=g[1], ev_mag=pr.get("mag"), ev_magtype=pr.get("magType"),
                             product_source=p.get("source"), product_code=p.get("code"),
                             preferred_weight=p.get("preferredWeight"), update_time=p.get("updateTime"),
                             order=k, method=pp.get("derived-magnitude-type") or pp.get("beachball-type"),
                             beachball_source=pp.get("beachball-source") or pp.get("eventsource"),
                             derived_depth=float(pp["derived-depth"]) if pp.get("derived-depth") else np.nan,
                             derived_mag=float(pp["derived-magnitude"]) if pp.get("derived-magnitude") else np.nan,
                             derived_lat=float(pp["derived-latitude"]) if pp.get("derived-latitude") else np.nan,
                             derived_lon=float(pp["derived-longitude"]) if pp.get("derived-longitude") else np.nan))
    T = pd.DataFrame(rows)
    T.to_csv(MTDIR / "mt_products.csv", index=False)
    # one provenance row for the set of detail files (md5 of the combined table)
    provenance("ngeo_comcat_mt_gorda", "https://earthquake.usgs.gov/fdsnws/event/1/query?eventid=<id>&format=geojson",
               MTDIR / "mt_products.csv", f"moment-tensor products of {len(ev)} events (detail_<id>.geojson files; "
               "table mt_products.csv built from them)")
    return T


def phase18_match(a_t, a_lat, a_lon, b_t, b_lat, b_lon):
    """|dt| < 5 s, < 50 km, minimise |dt|/5 + km/20, greedy one-to-one."""
    p = C.candidates(a_t, a_lat, a_lon, b_t, b_lat, b_lon, 5.0, 50.0)
    p = p[(p.dt.abs() < 5.0) & (p.dx < 50.0)].copy()
    p["cost"] = p.dt.abs() / 5.0 + p.dx / 20.0
    return C.greedy(p, "cost")


def steps(T):
    """Depth-grid step per source: most common difference between consecutive distinct depths (2010-2016 products
    of the box + every preferred tensor of the phase18 file, all years)."""
    ph = pd.read_csv(PHASE18, usecols=["mt_source", "mt_depth"]).rename(columns={"mt_source": "src",
                                                                                 "mt_depth": "z"})
    a = pd.concat([T[["product_source", "derived_depth"]].rename(columns={"product_source": "src",
                                                                           "derived_depth": "z"}), ph])
    a["src"] = a.src.astype(str).str.lower()
    out = []
    for s, g in a.groupby("src"):
        u = np.unique(np.round(g.z.dropna().values, 3))
        d = np.round(np.diff(u), 3)
        d = d[d > 0]
        step = float(pd.Series(d).mode().iloc[0]) if len(d) else np.nan
        out.append(dict(source=s, n_depths=int(g.z.notna().sum()), n_distinct=len(u), step_km=step))
    return pd.DataFrame(out)


def boot(d, step, seed, K=C.K):
    rng = np.random.default_rng(seed)
    n = len(d)
    out = np.empty(K)
    for k in range(K):
        i = rng.integers(0, n, n)
        out[k] = np.median(d[i] + rng.uniform(-0.5, 0.5, n) * step[i])
    return out


def main(do_fetch=False):
    T = fetch() if do_fetch or not (MTDIR / "mt_products.csv").exists() else pd.read_csv(MTDIR / "mt_products.csv")
    T["product_source"] = T.product_source.astype(str).str.lower()
    ST = steps(T)
    ST.to_csv(C.OUT / "mt_steps.csv", index=False)
    stepd = dict(zip(ST.source, ST.step_km))
    # preferred product per event: highest preferredWeight, then most recent update
    pref = T.sort_values(["event_id", "preferred_weight", "update_time"], ascending=[True, False, False]) \
        .groupby("event_id").head(1).reset_index(drop=True)
    pref["te"] = C.ts(pref.time.str.replace("+00:00", "", regex=False))
    # Mw of the preferred tensor; where the product carries no derived magnitude, the ComCat event magnitude
    # (code fix 2026-11-30 07:2x PST, RULES section 14: such tensors were dropped by the Mw < 5.5 cut)
    pref["mw"] = pref.derived_mag.where(pref.derived_mag.notna(), pref.ev_mag)
    pref["seg"] = C.segments_epicentre(pref.ev_lon.values, pref.ev_lat.values)[0]
    pref["srf"] = C.surface_km(pref.ev_lon.values, pref.ev_lat.values)
    pref["step"] = pref.product_source.map(stepd).fillna(1.0)
    c, _ = C.ours()
    n = C.niksejel()
    rows, prs = [], []
    # ---------------- ours - MT
    m = phase18_match(pref.te.values, pref.ev_lat.values, pref.ev_lon.values, c.te.values, c.lat.values, c.lon.values)
    a = pref.iloc[m.ia.values].reset_index(drop=True)
    b = c.iloc[m.ib.values].reset_index(drop=True)
    P = pd.DataFrame({"event_id": a.event_id, "source": a.product_source, "method": a.method, "mw": a.mw,
                      "z_mt": a.derived_depth, "step": a.step, "srf_ours": b.surface_km.values, "ID": b.ID.values,
                      "seg": b.seg.values, "tier": b.tier.values, "z_ours": b.depth.values,
                      "abc": b.ID.isin(set(Q.select(c, ("A", "B", "C"), None).ID)).values,
                      "dt": m.dt.values, "dx": m.dx.values, "te": a.te.values})
    P["kind"] = "ours-MT"
    prs.append(P)
    for mwmax in (5.5, 5.0):
        for sub, mk in (("any located", np.ones(len(P), bool)), ("abc", P.abc.values)):
            for grp, segs in (("GP", ["GP"]), ("MFZ", ["MFZ"]), ("GP+MFZ", ["GP", "MFZ"])):
                x = P[mk & P.seg.isin(segs) & (P.mw < mwmax)]
                for rd in ("bsl", "bsf"):
                    zmt = x.z_mt.values if rd == "bsl" else x.z_mt.values - x.srf_ours.values
                    d = x.z_ours.values - zmt
                    r = dict(comparison="ours - MT", subset=sub, group=grp, mw_max=mwmax, mt_reading=rd, n=len(x))
                    if len(x):
                        bs = boot(d, x.step.values, C.SEED["mt"])
                        r.update(median=float(np.median(d)), lo95=float(np.percentile(bs, 2.5)),
                                 hi95=float(np.percentile(bs, 97.5)))
                    rows.append(r)
    # ---------------- Niksejel - MT (weakening rule), pooled over the box
    inb = (n.lat >= 40) & (n.lat <= 43.2) & (n.lon >= -128) & (n.lon <= -124.3)
    nb = n[inb].reset_index(drop=True)
    m2 = phase18_match(pref.te.values, pref.ev_lat.values, pref.ev_lon.values, nb.te.values, nb.lat.values,
                       nb.lon.values)
    a = pref.iloc[m2.ia.values].reset_index(drop=True)
    b = nb.iloc[m2.ib.values].reset_index(drop=True)
    N2 = pd.DataFrame({"event_id": a.event_id, "source": a.product_source, "method": a.method, "mw": a.mw,
                       "z_mt": a.derived_depth, "step": a.step, "z_n": b.depth.values, "mag_n": b.mag.values,
                       "seg_mt": a.seg.values, "srf_n": C.surface_km(b.lon.values, b.lat.values), "dt": m2.dt.values,
                       "dx": m2.dx.values, "te": a.te.values})
    N2["kind"] = "Niksejel-MT"
    prs.append(N2)
    weak = {}
    for mwmax in (5.5, 5.0):
        x = N2[N2.mw < mwmax]
        for rd in ("R1", "R2"):
            zn = x.z_n.values if rd == "R1" else x.z_n.values - x.srf_n.values
            d = zn - x.z_mt.values
            r = dict(comparison="Niksejel - MT", subset="box, all segments", group="pooled", mw_max=mwmax,
                     mt_reading="bsl", n_reading=rd, n=len(x))
            if len(x):
                bs = boot(d, x.step.values, C.SEED["mt"])
                r.update(median=float(np.median(d)), lo95=float(np.percentile(bs, 2.5)),
                         hi95=float(np.percentile(bs, 97.5)))
                if mwmax == 5.5 and rd == "R1":
                    weak = dict(n=len(x), median=r["median"], q2_5=r["lo95"],
                                downgrade=bool(len(x) >= 5 and r["median"] > 3.0 and r["lo95"] > 0))
            rows.append(r)
    rows.append(dict(comparison="MT weakening rule (RULES 12)", subset=json.dumps(weak)))
    # ---------------- share of centroids below their 800 C isotherms (own epicentre, 2010-2016, GP/MFZ)
    I.setup()
    I.set_ndraw(C.K)
    x = pref[pref.seg.isin(C.SEGS)].reset_index(drop=True)
    E = pd.DataFrame({"ID": -(np.arange(len(x)) + 1), "lon": x.ev_lon, "lat": x.ev_lat, "depth": x.derived_depth,
                      "sig_z": 0.0, "surface_km": x.srf, "seg": x.seg,
                      "d_otf": C.segments_epicentre(x.ev_lon.values, x.ev_lat.values)[1], "dist_min": np.nan,
                      "in_tomo": False})
    Ep = I.q2a.predictors(E)
    for s in C.SEGS:
        e = Ep[Ep.seg.eq(s)]
        for k in ("HSC_800", "GDH1_800"):
            for rd in ("bsl", "bsf"):
                z = e.depth.values if rd == "bsl" else e.depth.values - e.surface_km.values
                v = z - e[f"{k}_seg"].values
                rows.append(dict(comparison=f"MT centroid - {k} (own epicentre)", group=s, mt_reading=rd,
                                 n=len(e), share_below_3km=float(np.mean(v > 3.0)) if len(e) else np.nan,
                                 median=float(np.median(v)) if len(e) else np.nan))
    pd.DataFrame(rows).to_csv(C.OUT / "mt_offsets.csv", index=False, float_format="%.4g")
    pd.concat(prs, ignore_index=True).to_csv(C.BIG / "mt_pairs.csv", index=False)
    secondary(c)
    print(pd.DataFrame(rows).to_string())


def secondary(c):
    """Gong & Lee pairs and (b)-type run if computable; Liu S1/S2/S3 MFZ D90 against the isotherms."""
    I.setup()
    I.set_ndraw(C.K)
    out = []
    g = pd.read_csv(C.GONG)
    g["te"] = C.ts(g.Time)
    m = C.match(c.te.values, c.lat.values, c.lon.values, g.te.values, g.Lat.values, g.Lon.values, *C.TOL)
    a = c.iloc[m.ia.values]
    ok = a.is_eq.values & ~a.review_P1.values & (a.te.values >= C.W0s) & (a.te.values < C.W1s + 86400)
    for s in C.SEGS:
        k = ok & (a.seg.values == s)
        out.append(dict(source="Gong & Lee 2025", item=f"P_all pairs {s}", value=int(k.sum())))
    k = ok & np.isin(a.seg.values, C.SEGS)
    if k.any():
        rows_c = a[k]
        zg = g.Depth.values[m.ib.values[k]]
        for R in ("R1", "R2"):
            zr = zg if R == "R1" else zg - rows_c.surface_km.values
            Eb = I.ref_table(rows_c, zr, 0.0)
            run = I.run("ngeo_ref", Eb, 2026113201)
            for s in C.SEGS:
                cat, sub, stt, near = I.category(run, s)
                nu, ne = I.size(run, s)
                out.append(dict(source="Gong & Lee 2025", item=f"(b)-type run {s} {R}", value=cat, n_units=nu,
                                n_events=ne, HSC_800_med=stt["HSC_800"]["med"], GDH1_800_med=stt["GDH1_800"]["med"],
                                HSC_800_P_far_plus=stt["HSC_800"]["P_far_plus"]))
        d = rows_c.depth.values - zg
        for s in C.SEGS:
            ks = rows_c.seg.values == s
            if ks.any():
                out.append(dict(source="Gong & Lee 2025", item=f"median(ours - Gong) {s} R1 (km)",
                                value=float(np.median(d[ks])), n_events=int(ks.sum())))
    st = C.stations()
    for f in sorted(C.LIU.glob("Dataset_S*.dat")):
        if f.name == "Dataset_S3.dat":
            d = pd.read_csv(f, sep="\t")
            d = pd.DataFrame({"time": d.Time, "lat": d.LAT, "lon": d.LON, "depth": d.DEP, "mag": d.MAG})
        else:
            d = pd.read_csv(f, sep=r"\s+", skiprows=1, header=None, names=["time", "lat", "lon", "depth", "mag"])
        d["te"] = C.ts(d.time.str.replace("Z", "", regex=False))
        d["nid"] = -(np.arange(len(d)) + 1)
        d["seg"] = C.segments_epicentre(d.lon.values, d.lat.values)[0]
        d = d[d.seg.isin(C.SEGS)].reset_index(drop=True)
        d["srf"] = C.surface_km(d.lon.values, d.lat.values)
        for R in ("R1", "R2"):
            z = d.depth.values if R == "R1" else d.depth.values - d.srf.values
            E = I.pseudo_catalog(d, z, np.full(len(d), np.nan))
            run = I.run("main", E, 2026113200)
            for s in C.SEGS:
                cat, sub, stt, near = I.category(run, s)
                nu, ne = I.size(run, s)
                out.append(dict(source=f"Liu et al. 2026 {f.stem}", item=f"{s} {R}", value=cat, n_units=nu,
                                n_events=ne, HSC_800_med=stt["HSC_800"]["med"], GDH1_800_med=stt["GDH1_800"]["med"],
                                HSC_800_P_far_plus=stt["HSC_800"]["P_far_plus"]))
    pd.DataFrame(out).to_csv(C.OUT / "secondary.csv", index=False, float_format="%.4g")
    print(pd.DataFrame(out).to_string())


if __name__ == "__main__":
    main("--fetch" in sys.argv)
