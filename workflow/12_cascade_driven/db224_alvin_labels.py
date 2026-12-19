#!/usr/bin/env python3
"""D-B224: the paper's cluster labels on the v4B earthquakes at the landward end of the Alvin Canyon and Daisy Bank faults.

Rules: /wd1/mdenolle_data/paper_plan/alvin_canyon_1218/RULES.md. Labels with min_labels.label (nearest neighbour, link cut
max(10 km, rupture length), rules 1 and 2) on all earthquakes of 43.6-45.3 N, 125.4-123.5 W, all magnitudes and M >= 1.5. Map view and
time only. Output private (/wd1)."""
import sys
sys.argv = sys.argv[:1]
import json
import numpy as np, pandas as pd
import s1_cluster as SC, min_labels as ML, s1_common as C1
import db212_plate_boundaries as P
import db218_catalog_compare as K
R = "/wd1/mdenolle_data/paper_plan/alvin_canyon_1218/"
ZS, ZN, RAD = (-124.436, 44.367), (-124.292, 44.582), 12.0
G = json.load(open("/wd1/mdenolle_data/paper_plan/alvin_canyon/alvin_geometry_frozen.json"))


def dist(lon, lat, z):
    return np.hypot((np.asarray(lon) - z[0]) * 111.2 * np.cos(np.radians(44.45)), (np.asarray(lat) - z[1]) * 111.2)


def zone(d):
    return np.where(dist(d.lon, d.lat, ZS) <= RAD, "S", np.where(dist(d.lon, d.lat, ZN) <= RAD, "N", "other"))


def events():
    e = pd.read_parquet(P.V4B)
    e = e[e.is_earthquake_v4b & e.lat.between(43.6, 45.3) & e.lon.between(-125.4, -123.5)].copy()
    e = e[~e.event_id.isin(pd.read_csv("/wd1/mdenolle_data/paper_plan/airgun_1218/airgun_flags_v4B.csv").event_id)]      # RULES deviation 1
    e["t"] = pd.to_datetime(e.time, utc=True)
    mc = [c for c in e.columns if "mag" in c.lower() or c in ("M", "ML")]
    return e.sort_values("t").reset_index(drop=True), mc


if __name__ == "__main__":
    e, mc = events()
    print("events", len(e), "magnitude columns", mc)
    e["M"] = e[sys.modules["__main__"].__dict__.get("MC", mc[0])]
    out = []
    for floor in (None, 1.5):
        q = e[e.M.notna() & ((e.M >= floor) if floor is not None else True)].copy().reset_index(drop=True)
        q["zone"] = zone(q)
        t = (q.t - pd.Timestamp("2010-01-01", tz="UTC")).dt.total_seconds().values / 86400
        x, y = C1.project(q.lon.values, q.lat.values, -124.4, 44.45)
        par, le = ML.nnd(t, x, y, q.M.values)
        thr = SC.gmm_threshold(le)
        print(f"\n=== M floor {floor}: {len(q)} events, threshold {thr:.2f}; zones {q.zone.value_counts().to_dict()}")
        for rule in (1, 2):
            cid, ct, role, rows, _, _ = ML.label(t, x, y, q.M.values, np.ones(len(q), bool), thr, par, le, rule=rule, rmax=10.0, rup=True)
            q[f"cid{rule}"], q[f"type{rule}"] = cid, ct
            T = pd.DataFrame(rows)
            for z in ("S", "N"):
                m = (q.zone == z).values
                print("rule", rule, z, "n", m.sum(), {k: round(100 * v, 1) for k, v in pd.Series(ct[m]).value_counts(normalize=True).items()})
            T["zone"] = [pd.Series(q.zone[cid == k]).mode()[0] for k in T.cluster_id]
            T["first"] = [str(q.t[cid == k].min())[:16] for k in T.cluster_id]
            T["days"] = T.t_last - T.t_first
            T["rule"], T["floor"] = rule, floor
            out.append(T)
            if rule == 1:
                print(T[(T.n_members >= 5) & T.zone.isin(["S", "N"])][["zone", "first", "days", "n_members", "Mmax", "dM", "frac_before", "mean_leaf_depth", "main_offspring_frac", "S1", "S2", "S3", "type"]].round(2).to_string())
        q.to_parquet(R + f"results/labels_{'all' if floor is None else 'M15'}.parquet", index=False)
    pd.concat(out).to_csv(R + "results/clusters.csv", index=False)
