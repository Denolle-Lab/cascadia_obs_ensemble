"""N1a step 3: score every arm and iteration on the fixed references (PRIVATE; tables to TAB, per-event tables to SCR).

  python n1a_score.py

Arms (whatever exists on disk): it0 (= arm 0/1), static iterations (arm 2), SSST passes (arm 3), Nootka decomposition
(arm 4). Depths are true depths (EFT undone), km below sea level; bsf = depth + surface_km (merged solid surface at the
arm's own epicentre, b4_catalog.surface_km). References only score (fixed pairs from n1a_select.py):
  Hutchinson 2023 seaward (Hutchinson seafloor < -2 km) for Nootka; Lange 2026 (all, by Lange segment) and Ren 2023
  (east / west of 128.6 W, Ren longitude) for Blanco; near-OBS S-P depth under the Kuna and Ren columns (Blanco W / E).
Statistics: median of (arm depth - reference depth) with a 95 % interval from a block bootstrap over production tiles
(25 km, the scale of the spatial correlation; 2,000 resamples, seed 1), and an event-level interval (ci_ev; seed 2) for
subsets spanning few tiles, where the block bootstrap is degenerate; n pairs and the number of tiles. Split by distance from the it0
epicentre to the nearest OBS with a pick in the event's pick set (<= 5, 5-15, 15-30, > 30 km; no OBS pick = > 30).
Paired per-event differences between arms on the same events and the same statistics. Physical bounds per arm: events
at or above the seafloor (bsf <= 0), above the NLLoc floor (h_floor < 0, impossible), floor-pinned (h_floor < 1.5 ns_z,
b4_catalog rule), deeper than the priors' limits (Nootka seaward > 22 km bsl, CP-NE-2; Blanco > 16 km bsf, CP-BL-2).
Nothing is moved, clamped or dropped: rejected events are counted, and every statistic says which events it uses.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from n1a_common import PROD_ROOT, SCR, TAB, json_dump, log, parse_event_hyp, read_blocks, stations, unflatten, floor_height_km, surface_km

DCLS = [(-1, 5, "<=5"), (5, 15, "5-15"), (15, 30, "15-30"), (30, 1e9, ">30")]
NB = 2000
SEGS = [(-131.0, -129.3, "West"), (-129.3, -128.75, "Surveyor"), (-128.75, -128.45, "Cascadia Depression"),
        (-128.45, -127.1, "Blanco Ridge"), (-127.1, -126.0, "Gorda Depression")]


def hav(lat1, lon1, lat2, lon2):
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) *
                                          np.sin((lo2 - lo1) / 2) ** 2))


def boot_median(v, blocks, seed=1):
    v, blocks = np.asarray(v, float), np.asarray(blocks)
    ok = np.isfinite(v)
    v, blocks = v[ok], blocks[ok]
    if len(v) == 0:
        return np.nan, np.nan, np.nan, 0
    med = float(np.median(v))
    ub = np.unique(blocks)
    idx = {b: np.where(blocks == b)[0] for b in ub}
    rng = np.random.default_rng(seed)
    meds = []
    for _ in range(NB):
        pick = rng.choice(ub, size=len(ub), replace=True)
        meds.append(np.median(v[np.concatenate([idx[b] for b in pick])]))
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return med, float(lo), float(hi), int(len(v))


def boot_events(v, seed=2):
    """event-level bootstrap 95 % interval of the median (reported next to the tile-block one, which is degenerate
    when a subset spans fewer than about 5 tiles)."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = np.median(rng.choice(v, size=(NB, len(v)), replace=True), axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(lo), float(hi)


def parse_folder(rd):
    """events of a run folder (n1a runs or SSST it<k>), cached as events.parquet next to it."""
    rd = Path(rd)
    cache = rd / "events.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    evs = []
    for f in sorted(rd.glob("*/loc.*_v4_*.grid0.loc.hyp")):
        e, _ = parse_event_hyp(f)
        if "ID" in e:
            evs.append(e)
    ev = pd.DataFrame(evs)
    ev["depth"] = unflatten(ev.zflat)
    ev["exp_depth"] = unflatten(ev.exp_zflat)
    ev["h_floor"] = floor_height_km(ev.lat, ev.lon, ev.zflat)
    ev.to_parquet(cache, index=False)
    return ev


def nearest_obs(sets, st):
    """distance from the it0 epicentre to the nearest OBS picked for the event (km), and the station."""
    obs = st[st.cls != "land"]
    out = {}
    for sname in sets.set.unique():
        jobs = json.loads((SCR / "jobs" / "jobs.json").read_text())[sname]
        e0 = pd.read_parquet(SCR / "runs" / f"it0_{sname}" / "events.parquet").set_index("ID")
        for name in jobs:
            for b in read_blocks(SCR / "jobs" / sname / f"{name}.obs"):
                eid = int(b.split("\n", 1)[0].split()[1].split("_")[1])
                sts = {l.split()[0] for l in b.split("\n")[1:] if l.strip()} & set(obs.index)
                if not sts or eid not in e0.index:
                    out[eid] = (np.inf, "", len(sts))
                    continue
                s = obs.loc[sorted(sts)]
                d = hav(e0.at[eid, "lat"], e0.at[eid, "lon"], s.lat.values, s.lon.values)
                i = int(np.argmin(d))
                out[eid] = (float(d[i]), s.index[i], len(sts))
    r = pd.DataFrame.from_dict(out, orient="index", columns=["d_obs", "nearest_obs", "n_obs_sta"])
    r.index.name = "ID"
    r["dcls"] = pd.cut(r.d_obs.replace(np.inf, 1e8), [c[0] for c in DCLS] + [1e9], labels=[c[2] for c in DCLS])
    return r


def prod_arm(sname, k):
    """production SSST pass k (v6.3 it1 = CharDist 9999 km, it2 = 16 km, no zero-mean or damping) read for the set's
    events from the production per-event hyps (read only), cached in SCR/runs/prod_ssst_<set>_it<k>."""
    rd = SCR / "runs" / f"prod_ssst_{sname}_it{k}"
    if (rd / "run.json").exists():
        return rd
    rd.mkdir(parents=True, exist_ok=True)
    g = pd.read_csv(SCR / "event_sets.csv")
    g = g[g.set == sname]
    evs, missing = [], 0
    for job, gj in g.groupby("job"):
        for i in gj.ID:
            fs = list((PROD_ROOT / f"it{k}" / job).glob(f"loc.*_v4_{i}.grid0.loc.hyp"))
            if len(fs) != 1:
                missing += 1
                continue
            e, _ = parse_event_hyp(fs[0])
            if "ID" in e:
                evs.append(e)
    ev = pd.DataFrame(evs)
    ev["depth"] = unflatten(ev.zflat)
    ev["exp_depth"] = unflatten(ev.exp_zflat)
    ev["h_floor"] = floor_height_km(ev.lat, ev.lon, ev.zflat)
    ev.to_parquet(rd / "events.parquet", index=False)
    json_dump(dict(source=str(PROD_ROOT / f"it{k}"), events=len(g), parsed=len(ev), missing=missing,
                   note="production v6.3 SSST pass, read only"), rd / "run.json")
    return rd


def arms():
    """[(set, arm, iteration, folder)] of everything on disk."""
    out = []
    for sname in ("nootka", "blanco"):
        r0 = SCR / "runs" / f"it0_{sname}"
        if (r0 / "run.json").exists():
            out.append((sname, "it0", 0, r0))
        for k in (1, 2):
            out.append((sname, "prod_ssst", k, prod_arm(sname, k)))
        stat = [rd for rd in (SCR / "runs").glob(f"static_{sname}_it*") if re.fullmatch(rf"static_{sname}_it\d+", rd.name)]
        for rd in sorted(stat, key=lambda p: int(p.name.split("_it")[1])):
            if (rd / "run.json").exists():
                out.append((sname, "static", int(rd.name.split("_it")[1]), rd))
        for sd in sorted((SCR / "ssst").glob(f"{sname}*")):
            arm = sd.name.replace(sname, "ssst")           # ssst, or ssst_obsS4 (widened OBS S cap)
            for rd in sorted(sd.glob("it*"), key=lambda p: int(p.name[2:])):
                k = int(rd.name[2:])
                if k > 0 and (rd / "run.json").exists():
                    out.append((sname, arm, k, rd))
    for rd in sorted((SCR / "runs").glob("decomp_*")):
        if (rd / "run.json").exists():
            out.append(("nootka", rd.name, 0, rd))
    for rd in sorted((SCR / "runs").glob("jack_*")):
        if (rd / "run.json").exists():
            sname = rd.name.rsplit("_", 1)[1]
            out.append((sname, rd.name.rsplit("_", 1)[0], 0, rd))
    return out


def ref_sets(sname, idx, P, SP):
    """[(reference name, IDs, reference depth km bsl)] for the events in idx (fixed pairs)."""
    refs = []
    if sname == "nootka":
        h = P[(P.src == "Hutchinson") & P.seaward_hutch & P.ID.isin(idx)]
        refs.append(("Hutchinson seaward", h.ID.values, h.ref_z_bsl.values))
    else:
        for src in ("Lange", "Ren"):
            p = P[(P.src == src) & P.ID.isin(idx)]
            refs.append((src, p.ID.values, p.ref_z_bsl.values))
            if src == "Lange":
                for a_, b_, nm in SEGS:
                    m = (p.ref_lon >= a_) & (p.ref_lon < b_)
                    refs.append((f"Lange {nm}", p.ID.values[m], p.ref_z_bsl.values[m]))
            else:
                for nm, m in (("east", p.ref_lon > -128.6), ("west", p.ref_lon <= -128.6)):
                    refs.append((f"Ren {nm}", p.ID.values[m], p.ref_z_bsl.values[m]))
        for col in ("kuna", "ren"):
            s = SP[SP.ID.isin(idx) & SP[f"z_bsl_{col}"].notna()]
            for zone in ("Blanco W", "Blanco E"):
                q = s[s.zone == zone]
                refs.append((f"S-P {col} {zone}", q.ID.values, q[f"z_bsl_{col}"].values))
    return refs


def score_refs(sname, arm, k, z, P, SP, no, tile, common=None):
    """score rows of one arm on the fixed pairs: every distance class, or (common given) one row per reference on the
    events located in every core arm of the set (dist_class 'all, common events')."""
    rows = []
    idx = z.index if common is None else z.index.intersection(common)
    for rname, ids, zr in ref_sets(sname, idx, P, SP):
        if len(ids) == 0:
            continue
        d = z.depth.reindex(ids).values - zr
        dc = no.dcls.reindex(ids).astype(str).values
        tl = tile.reindex(ids).values
        subs = [("all", np.ones(len(ids), bool))] + [(c[2], dc == c[2]) for c in DCLS]
        if common is not None:
            subs = [("all, common events", np.ones(len(ids), bool))]
        for sub, m in subs:
            if m.sum() == 0:
                continue
            med, lo, hi, n = boot_median(d[m], tl[m])
            elo, ehi = boot_events(d[m])
            rows.append(dict(set=sname, arm=arm, it=k, reference=rname, dist_class=sub, n=n, median_km=med,
                             ci_lo=lo, ci_hi=hi, ci_ev_lo=elo, ci_ev_hi=ehi,
                             p90_abs_km=float(np.nanpercentile(np.abs(d[m]), 90)), tiles=len(np.unique(tl[m])),
                             q25_km=float(np.nanpercentile(d[m], 25)), q75_km=float(np.nanpercentile(d[m], 75)),
                             share_within_3km=float(np.mean(np.abs(d[m][np.isfinite(d[m])]) <= 3)),
                             share_deeper_10km=float(np.mean(d[m][np.isfinite(d[m])] > 10))))
    return rows


def decomp_shared(pe):
    """Nootka decomposition on the events located with both the OBS-only and the land-only pick sets (each needs >= 5
    phases), per terms (it0 / static): median depth (km bsl) per variant and the median per-event difference to all picks,
    with the event-level bootstrap interval (seed 2)."""
    rows = []
    L = pe[pe.status == "LOCATED"]
    for t in ("it0", "static"):
        get = lambda v: L[L.arm == f"decomp_{t}_{v}"].set_index("ID").depth
        a, o, l = get("all"), get("obs_only"), get("land_only")
        c = o.index.intersection(l.index).intersection(a.index)
        for v in ("all", "obs_only", "land_only", "no_shelf", "P_only"):
            x = get(v).reindex(c).dropna()
            d = (x - a.reindex(x.index)).values
            lo, hi = boot_events(d)
            mlo, mhi = boot_events(x.values)
            rows.append(dict(terms=t, variant=v, events=len(x), median_depth_bsl=float(x.median()), ci_ev_lo=mlo,
                             ci_ev_hi=mhi, median_minus_all=float(np.median(d)), ci_diff_lo=lo, ci_diff_hi=hi,
                             share_shallower_than_all=float(np.mean(d < 0))))
        d = (o.reindex(c) - l.reindex(c)).values
        lo, hi = boot_events(d)
        rows.append(dict(terms=t, variant="obs_only minus land_only", events=len(c), median_minus_all=float(np.median(d)),
                         ci_diff_lo=lo, ci_diff_hi=hi, share_shallower_than_all=float(np.mean(d < 0))))
    pd.DataFrame(rows).to_csv(TAB / "n1a_nootka_decomp_shared_events.csv", index=False, float_format="%.3f")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    sets = pd.read_csv(SCR / "event_sets.csv")
    P = pd.read_csv(SCR / "ref_pairs.csv")
    SP = pd.read_csv(SCR / "ref_sp.csv")
    st = stations()
    no = nearest_obs(sets, st)
    no.to_csv(SCR / "nearest_obs.csv")
    tile = sets.set_index("ID").tile
    rows, bounds, per_event = [], [], []
    A = arms()
    for sname, arm, k, rd in A:
        ev = parse_folder(rd)
        g = sets[sets.set == sname][["ID"]].merge(ev, on="ID", how="left")
        loc = g.status.eq("LOCATED")
        g["surface_km"] = np.nan
        g.loc[loc, "surface_km"] = surface_km(g.lat[loc], g.lon[loc])
        g["bsf"] = g.depth + g.surface_km
        g["tile"] = g.ID.map(tile)
        g = g.join(no, on="ID")
        g["set"], g["arm"], g["it"] = sname, arm, k
        per_event.append(g[["set", "arm", "it", "ID", "status", "lat", "lon", "depth", "bsf", "exp_depth", "sig_z",
                            "nphs", "rms", "gap", "h_floor", "ns_z", "d_obs", "dcls", "tile"]])
        L = g[loc]
        b = dict(set=sname, arm=arm, it=k, events=len(g), rows=int(g.status.notna().sum()), located=int(loc.sum()),
                 rejected=int(g.status.eq("REJECTED").sum()), no_row=int(g.status.isna().sum()),
                 at_or_above_seafloor=int((L.bsf <= 0).sum()), above_floor_impossible=int((L.h_floor < 0).sum()),
                 floor_pinned=int((L.h_floor < 1.5 * L.ns_z).sum()),
                 median_bsl=float(L.depth.median()), median_bsf=float(L.bsf.median()), p90_bsl=float(L.depth.quantile(.9)))
        if sname == "nootka":
            b["deeper_than_prior"] = int((L.depth > 22).sum())
            b["prior_rule"] = "CP-NE-2: > 22 km bsl (pass <= 10 %, hard <= 20 %)"
        else:
            b["deeper_than_prior"] = int((L.bsf > 16).sum())
            b["prior_rule"] = "CP-BL-2: > 16 km bsf (pass <= 5 %, hard <= 10 %)"
        b["deeper_than_prior_pct"] = 100 * b["deeper_than_prior"] / max(b["located"], 1)
        bounds.append(b)
        # ---------------------------------------------------------------- reference scores
        rows += score_refs(sname, arm, k, L.set_index("ID"), P, SP, no, tile)
        log(f"scored {sname} {arm} it{k}")
    pe = pd.concat(per_event, ignore_index=True)
    pe.to_parquet(SCR / "per_event_depths.parquet", index=False)
    # same events in every core arm (it0, static and SSST iterations, production SSST): median shifts that come from
    # events entering or leaving the located set are separated from depth changes of the same events
    groups = {"core": pe.arm.isin(["it0", "static", "prod_ssst"]) | pe.arm.str.startswith("ssst"),
              "decomp_it0": pe.arm.str.startswith("decomp_it0"), "decomp_static": pe.arm.str.startswith("decomp_static")}
    for gname, gm in groups.items():
        for sname, g in pe[gm].groupby("set"):
            nrun = g.groupby(["arm", "it"]).ngroups
            ok = g[g.status == "LOCATED"].groupby("ID").size()
            common = ok.index[ok == nrun]
            lab = "all, common events" if gname == "core" else f"all, common events ({gname})"
            for (arm, k), ga in g.groupby(["arm", "it"]):
                r = score_refs(sname, arm, k, ga[ga.status == "LOCATED"].set_index("ID"), P, SP, no, tile, common=common)
                for x in r:
                    x["dist_class"] = lab
                rows += r
            log(f"{sname} {gname}: {len(common)} events located in all {nrun} runs")
    S = pd.DataFrame(rows)
    S.to_csv(TAB / "n1a_scores.csv", index=False, float_format="%.3f")
    pd.DataFrame(bounds).to_csv(TAB / "n1a_physical_bounds.csv", index=False, float_format="%.3f")
    # ------------------------------------------------------------------ paired differences against it0 and step to step
    prs = []
    for sname in ("nootka", "blanco"):
        base = pe[(pe.set == sname) & (pe.arm == "it0")].set_index("ID")
        groups = {"all events": base.index.values}
        if sname == "nootka":
            groups["Hutchinson seaward pairs"] = P[(P.src == "Hutchinson") & P.seaward_hutch & P.ID.isin(base.index)].ID.values
        else:
            groups["Lange pairs"] = P[(P.src == "Lange") & P.ID.isin(base.index)].ID.values
            groups["S-P events"] = SP[SP.ID.isin(base.index)].ID.values
        for (arm, k), g in pe[(pe.set == sname) & ~((pe.arm == "it0"))].groupby(["arm", "it"]):
            g = g.set_index("ID")
            prev = None
            if (arm in ("static", "prod_ssst") or arm.startswith("ssst")) and k > 1:
                pp = pe[(pe.set == sname) & (pe.arm == arm) & (pe.it == k - 1)]
                prev = pp.set_index("ID") if len(pp) else None
            for gname, ids in groups.items():
                both = [i for i in ids if base.status.get(i) == "LOCATED" and g.status.get(i) == "LOCATED"]
                if not both:
                    continue
                d = g.depth.reindex(both).values - base.depth.reindex(both).values
                dc = base.dcls.reindex(both).astype(str).values
                tl = base.tile.reindex(both).values
                for sub, m in [("all", np.ones(len(both), bool))] + [(c[2], dc == c[2]) for c in DCLS]:
                    if m.sum() == 0:
                        continue
                    med, lo, hi, n = boot_median(d[m], tl[m])
                    elo, ehi = boot_events(d[m])
                    r = dict(set=sname, arm=arm, it=k, versus="it0", group=gname, dist_class=sub, n=n,
                             median_dz_km=med, ci_lo=lo, ci_hi=hi, ci_ev_lo=elo, ci_ev_hi=ehi,
                             frac_shallower=float(np.mean(d[m] < 0)), tiles=len(np.unique(tl[m])))
                    prs.append(r)
                if prev is not None:
                    b2 = [i for i in both if prev.status.get(i) == "LOCATED"]
                    d = g.depth.reindex(b2).values - prev.depth.reindex(b2).values
                    med, lo, hi, n = boot_median(d, base.tile.reindex(b2).values)
                    prs.append(dict(set=sname, arm=arm, it=k, versus=f"it{k - 1}", group=gname, dist_class="all", n=n,
                                    median_dz_km=med, ci_lo=lo, ci_hi=hi, frac_shallower=float(np.mean(d < 0))))
    pd.DataFrame(prs).to_csv(TAB / "n1a_paired.csv", index=False, float_format="%.3f")
    decomp_shared(pe)
    log(f"tables: {TAB}/n1a_scores.csv ({len(S)} rows), n1a_physical_bounds.csv, n1a_paired.csv")


if __name__ == "__main__":
    main()
