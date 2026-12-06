"""Catalog v6.2 step 3 (D-B122, D-B125; proposed D-B137): how locations respond to the oceanic rule of model v0.4.3.

Question. Do the v0.4.3 variants (nominal; mantle Vp 7.8 / 8.2; crust 5 / 7 km; params v62_model.variants) fit the
picks better than v0.4.2, move offshore events toward the moment-tensor centroid depths and toward the seafloor at
Axial, and leave the onshore control alone? Which variant does best?

Design (params v62_sens).
* Sets: sampled events of the test regions (cat_seg.parquet: catalog v6.1 rows with the ridge-styles segment): Gorda
  Ridge axis, Gorda plate, Mendocino transform, Blanco, Axial, triple junction, offshore forearc, and the Puget onshore
  control. Per set, candidate tiles (the v6.1 25 km SSST tiles holding >= min_tile_events candidates) are sorted along
  the set's long axis and cut into `tiles` groups; the fullest tile of each group is used, and up to n / tiles events
  are drawn from it (seed). Every MT-matched event of the set's segments joins the set (any tier).
* Inputs: the v6.1 obs blocks of these events (reloc_v61/run/obs_tiles_v6, same picks, same tile of each event), so
  every arm locates the same arrivals in the same tile boxes as production.
* Arms: v042 = the v6.1 grids (model v0.4.2), and one arm per v0.4.3 variant (b4_time_grids.py with MODEL_STORE, the
  same stations, b4_wide_grids.py where a tile box needs the wide grid). Each arm runs the production code
  (b4_v6_reloc.py plan, nll 0, lss 0, nll 1, lss 1, nll 2 with V6_SCHEDULE 9999,16: it0 = no station terms, it1 =
  static terms, it2 = SSST 16 km, D-B103). Station terms come from the sampled events only (same for every arm). No
  coherence stage (it needs every CC partner of an event).
* Scores (cmd score): per set and arm, at it0 / it1 / it2: located fraction, median RMS, depth (true depth, EFT
  undone as b4_v6_catalog), depth below the seafloor (merged surface), shift against v6.1, offset from the MT reference
  depths, Axial tier A-B share within 2 km of the seafloor, Gorda Ridge D90 below the seafloor.

  python b4_v62_sens.py sets        # sets/, obs/ (subset of the v6.1 obs tiles)
  python b4_v62_sens.py stations    # stations.txt (fine grids), wide.txt (STA:PH that need a wide grid)
  python b4_v62_sens.py score       # score/ (tables + summary.json)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "08_relocation"))
from manifest import load_params, write_manifest  # noqa: E402
import a2_run_nlloc as RN  # noqa: E402

P = load_params()["v62_sens"]
ROOT = Path(P["root"])
V61 = Path(P["v61_root"])
OBS61 = V61 / "obs_tiles_v6"
V61_ROOTS = (str(V61 / "time_v6_v0.4.2" / "cascadia3d"), str(V61 / "wide_time_v6_v0.4.2" / "cascadia3d"))
TILE, MARGIN, X0, Y0, X1, Y1 = 25.0, 20.0, -513.0, -709.0, 457.0, 724.0      # b4_v6_reloc (production tiles)
NZ, Z0 = RN.NZ, RN.Z0


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def md5(p):
    import hashlib
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def tile_box(ix, iy, margin=MARGIN):                 # = b4_v6_reloc.tile_box
    x0 = max(X0 + ix * TILE - margin, X0)
    x1 = min(X0 + (ix + 1) * TILE + margin, X1)
    y0 = max(Y0 + iy * TILE - margin, Y0)
    y1 = min(Y0 + (iy + 1) * TILE + margin, Y1)
    return (x0, y0, int(round(x1 - x0)) + 1, int(round(y1 - y0)) + 1)


def tile_ij(t):
    a, b = t[1:].split("_")
    return int(a), int(b)


def read_blocks(path):                               # = b4_v6_reloc.read_blocks
    return [b.strip("\n") for b in Path(path).read_text().split("\n\n") if b.strip()]


def mt_reference():
    """MT reference depths per catalog ID: z_mt (Gorda gate MT centroid) and z_cc (ComCat preferred depth of the MT
    event, comcat_mt_matched.csv); the two tables share no event."""
    a = pd.read_csv(P["mt_tables"]["comcat"])
    a = a[a.event_id.notna()].assign(ID=lambda d: d.event_id.astype(int))
    b = pd.read_csv(P["mt_tables"]["gorda_gate"])
    b = b[b.ID.notna()].assign(ID=lambda d: d.ID.astype(int))
    r = pd.concat([a[["ID"]].assign(z_ref=a.depth.values, ref="comcat_depth", mt_id=a.comcat_id.values),
                   b[["ID"]].assign(z_ref=b.z_mt.values, ref="mt_centroid", mt_id=b.event_id.values)])
    return r.drop_duplicates("ID").set_index("ID")


# ------------------------------------------------------------------------------------------------------------ sets
def cmd_sets(a):
    out = ROOT / "sets"
    if (out / "sets.json").exists():
        log(f"{out}/sets.json exists")
        return
    out.mkdir(parents=True, exist_ok=True)
    c = pd.read_parquet(P["cat"], columns=["ID", "time", "lat", "lon", "depth", "tier", "seg", "region", "is_eq", "tile",
                                            "surface_km", "bsf", "rms", "nphs", "loc_pass"])
    mt = mt_reference()
    rng = np.random.default_rng(int(P["seed"]))
    taken, rows, info = set(), [], {}
    for s, d in P["sets"].items():
        sel = c.seg.isin(d.get("seg", [])) | c.region.isin(d.get("region", []))
        cand = c[sel & c.tier.isin(d["tiers"]) & c.is_eq.astype(bool) & ~c.ID.isin(taken) & c.tile.notna() & c.tile.ne("")]
        cnt = cand.groupby("tile").size()
        elig = cnt[cnt >= int(P["min_tile_events"])]
        ij = np.array([tile_ij(t) for t in elig.index], float)
        xy = ij * TILE                                # tile centres (offset irrelevant for the axis)
        if len(elig) > 1:
            u = np.linalg.svd(xy - xy.mean(0), full_matrices=False)[2][0]
            order = np.argsort((xy - xy.mean(0)) @ u)
        else:
            order = np.arange(len(elig))
        groups = np.array_split(order, min(int(d["tiles"]), len(elig)))
        chosen = [elig.index[g[np.argmax(elig.values[g])]] for g in groups if len(g)]
        n_per = math.ceil(int(d["n"]) / max(1, len(chosen)))
        pick = []
        for t in chosen:
            e = cand[cand.tile == t]
            pick.append(e.iloc[rng.permutation(len(e))[:n_per]])
        pick = pd.concat(pick) if pick else cand.iloc[:0]
        n_sampled = len(pick)
        if P.get("mt_all_tiers"):
            m = c[sel & c.ID.isin(mt.index) & ~c.ID.isin(taken) & ~c.ID.isin(pick.ID) & c.tile.notna() & c.tile.ne("")]
            pick = pd.concat([pick, m])
        pick = pick.assign(set=s, mt=pick.ID.isin(mt.index))
        taken |= set(pick.ID)
        rows.append(pick)
        info[s] = dict(what=d["what"], candidates=int(len(cand)), candidate_tiles=int(len(elig)), tiles_used=chosen,
                       n_sampled=int(n_sampled), n_mt=int(pick.mt.sum()), n_total=int(len(pick)),
                       tiles_total=int(pick.tile.nunique()))
        log(s, info[s]["n_total"], "events", info[s]["tiles_total"], "tiles", info[s]["n_mt"], "MT")
    ev = pd.concat(rows, ignore_index=True)
    ev = ev.merge(mt[["z_ref", "ref", "mt_id"]], left_on="ID", right_index=True, how="left")
    # obs: the v6.1 blocks of these events, tile by tile
    obs = ROOT / "obs"
    obs.mkdir(parents=True, exist_ok=True)
    want = set(ev.ID)
    found, tl_rows = set(), []
    t61 = pd.read_csv(OBS61 / "tiles.csv").set_index("tile")
    blocks = {t: [b for b in read_blocks(OBS61 / f"{t}.obs") if RN.block_arrivals(b)[0] in want]
              for t in sorted(ev.tile.unique())}
    # stations with fewer than min_station_picks arrivals in the whole sample are left out (their arrivals removed from
    # the blocks): every arm reads the same reduced blocks; it saves their grids in every variant
    npk = pd.Series([s for bl in blocks.values() for b in bl for _, s in RN.block_arrivals(b)[1]]).value_counts()
    rare = set(npk[npk < int(P["min_station_picks"])].index)
    n_drop = 0
    for t, bl in blocks.items():
        keep = []
        for b in bl:
            lines = b.split("\n")
            arr = [ln for ln in lines[1:] if ln.strip() and ln.split()[0] not in rare]
            n_drop += len([ln for ln in lines[1:] if ln.strip()]) - len(arr)
            keep.append("\n".join([lines[0]] + arr))
        ids = {RN.block_arrivals(b)[0] for b in keep}
        found |= ids
        (obs / f"{t}.obs").write_text("\n\n".join(keep) + "\n\n")
    miss = sorted(want - found)
    for t in blocks:
        r = t61.loc[t].to_dict()
        r.update(tile=t, n_events=len(blocks[t]))
        tl_rows.append(r)
    tl = pd.DataFrame(tl_rows)[["tile", "ix", "iy", "n_events", "box_x0", "box_y0", "box_x1", "box_y1"]]
    tl.to_csv(obs / "tiles.csv", index=False)
    ev["in_obs"] = ev.ID.isin(found)
    ev.to_csv(out / "events.csv", index=False)
    meta = dict(source=str(OBS61), source_obs_meta_md5=md5(OBS61 / "obs_meta.json"), subset="b4_v62_sens.py sets",
                events=int(len(found)), events_without_obs=len(miss), tiles=int(len(tl)),
                min_station_picks=int(P["min_station_picks"]), stations_left_out=len(rare), arrivals_removed=int(n_drop),
                arrivals_kept=int(npk.sum() - n_drop), utc=time.strftime("%FT%T%z"))
    (obs / "obs_meta.json").write_text(json.dumps(meta, indent=1))
    info["_total"] = dict(events=int(len(ev)), in_obs=int(ev.in_obs.sum()), tiles=int(len(tl)),
                          mt=int(ev.mt.sum()), seed=int(P["seed"]), stations_left_out=len(rare),
                          arrivals_removed=int(n_drop), arrivals_kept=int(npk.sum() - n_drop))
    (out / "sets.json").write_text(json.dumps(info, indent=1))
    write_manifest("b4_v62_sens_sets", out, inputs=[P["cat"], P["mt_tables"]["comcat"], P["mt_tables"]["gorda_gate"],
                                                    OBS61 / "obs_meta.json"],
                   outputs=[out / "events.csv", out / "sets.json", obs / "tiles.csv", obs / "obs_meta.json"],
                   params=P, counts=info["_total"])
    log(f"sets: {len(ev)} events ({int(ev.in_obs.sum())} with obs), {len(tl)} tiles, {int(ev.mt.sum())} MT")


# -------------------------------------------------------------------------------------------------------- stations
def cmd_stations(a):
    obs = ROOT / "obs"
    tl = pd.read_csv(obs / "tiles.csv")
    stations, wide, per = set(), set(), []
    for t in tl.itertuples():
        bl = read_blocks(obs / f"{t.tile}.obs")
        sta = {s for b in bl for _, s in RN.block_arrivals(b)[1]}
        box = tile_box(t.ix, t.iy)
        ext = (box[0], box[0] + box[2] - 1, box[1], box[1] + box[3] - 1, Z0, Z0 + NZ - 1)
        nw = 0
        for s in sta:
            for ph in ("P", "S"):
                i = RN.serving_root(ext, (ph, s), V61_ROOTS)
                if i is None:
                    raise SystemExit(f"{t.tile}: no v6.1 grid holds the box for {ph}.{s}")
                if i == 1:
                    wide.add(f"{s}:{ph}")
                    nw += 1
        stations |= sta
        per.append((t.tile, len(sta), nw))
    (ROOT / "stations.txt").write_text(",".join(sorted(stations)) + "\n")
    (ROOT / "wide.txt").write_text(",".join(sorted(wide)) + "\n")
    rec = dict(stations=len(stations), wide_station_phases=len(wide), tiles=len(per),
               station_phases_per_tile_median=float(np.median([p[1] * 2 for p in per])), utc=time.strftime("%FT%T%z"))
    (ROOT / "stations.json").write_text(json.dumps(rec, indent=1))
    log(json.dumps(rec))


# ----------------------------------------------------------------------------------------------------------- score
COMPOSITE = P.get("composite") or {}                  # D-B157 arm C: one arm scored as the union of its model arms


def arm_has(arm, k):
    """pass it<k> of an arm has run (a composite arm: every member has)."""
    return all((ROOT / "arms" / m / f"it{k}" / "run.json").exists() for m in COMPOSITE.get(arm, [arm]))


def read_pass(arm, k):
    """located rows of pass it<k> of an arm (a2_parse_hyp fields), true depth and depth below the merged surface.
    A composite arm (params v62_sens.composite) concatenates its members (disjoint event sets)."""
    if arm in COMPOSITE:
        parts = [read_pass(m, k).assign(member=m) for m in COMPOSITE[arm]]
        d = pd.concat([x for x in parts if len(x)])
        if d.index.duplicated().any():
            raise SystemExit(f"composite arm {arm}: {int(d.index.duplicated().sum())} events in two members")
        return d
    import a2_parse_hyp as PH
    import b4_catalog as BC
    rd = ROOT / "arms" / arm / f"it{k}"
    rows = []
    for f in sorted(rd.glob("*/loc.sum.grid0.loc.hyp")):
        rows += PH.parse(str(f))
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    if "status" in d:
        d = d[d.status.eq("LOCATED")]
    d = d.drop_duplicates("ID").copy()
    d["depth_flat"] = d.depth
    d["depth"] = BC.unflatten(d.depth)
    d["surface_km"] = BC.surface_km(d.lat, d.lon)
    d["bsf"] = d.depth + d.surface_km
    return d.set_index("ID")


def d90(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 90)) if len(v) else np.nan


def cmd_score(a):
    out = ROOT / "score"
    out.mkdir(exist_ok=True)
    ev = pd.read_csv(ROOT / "sets" / "events.csv").set_index("ID")
    ev = ev[ev.in_obs]
    arms = [x for x in P["arms"] if arm_has(x, 0)]
    passes = {0: "it0", 1: "static", 2: "ssst16"}
    rows, per_event = [], []
    for arm in arms:
        for k, lab in passes.items():
            if not arm_has(arm, k):
                continue
            d = read_pass(arm, k)
            j = ev.join(d[["lat", "lon", "depth", "bsf", "rms", "nphs", "gap", "sig_z", "ell_len3"]], rsuffix="_new",
                        how="left")
            j = j.assign(arm=arm, pass_=lab)
            per_event.append(j.reset_index())
            for s, g in j.groupby("set"):
                ok = g.depth_new.notna()
                h = g[ok]
                r = dict(set=s, arm=arm, pass_=lab, n=len(g), located=int(ok.sum()),
                         rms_med=float(h.rms_new.median()), depth_med=float(h.depth_new.median()),
                         bsf_med=float(h.bsf_new.median()), bsf_d90=d90(h.bsf_new),
                         dz_v61_med=float((h.depth_new - h.depth).median()),
                         dz_v61_mad=float((h.depth_new - h.depth).abs().median()),
                         above_surface=int((h.bsf_new < 0).sum()))
                m = h[h.z_ref.notna()]
                for ref in ("mt_centroid", "comcat_depth"):
                    mm = m[m.ref == ref]
                    r[f"n_{ref}"] = len(mm)
                    r[f"dz_{ref}_med"] = float((mm.depth_new - mm.z_ref).median()) if len(mm) else np.nan
                    r[f"absdz_{ref}_med"] = float((mm.depth_new - mm.z_ref).abs().median()) if len(mm) else np.nan
                if s == "AX":
                    ab = h[h.tier.isin(["A", "B"])]
                    r["ax_ab_within2km"] = float((ab.bsf_new.abs() <= 2.0).mean()) if len(ab) else np.nan
                    r["ax_ab_within2km_v61"] = float((ab.bsf.abs() <= 2.0).mean()) if len(ab) else np.nan
                rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(out / "sens_table.csv", index=False)
    pe = pd.concat(per_event, ignore_index=True) if per_event else pd.DataFrame()
    pe.to_parquet(out / "sens_events.parquet", index=False)
    if len(pe):                                      # descriptive only (not in the D-B137 rule): per set and tier
        tt = []
        for (s, tier, arm, lab), g in pe.groupby(["set", "tier", "arm", "pass_"]):
            h = g[g.depth_new.notna()]
            dz = h.depth_new - h.depth
            tt.append(dict(set=s, tier=tier, arm=arm, pass_=lab, n=len(g), located=len(h),
                           dz_v61_med=float(dz.median()), dz_v61_mad=float(dz.abs().median()),
                           flips_gt10km=float((dz.abs() > 10).mean()) if len(h) else np.nan,
                           gap_med=float(h.gap.median()), bsf_d90=d90(h.bsf_new),
                           above_surface=int((h.bsf_new < 0).sum())))
        pd.DataFrame(tt).to_csv(out / "tier_table.csv", index=False)
    dec = decide(pe) if len(pe) else {}
    (out / "decision.json").write_text(json.dumps(dec, indent=1))
    (out / "summary.json").write_text(json.dumps(dict(arms=arms, rows=len(t), utc=time.strftime("%FT%T%z")), indent=1))
    print(json.dumps(dec, indent=1))
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 400):
        print(t.round(3).to_string(index=False))


OFFSHORE = ("GR", "GP", "MFZ", "BL", "MTJ", "OF")
LIT_ORDER = ("nom", "m78", "c7", "c5", "m82")          # D-B137 rule 3: closest to the literature centre first


def decide(pe, pass_="ssst16", nboot=1000, seed=6202):
    """D-B137 decision rule (notes/v62_model.md, written before any score) on pass `pass_`.

    The baseline arm is params v62_sens.baseline (D-B137 amendment 2026-12-05 15:27: v042s, v0.4.2 with the same
    D-B128 recipe as the v0.4.3 arms). Other v0.4.2 arms (v042 = v6.1 recipe) are reported, never chosen."""
    BASE = P.get("baseline", "v042")
    q = pe[pe.pass_ == pass_]
    base = q[q.arm == BASE].set_index("ID")
    rng = np.random.default_rng(seed)
    res = {"pass": pass_, "rule": "notes/v62_model.md D-B137", "arms": {}}
    for arm, g in q.groupby("arm"):
        g = g.set_index("ID")
        loc = g[g.depth_new.notna()]
        off = loc[loc.set.isin(OFFSHORE)]
        mt = off[off.ref == "mt_centroid"]
        e = (mt.depth_new - mt.z_ref).abs().to_numpy()
        boot = [np.median(rng.choice(e, len(e))) for _ in range(nboot)] if len(e) else [np.nan]
        r = dict(located=int(len(loc)), above_surface=int((loc.bsf_new < 0).sum()),
                 mt_n=int(len(e)), mt_absdz_med=float(np.median(e)) if len(e) else np.nan,
                 mt_absdz_se=float(np.std(boot)), mt_dz_med=float((mt.depth_new - mt.z_ref).median()) if len(e) else np.nan,
                 rms_off_med=float(off.rms_new.median()))
        cc = off[off.ref == "comcat_depth"]
        r["comcat_n"], r["comcat_absdz_med"] = int(len(cc)), float((cc.depth_new - cc.z_ref).abs().median()) if len(cc) else np.nan
        pu = loc[loc.set == "PU"].join(base[["depth_new", "rms_new"]], rsuffix="_b", how="inner").dropna(subset=["depth_new_b"])
        r["pu_absdz_med_vs_base"] = float((pu.depth_new - pu.depth_new_b).abs().median()) if len(pu) else np.nan
        r["pu_rms_change_rel"] = float(pu.rms_new.median() / pu.rms_new_b.median() - 1) if len(pu) else np.nan
        r["gate_surface"] = r["above_surface"] == 0
        r["gate_pu"] = bool(arm == BASE or (r["pu_absdz_med_vs_base"] <= 0.2 and abs(r["pu_rms_change_rel"]) <= 0.01))
        res["arms"][arm] = r
    A = res["arms"]
    var = [a for a in A if not a.startswith("v042") and A[a]["gate_surface"] and A[a]["gate_pu"]]
    res["baseline"] = BASE
    res["passing_gates"] = var
    if not var:
        res["choice"] = None
        res["why"] = "no variant passes the gates"
        return res
    best_rms = min(A[a]["rms_off_med"] for a in var)
    ok = [a for a in var if A[a]["rms_off_med"] <= 1.02 * best_rms]
    ok.sort(key=lambda a: A[a]["mt_absdz_med"])
    top = ok[0]
    tied = [a for a in ok if A[a]["mt_absdz_med"] - A[top]["mt_absdz_med"] < A[top]["mt_absdz_se"]]
    def lit(a):                                      # D-B157 column arms: Anom, Am78, ... rank as nom, m78, ...
        b = a[1:] if a[:1] in ("A", "B") and a[1:] in LIT_ORDER else a
        return LIT_ORDER.index(b) if b in LIT_ORDER else 99
    pick = sorted(tied, key=lit)[0]
    beats = BASE in A and A[pick]["mt_absdz_med"] < A[BASE]["mt_absdz_med"]
    res.update(rms_ok=ok, best_by_mt=top, tied_within_se=tied, choice=pick if beats else None,
               beats_baseline=bool(beats), why=(f"lowest median |z - z_mt| {top}; tied within one bootstrap SE: {tied}; "
                                                f"literature order picks {pick}; beats {BASE}: {beats}"))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("sets", "stations", "score"):
        sub.add_parser(c)
    a = ap.parse_args()
    {"sets": cmd_sets, "stations": cmd_stations, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
