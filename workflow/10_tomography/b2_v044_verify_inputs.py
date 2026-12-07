"""v0.4.4 (D-B162): check a rebuilt region's tomoDD inputs against the v0.4.2 production inputs of the same region.

D-B162 changes two things only: the tomoDD binary (mins-1 copy of the 2026-11-26 freeze) and therefore the P-4 station
corrections (station_corr.csv, recomputed with that binary); a tile's start model then changes through the new M0.

  python b2_v044_verify_inputs.py REGION --kind KIND [--old-root DIR] [--strict-start]
    KIND p4    a P-4 region (<tile>_v2) or M0 (margin_m0_v4[nf]), whose P-4 table is computed here by a 1-iteration forward
               run of the new binary
    KIND tile  a production tile (<tile>_m0g / oregon_m0f [nf]) that copies its P-4 table from <tile>_v2 and starts from
               the new M0; --strict-start: the start model must be v0.4.2's too (prep check with the old M0 copied in)
    KIND r10   a replay with the exact v0.4.2 binary (<region>_r10, scratch root): everything byte-identical except the
               region name in summary.json
  OLD = <old-root, default /wd1/mdenolle_data/tomo_v1/b2_tomodd>/<REGION without _r10>/inputs (read only).
Rules (problems -> exit 1):
* byte-identical: event.dat, station.dat, station_codes.csv, events.csv, forward.json, dt.ct, summary.json (r10: apart
  from the region), surface.dat / floor_check_events.csv when both have them, floor.json apart from its inputs key,
  floor_check.json apart from its surface_dat key (the path names the runs root); noise-floor regions: dt.ct and
  dt_unperturbed.ct;
* station_corr.csv: same station, phase, n, is_obs, code as OLD (corr_s, mad_s may differ: statistics reported); a tile's
  table byte-identical to the P-4 table of its <tile>_v2 under the same runs root; margin_m0_v4nf's = margin_m0_v4's;
* picks_used.csv: every column but station_corr_s and tt_abs equal to OLD; tt_abs = tt + station_corr_s; station_corr_s
  = the table's corr_s of the pick's station and phase (4-decimal table: within 5e-5 s; picks without a table row: 0);
* absolute.dat (noise floor: absolute_unperturbed.dat): same events, codes, weights and phases in the same order as OLD;
  each time = tt_abs rounded to 4 decimals (|d| <= 5.1e-5 s); noise floor: perturbed - unperturbed equal to OLD's
  (same seed) within 2e-6 s;
* MOD and start_model.npz: identical for p4, r10 and --strict-start; else (tile) the same node header lines and node
  coordinates, with the velocity changes reported;
* forward_start_model.parquet (P-4 regions): same rows, event_ID, station, phase, t_p1; t_tomodd may differ (reported:
  new minus old forward time by phase, the tracer change that P-4 absorbs).
* dt.ct (and dt_unperturbed.ct) may differ from OLD only by the self-pair blocks (# id id) that commit 53a3b868
  (2026-11-25, "no self-pairs in catalog differential times") removed: OLD minus exactly those blocks must equal the
  new file; summary.json dt_pairs / dt_data then differ by the removed blocks / lines. Inputs built before that fix
  (the <tile>_v2 P-4 regions of 2026-11-23) carry them; the P-4 table does not depend on dt.ct.
Writes <runs>/REGION/inputs/verify_vs_v042.json.
"""
import argparse
import filecmp
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from manifest import load_params  # noqa: E402

T = load_params()["tomodd"]
RUNS = Path(T["runs"])
OLD_ROOT = Path("/wd1/mdenolle_data/tomo_v1/b2_tomodd")


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def read_abs(path):
    rows, eid = [], None
    for ln in Path(path).read_text().splitlines():
        if ln.startswith("#"):
            eid = int(ln.split()[1])
        elif ln.strip():
            c, t, w, ph = ln.split()
            rows.append((eid, c, float(t), w, ph))
    return pd.DataFrame(rows, columns=["event_ID", "code", "t", "w", "phase"])


def dt_blocks(path):
    """dt.ct as [(header line, [observation lines])]."""
    out = []
    for ln in Path(path).read_text().splitlines():
        if ln.startswith("#"):
            out.append((ln, []))
        elif ln.strip():
            out[-1][1].append(ln)
    return out


def dt_minus_selfpairs(new, old):
    """(ok, removed blocks, removed lines): new == old without its self-pair blocks (# id id)."""
    a, b = dt_blocks(new), dt_blocks(old)
    selfp = [blk for blk in b if blk[0].split()[1] == blk[0].split()[2]]
    keep = [blk for blk in b if blk[0].split()[1] != blk[0].split()[2]]
    return a == keep, len(selfp), sum(len(blk[1]) for blk in selfp)


def q(s):
    s = pd.Series(s).dropna()
    if not len(s):
        return None
    return dict(n=int(len(s)), median=round(float(s.median()), 4), p05=round(float(s.quantile(0.05)), 4),
                p95=round(float(s.quantile(0.95)), 4), max_abs=round(float(s.abs().max()), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("region")
    ap.add_argument("--kind", required=True, choices=["p4", "tile", "r10"])
    ap.add_argument("--old-root", default=str(OLD_ROOT))
    ap.add_argument("--strict-start", action="store_true")
    a = ap.parse_args()
    reg = a.region
    old_reg = reg[:-4] if reg.endswith("_r10") else reg
    A, B = RUNS / reg / "inputs", Path(a.old_root) / old_reg / "inputs"
    if A.resolve() == B.resolve():
        raise SystemExit(f"NEW and OLD are the same folder ({A}): the runs root must not be the v0.4.2 root")
    nf = (A / "absolute_unperturbed.dat").exists()
    absf = "absolute_unperturbed.dat" if nf else "absolute.dat"
    problems, res = [], {}

    def same(f, required=True):
        if not (A / f).exists() or not (B / f).exists():
            if required or (A / f).exists() != (B / f).exists():
                problems.append(f"{f}: missing (new {(A / f).exists()}, old {(B / f).exists()})")
            return None
        ok = filecmp.cmp(A / f, B / f, shallow=False)
        res[f] = dict(identical=ok, md5_new=md5(A / f), md5_old=md5(B / f))
        if not ok:
            problems.append(f"{f} differs")
        return ok

    for f in ("event.dat", "station.dat", "station_codes.csv", "events.csv", "forward.json"):
        same(f)
    selfpairs = None
    for f in (["dt_unperturbed.ct", "dt.ct"] if nf else ["dt.ct"]):   # nf: same seed -> same perturbed file
        if same(f) is False:                            # only the 53a3b868 self-pair blocks may be missing
            ok, nb, nl = dt_minus_selfpairs(A / f, B / f)
            res[f].update(old_minus_selfpair_blocks_equals_new=ok, selfpair_blocks_removed=nb, selfpair_lines_removed=nl)
            if ok:
                problems.remove(f"{f} differs")
                selfpairs = (nb, nl)
    for f in ("surface.dat", "floor_check_events.csv"):
        same(f, required=False)
    if (A / "floor_check.json").exists() and (B / "floor_check.json").exists():   # path key names the runs root
        fa, fb = (json.loads((x / "floor_check.json").read_text()) for x in (A, B))
        dk = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
        res["floor_check.json"] = dict(differing_keys=dk)
        if set(dk) - ({"surface_dat", "region"} if a.kind == "r10" else {"surface_dat"}):
            problems.append(f"floor_check.json differs in {dk}")
    elif (A / "floor_check.json").exists() != (B / "floor_check.json").exists():
        problems.append("floor_check.json: missing on one side")
    if (A / "floor.json").exists() and (B / "floor.json").exists():
        fa, fb = (json.loads((x / "floor.json").read_text()) for x in (A, B))
        dk = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
        res["floor.json"] = dict(differing_keys=dk)
        if set(dk) - ({"inputs", "region"} if a.kind == "r10" else {"inputs"}):   # r10: region name too
            problems.append(f"floor.json differs in {dk}")
    sa, sb = (json.loads((x / "summary.json").read_text()) for x in (A, B))
    dk = sorted(k for k in set(sa) | set(sb) if sa.get(k) != sb.get(k))
    res["summary.json"] = dict(differing_keys=dk)
    allowed = {"region"} if a.kind == "r10" else set()
    if selfpairs and sb.get("dt_pairs", 0) - sa.get("dt_pairs", 0) == selfpairs[0] \
            and sb.get("dt_data", 0) - sa.get("dt_data", 0) == selfpairs[1]:
        allowed |= {"dt_pairs", "dt_data"}               # exactly the removed self-pair blocks and lines
    if set(dk) - allowed:
        problems.append(f"summary.json differs in {dk}")

    if a.kind == "r10":                                 # strict replay: the P-4 files byte-identical too
        for f in ("station_corr.csv", "picks_used.csv", "absolute.dat", "MOD"):
            same(f, required=f != "station_corr.csv")
        if nf:
            same("absolute_unperturbed.dat")
    # station_corr.csv
    ca, cb = pd.read_csv(A / "station_corr.csv"), pd.read_csv(B / "station_corr.csv")
    key = ["station", "phase"]
    m = cb.merge(ca, on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
    if (m._merge != "both").any():
        problems.append(f"station_corr.csv: station-phase sets differ ({m._merge.value_counts().to_dict()})")
    m = m[m._merge == "both"]
    for c in ("n", "is_obs", "code"):
        if not (m[f"{c}_old"] == m[f"{c}_new"]).all():
            problems.append(f"station_corr.csv: column {c} differs")
    m["dc"] = m.corr_s_new - m.corr_s_old
    res["station_corr_change_s"] = {f"{ph}_{cls}": q(m.dc[(m.phase == ph) & (m.is_obs_new == (cls == "obs"))])
                                    for ph in ("P", "S") for cls in ("obs", "land")}
    res["station_corr_change_s"]["all"] = q(m.dc)
    m[key + ["code_new", "is_obs_new", "n_new", "corr_s_old", "corr_s_new", "dc", "mad_s_old", "mad_s_new"]].rename(
        columns={"code_new": "code", "is_obs_new": "is_obs", "n_new": "n"}).to_csv(A / "station_corr_vs_v042.csv",
                                                                                   index=False)
    fw = json.loads((A / "forward.json").read_text())
    if a.kind == "tile":
        src = RUNS / fw["station_corr_from"] / "inputs" / "station_corr.csv"
        ok = src.exists() and filecmp.cmp(A / "station_corr.csv", src, shallow=False)
        res["station_corr_copied_from"] = dict(path=str(src), identical=ok)
        if not ok:
            problems.append(f"station_corr.csv is not the table of {src}")
    if reg == "margin_m0_v4nf":
        src = RUNS / "margin_m0_v4" / "inputs" / "station_corr.csv"
        ok = src.exists() and filecmp.cmp(A / "station_corr.csv", src, shallow=False)
        res["station_corr_equals_margin_m0_v4"] = ok
        if not ok:
            problems.append("margin_m0_v4nf station_corr.csv differs from margin_m0_v4's")
    # picks_used.csv
    pa, pb = pd.read_csv(A / "picks_used.csv"), pd.read_csv(B / "picks_used.csv")
    cols = [c for c in pb.columns if c not in ("station_corr_s", "tt_abs")]
    if list(pa.columns) != list(pb.columns) or len(pa) != len(pb) or not pa[cols].equals(pb[cols]):
        problems.append("picks_used.csv differs outside station_corr_s / tt_abs")
    d1 = (pa.tt_abs - (pa.tt + pa.station_corr_s)).abs().max()
    cs = ca.set_index(key).corr_s
    exp = pd.MultiIndex.from_frame(pa[key]).map(cs).fillna(0.0).values
    d2 = float(np.abs(pa.station_corr_s.values - exp).max())
    res["picks_used.csv"] = dict(max_abs_ttabs_minus_tt_plus_c=float(d1), max_abs_c_minus_table=d2,
                                 dc_per_pick=q(pa.station_corr_s - pb.station_corr_s))
    if d1 > 1e-9 or d2 > 5.1e-5:
        problems.append(f"picks_used.csv: tt_abs / station_corr_s inconsistent ({d1:.2e}, {d2:.2e})")
    # absolute.dat
    xa, xb = read_abs(A / absf), read_abs(B / absf)
    if len(xa) != len(xb) or not (xa[["event_ID", "code", "w", "phase"]].values == xb[["event_ID", "code", "w", "phase"]].values).all():
        problems.append(f"{absf}: events, codes, weights or phases differ from OLD")
    else:
        pu = pa.sort_values("event_ID", kind="stable").reset_index(drop=True)
        same_order = (pu.event_ID.values == xa.event_ID.values).all() and (pu.code.values == xa.code.values).all()
        dt = np.abs(xa.t.values - pu.tt_abs.values) if same_order else np.array([np.inf])
        res[absf] = dict(order_matches_picks_used=bool(same_order), max_abs_time_minus_tt_abs=float(dt.max()),
                         time_change=q(xa.t - xb.t), identical=filecmp.cmp(A / absf, B / absf, shallow=False))
        if not same_order or dt.max() > 5.1e-5:
            problems.append(f"{absf}: times are not tt_abs rounded to 4 decimals")
    if nf:
        pa_, pb_ = read_abs(A / "absolute.dat"), read_abs(B / "absolute.dat")
        dn = (pa_.t - xa.t) - (pb_.t - xb.t)
        res["noise_perturbation_new_minus_old_max_abs_s"] = float(dn.abs().max())
        if dn.abs().max() > 2e-6:
            problems.append("noise perturbation differs from v0.4.2's (seed?)")
    # MOD and start_model.npz
    strict = a.kind in ("p4", "r10") or a.strict_start
    la, lb = (A / "MOD").read_text().splitlines(), (B / "MOD").read_text().splitlines()
    res["MOD"] = dict(identical=la == lb, header_identical=la[:4] == lb[:4], lines=[len(la), len(lb)])
    if la[:4] != lb[:4] or len(la) != len(lb):
        problems.append("MOD node header or size differs")
    elif strict and la != lb:
        problems.append("MOD differs (start model must be v0.4.2's)")
    za, zb = np.load(A / "start_model.npz"), np.load(B / "start_model.npz")
    for c in ("lon", "lat", "z"):
        if not np.array_equal(za[c], zb[c]):
            problems.append(f"start_model.npz {c} differs")
    dvp, dr = za["vp"] - zb["vp"], za["vpvs"] - zb["vpvs"]
    res["start_model.npz"] = dict(vp_identical=bool(np.array_equal(za["vp"], zb["vp"])),
                                  vpvs_identical=bool(np.array_equal(za["vpvs"], zb["vpvs"])),
                                  max_abs_dvp_kms=round(float(np.abs(dvp).max()), 4),
                                  rms_dvp_kms=round(float(np.sqrt((dvp ** 2).mean())), 4),
                                  max_abs_dvpvs=round(float(np.abs(dr).max()), 4),
                                  vp_range_new=[round(float(za["vp"].min()), 3), round(float(za["vp"].max()), 3)],
                                  vpvs_range_new=[round(float(za["vpvs"].min()), 4), round(float(za["vpvs"].max()), 4)],
                                  nan_new=int(np.isnan(za["vp"]).sum() + np.isnan(za["vpvs"]).sum()))
    if strict and not (res["start_model.npz"]["vp_identical"] and res["start_model.npz"]["vpvs_identical"]):
        problems.append("start_model.npz velocities differ (start model must be v0.4.2's)")
    if res["start_model.npz"]["nan_new"]:
        problems.append("start_model.npz has NaN")
    # forward_start_model.parquet (P-4 regions)
    if (B / "forward_start_model.parquet").exists() or (A / "forward_start_model.parquet").exists():
        if not ((A / "forward_start_model.parquet").exists() and (B / "forward_start_model.parquet").exists()):
            problems.append("forward_start_model.parquet missing on one side")
        else:
            fa_, fb_ = pd.read_parquet(A / "forward_start_model.parquet"), pd.read_parquet(B / "forward_start_model.parquet")
            k = ["event_ID", "station", "phase", "t_p1"]
            if len(fa_) != len(fb_) or not fa_[k].equals(fb_[k]):
                problems.append("forward_start_model.parquet rows differ")
            else:
                dtt = fa_.t_tomodd - fb_.t_tomodd
                res["forward_t_tomodd_new_minus_old_s"] = {ph: q(dtt[fa_.phase == ph]) for ph in ("P", "S")}
                res["forward_t_tomodd_nan_new"] = int(fa_.t_tomodd.isna().sum())
                if fa_.t_tomodd.isna().sum() > fb_.t_tomodd.isna().sum():
                    problems.append("forward_start_model.parquet: more missing forward times than v0.4.2")
    out = dict(region=reg, old=str(B), kind=a.kind, strict_start=strict, noise_floor_region=nf, runs=str(RUNS),
               files=res, problems=problems)
    (A / "verify_vs_v042.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
