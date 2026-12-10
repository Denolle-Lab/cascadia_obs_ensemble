"""Q9A step 2 stage a, V1 (DRAFT/TEST RUN, region config not signed off): 1-D validation of VF2b-C's ray shooting in
one land column (RULES_q9a2.md section 6), before any station is scored.

Column: the production 0.5 km field at the station's grid position (trilinear at cell centres), fluid cells replaced by
the shallowest rock value (rock continued up, as vfc_field.continue_rock), unflattened (v = v' exp(-z'/R)); nodes every
0.5 km in true depth starting at -4.5037 km (so that neither the sensor nor a source sits on a 0.01 km layer interface
of the exact code: rule P-DF3), linear between nodes, constant above and below.
Variants: lvz (as is) and mono (running maximum + 0.002 /km; TauP's builder rejects low-velocity zones).
Frames: 'real' (true depth below sea level, receiver = the sensor at its negative depth) and 'shift' (depth below the
sensor; mono only; for TauP, whose surface is the sensor).
Mine: laterally homogeneous section in the flattened frame (dh 0.25, dz' 0.1 km, z' -5..80 km as production), shot from
the sensor, receivers at (distance, source depth). Exact: seismo forward reference --interp linear --layer-dz 0.01
--flatten. TauP: obspy (spherical Earth), mono, shift frame.
Usage: python q9a2_valid.py --config CONFIG
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q9a2_common as C  # noqa: E402

RUN = "DRAFT/TEST RUN, region config not signed off"


def column(F, sta, cfg):
    g = F.read_hdr(C.served_grids(sta)["P"]["root"])
    sx, sy = g["sx"], g["sy"]
    zf_c = F.Z0 + 0.25 + 0.5 * np.arange(F.SHAPES[0.5][2])
    col = {}
    for ph in "PS":
        b = F.block(0.5, ph, sx, sx, sy, sy)
        col[ph] = np.asarray(F.trilin_block(b, np.full(zf_c.size, sx), np.full(zf_c.size, sy), zf_c), float)
    rock = np.nonzero(col["P"] >= 1.6)[0]
    k = rock[0]
    nfill = int(k)
    for ph in "PS":
        col[ph][:k] = col[ph][k]
    vt = {ph: col[ph] * np.exp(-zf_c / F.RE) for ph in "PS"}
    return sx, sy, F.unflat(zf_c), vt, nfill, float(F.unflat(zf_c[k]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    F, S, _ = C.import_vfc()
    V = cfg["valid"]
    sta = V["station"]
    out = Path(cfg["scr"]) / "work" / "valid"
    out.mkdir(parents=True, exist_ok=True)
    t0 = C.cpu_self()
    pl = pd.read_csv(cfg["placement_csv"]).set_index("sta").loc[sta]
    z_sens = float(pl.z_meta)
    sx, sy, zt_c, vt_c, nfill, z_rock = column(F, sta, cfg)
    zn = -4.5037 + 0.5 * np.arange(int((79.0 + 4.5037) / 0.5) + 1)
    vn0 = {ph: np.interp(zn, zt_c, vt_c[ph]) for ph in "PS"}
    xs = np.asarray(V["distances_km"], float)
    zs = np.asarray(V["source_depths_km"], float)
    rows = []
    for var in ("lvz", "mono"):
        vn = vn0 if var == "lvz" else {ph: np.maximum.accumulate(vn0[ph]) + 0.002 * (zn - zn[0]) for ph in "PS"}
        frames = ("real",) if var == "lvz" else ("real", "shift")
        for fr in frames:
            dz0 = 0.0 if fr == "real" else z_sens          # shift: depth below the sensor
            mdl = pd.DataFrame(dict(depth_km=np.round(zn - dz0, 6), vp=vn["P"], vs=vn["S"]))
            tag = f"{var}_{fr}"
            mdl.to_csv(out / f"model_{tag}.csv", index=False)
            zr = z_sens - dz0
            geo = pd.DataFrame([dict(phase=ph, source_depth_km=round(z - dz0, 6), receiver_depth_km=round(zr, 6),
                                     distance_km=x) for ph in "PS" for z in zs for x in xs])
            geo.to_csv(out / f"geometry_{tag}.csv", index=False)
            r = subprocess.run([cfg["seismo"], "forward", "reference", "--model", str(out / f"model_{tag}.csv"),
                                "--geometry", str(out / f"geometry_{tag}.csv"), "--interp", "linear", "--layer-dz",
                                "0.01", "--flatten", "--out", str(out / f"ref_{tag}.csv")], capture_output=True,
                               text=True)
            (out / f"ref_{tag}.log").write_text(r.stdout + r.stderr)
            if r.returncode != 0:
                raise SystemExit(f"seismo forward reference failed ({tag}): {r.stderr[-300:]}")
            ref = pd.read_csv(out / f"ref_{tag}.csv")
            # mine
            zfn = np.arange(-5.0, 80.0 + 1e-9, 0.1)
            hn = np.arange(-5.0, xs.max() + 10.0 + 1e-9, 0.25)
            for ph in "PS":
                v = np.interp(F.unflat(zfn), zn - dz0, vn[ph])     # true velocity at the (frame) true depth of z'
                vf = v * np.exp(zfn / F.RE)
                sec = S.Section(hn[0], zfn[0], 0.25, 0.1, np.broadcast_to(vf, (hn.size, zfn.size)))
                rec = [(x, float(F.flat(z - dz0))) for z in zs for x in xs]
                tc = C.cpu_self()
                T, nb, nr = S.first_arrivals_adaptive(sec, 0.0, float(F.flat(zr)), rec, ds=cfg["shoot"]["ds"],
                                                      n0=cfg["shoot"]["n0"], amin=cfg["shoot"]["amin"],
                                                      amax=cfg["shoot"]["amax"])
                cpu = C.cpu_self() - tc
                for (x, _), z, t, n in zip(rec, np.repeat(zs, xs.size), T, nb):
                    rows.append(dict(variant=var, frame=fr, phase=ph, source_depth_km=round(z - dz0, 6),
                                     receiver_depth_km=round(zr, 6), distance_km=x, mine=t, branches=n, nrays=nr,
                                     cpu_s_shot=round(cpu, 1)))
            C.log(tag, "done")
    d = pd.DataFrame(rows)
    refs = []
    for tag in ("lvz_real", "mono_real", "mono_shift"):
        r = pd.read_csv(out / f"ref_{tag}.csv")
        v, f = tag.split("_")
        r["variant"], r["frame"] = v, f
        refs.append(r)
    ref = pd.concat(refs, ignore_index=True)
    keys = ["variant", "frame", "phase", "source_depth_km", "distance_km"]
    for k in ("source_depth_km", "distance_km"):
        d[k] = d[k].round(4)
        ref[k] = ref[k].round(4)
    d = d.merge(ref[keys + ["time_s", "wave"]], on=keys, how="left")
    # TauP (mono, shift frame)
    d["taup"] = np.nan
    try:
        from obspy.taup import TauPyModel
        from obspy.taup.taup_create import build_taup_model
        import obspy
        mdl = pd.read_csv(out / "model_mono_shift.csv")
        z = mdl.depth_km.to_numpy(); vp = mdl.vp.to_numpy(); vs = mdl.vs.to_numpy()
        keep = z > 0
        zz = np.r_[0.0, z[keep]]
        vpp = np.r_[np.interp(0.0, z, vp), vp[keep]]
        vss = np.r_[np.interp(0.0, z, vs), vs[keep]]
        ak = Path(obspy.__file__).parent / "taup" / "data" / "ak135.tvel"
        akl = [l.split() for l in ak.read_text().splitlines()[2:] if l.strip()]
        lines = [f"{a:.4f} {b:.4f} {c:.4f} 3.0" for a, b, c in zip(zz, vpp, vss)]
        lines += ["mantle", f"{zz[-1] + 1:.4f} {vpp[-1]:.4f} {vss[-1]:.4f} 3.3", f"120.0000 {vpp[-1]:.4f} {vss[-1]:.4f} 3.3"]
        seen_oc = seen_ic = False
        for l in akl:
            zz_, p_, s_, r_ = map(float, l[:4])
            if zz_ <= 120.0:
                continue
            if not seen_oc and s_ == 0.0:
                lines.append("outer-core"); seen_oc = True
            if seen_oc and not seen_ic and s_ > 0.0 and zz_ > 3000:
                lines.append("inner-core"); seen_ic = True
            lines.append(f"{zz_:.3f} {p_:.4f} {s_:.4f} {r_:.4f}")
        nd = out / "q9a2_col.nd"
        nd.write_text("\n".join(lines) + "\n")
        build_taup_model(str(nd), output_folder=str(out), verbose=False)
        tm = TauPyModel(model=str(out / "q9a2_col.npz"))
        m = (d.variant == "mono") & (d.frame == "shift")
        for i in np.nonzero(m.to_numpy())[0]:
            r = d.iloc[i]
            arr = tm.get_travel_times(source_depth_in_km=float(r.source_depth_km),
                                      distance_in_degree=float(np.degrees(r.distance_km / F.RE)),
                                      receiver_depth_in_km=0.0, phase_list=["p", "P"] if r.phase == "P" else ["s", "S"])
            d.iloc[i, d.columns.get_loc("taup")] = min(x.time for x in arr) if arr else np.nan
        taup_note = "ok"
    except Exception as e:  # reported, never a pass
        taup_note = "TauP failed: " + repr(e)[:300]
    d["mine_minus_ref"] = d.mine - d.time_s
    d["mine_minus_taup"] = d.mine - d.taup
    d["taup_minus_ref"] = d.taup - d.time_s
    d["run"] = RUN
    tabs = Path(cfg["out"]) / "tables" / "validation"
    tabs.mkdir(parents=True, exist_ok=True)
    d.to_csv(tabs / "valid_rows.csv", index=False, float_format="%.6f")
    V1 = cfg["valid"]
    summ = []
    for (var, fr, ph), g in d.groupby(["variant", "frame", "phase"]):
        for c in ("mine_minus_ref", "mine_minus_taup", "taup_minus_ref"):
            x = g[c].to_numpy(float)
            if c != "mine_minus_ref" and fr != "shift":
                continue
            fin = np.isfinite(x)
            n_miss = int((~fin).sum())
            med = float(np.median(x[fin])) if fin.any() else np.nan
            mx = float(np.abs(x[fin]).max()) if fin.any() else np.nan
            ok = (fin.any() and abs(med) <= V1["pass_median_s"] and mx <= V1["pass_max_s"]
                  and n_miss <= 0.1 * x.size)
            summ.append(dict(variant=var, frame=fr, phase=ph, diff=c, n=int(fin.sum()), missing=n_miss,
                             median=round(med, 6), maxabs=round(mx, 6),
                             verdict=("n/a" if c == "taup_minus_ref" else ("pass" if ok else "fail")), run=RUN))
    summ = pd.DataFrame(summ)
    summ.to_csv(tabs / "valid_summary.csv", index=False)
    verdict = "pass" if (summ[summ.verdict != "n/a"].verdict == "pass").all() and taup_note == "ok" else "fail"
    C.json_dump(dict(check="V1 1-D validation", station_column=sta, sx=sx, sy=sy, sensor_depth_km=z_sens,
                     first_rock_cell_true_km=z_rock, fluid_cells_filled=nfill, taup=taup_note, verdict=verdict,
                     cpu_s=round(C.cpu_self() - t0, 1), maxrss_gib=round(C.maxrss_gib(), 2), run=RUN),
                Path(cfg["out"]) / "checks" / "v1_validation.json")
    pd.set_option("display.width", 220)
    print(summ.to_string(index=False))
    print(d[(d.variant == "lvz")].groupby(["phase", "distance_km"]).mine_minus_ref.agg(["median", "max", "min"]))
    print("V1", verdict, "cpu", round(C.cpu_self() - t0, 1))


if __name__ == "__main__":
    main()
