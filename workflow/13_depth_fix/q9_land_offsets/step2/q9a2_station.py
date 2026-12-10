"""Q9A step 2 stage a (DRAFT/TEST RUN, region config not signed off): standard protocol for one land station
(RULES_q9a2.md sections 1, 3, 4): VF2b-C's 2-D ray shooting in the production 0.5 km field against the production grid
the tile t10_45 reads.

--part events : the 8 tile events (VF2b-C events8), P and S, shot from the sensor and from the production source depth;
                grid times read at the hypocentres (served grid, wide, fine). PRIVATE rows (hypocentres).
--part profile: synthetic points along the line from the production source toward the tile centroid (H list from the
                config, z' 5/15/25/40 km), P and S, shot from the sensor and from the production depth; not private.
--zbot Z      : section bottom (V4 bottom check uses 70; production 80).
Writes <scr>/work/stations/<STA>/{events_<STA>[_zbot<Z>]_PRIVATE.csv, profile_<STA>.csv, cpu_<part>[_zbot<Z>].json}.
Usage: python q9a2_station.py --config CONFIG --sta STA --part events|profile [--zbot 80]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q9a2_common as C  # noqa: E402

RUN = "DRAFT/TEST RUN, region config not signed off"


def grids(cfg, F, sta):
    sg = C.served_grids(sta)
    g = {}
    for ph in "PS":
        g[("prod", ph)] = F.time_grid(sg[ph]["root"])
        w = Path(cfg["wide_dir"]) / f"cascadia3d.{ph}.{sta}.time"
        g[("wide", ph)] = F.time_grid(w) if Path(f"{w}.hdr").exists() else None
        f = Path(cfg["fine_dir"]) / f"cascadia3d.{ph}.{sta}.time"
        g[("fine", ph)] = F.time_grid(f) if Path(f"{f}.hdr").exists() else None
    return sg, g


def read(F, gg, x, y, z):
    if gg is None:
        return np.full(np.size(x), np.nan)
    return F.interp_time(gg[0], gg[1], x, y, z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sta", required=True)
    ap.add_argument("--part", choices=["events", "profile"], required=True)
    ap.add_argument("--zbot", type=float, default=None)
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    F, S, VR = C.import_vfc()
    sh = cfg["shoot"]
    zbot = a.zbot if a.zbot is not None else sh["zf_bot"]
    tag = "" if a.zbot is None else f"_zbot{zbot:g}"
    sta = a.sta
    out = Path(cfg["scr"]) / "work" / "stations" / sta
    out.mkdir(parents=True, exist_ok=True)
    sg, g = grids(cfg, F, sta)
    hp, hs = g[("prod", "P")][0], g[("prod", "S")][0]
    assert abs(hp["sx"] - hs["sx"]) < 1e-9 and abs(hp["sz"] - hs["sz"]) < 1e-9
    sx, sy, z_prod = hp["sx"], hp["sy"], hp["sz"]
    for k, gg in g.items():
        if gg is not None:
            assert abs(gg[0]["sx"] - sx) < 1e-6 and abs(gg[0]["sy"] - sy) < 1e-6 and abs(gg[0]["sz"] - z_prod) < 1e-6, k
    pl = pd.read_csv(cfg["placement_csv"]).set_index("sta").loc[sta]
    z_sens = float(F.flat(pl.z_meta))
    cx, cy = cfg["tile_centroid_xy"]
    d_c = float(np.hypot(sx - cx, sy - cy))
    kw = dict(ds=sh["ds"], n0=sh["n0"], amin=sh["amin"], amax=sh["amax"])
    t0, w0 = C.cpu_self(), time.time()
    rows = []
    if a.part == "events":
        ev = C.tile_events()
        for _, r in ev.iterrows():
            te = C.cpu_self()
            secs, L, ncont = VR.section((sx, sy), (r.x, r.y), sh["dx_field"], cont=(sx, sy),
                                        cont_radius=sh["cont_radius_km"], zf_bot=zbot)
            for ph in "PS":
                T, nb, nr = {}, {}, 0
                for q, zst in (("sensor", z_sens), ("equal", z_prod)):
                    t_, nb_, nr_ = S.first_arrivals_adaptive(secs[ph], 0.0, zst, [(L, float(r.zf))], **kw)
                    T[q], nb[q] = float(t_[0]), int(nb_[0])
                    nr += nr_
                rows.append(dict(sta=sta, pid=r.pid, phase=ph, x=r.x, y=r.y, zf=r.zf, z_true=r.z_true, dist=L,
                                 z_sensor_flat=z_sens, z_prod_flat=z_prod, T_sensor=T["sensor"], T_equal=T["equal"],
                                 nb_sensor=nb["sensor"], nb_equal=nb["equal"], nrays=nr, cont_cells=ncont,
                                 grid_kind=sg[ph]["kind"],
                                 prod=read(F, g[("prod", ph)], r.x, r.y, r.zf)[0],
                                 wide=read(F, g[("wide", ph)], r.x, r.y, r.zf)[0],
                                 fine=read(F, g[("fine", ph)], r.x, r.y, r.zf)[0], zbot=zbot))
            C.log(sta, r.pid, round(L, 1), "cpu", round(C.cpu_self() - te, 1), "rss", round(C.maxrss_gib(), 2))
            pd.DataFrame(rows).to_csv(out / f"events_{sta}{tag}_PRIVATE.csv", index=False, float_format="%.6f")
    else:
        e = np.array([cx - sx, cy - sy]) / d_c
        H = C.profile_H(d_c)
        hmax = max(H)
        end = (sx + e[0] * hmax, sy + e[1] * hmax)
        secs, L, ncont = VR.section((sx, sy), end, sh["dx_field"], cont=(sx, sy), cont_radius=sh["cont_radius_km"],
                                    zf_bot=zbot)
        ZD = cfg["profile"]["zf"]
        rec = [(h, z) for h in H for z in ZD]
        for ph in "PS":
            for q, zst in (("sensor", z_sens), ("equal", z_prod)):
                tc = C.cpu_self()
                T, nb, nr = S.first_arrivals_adaptive(secs[ph], 0.0, zst, rec, **kw)
                cpu = C.cpu_self() - tc
                for (h, z), t, n in zip(rec, T, nb):
                    x, y = sx + e[0] * h, sy + e[1] * h
                    rows.append(dict(sta=sta, phase=ph, position=q, H=h, zf=z, mine=float(t), nb=int(n), nrays=nr,
                                     cpu_s_shot=round(cpu, 1), grid_kind=sg[ph]["kind"],
                                     prod_tile=read(F, g[("prod", ph)], x, y, z)[0],
                                     wide=read(F, g[("wide", ph)], x, y, z)[0],
                                     fine=read(F, g[("fine", ph)], x, y, z)[0], dist_c=d_c, zbot=zbot, run=RUN))
                C.log(sta, ph, q, "profile cpu", round(cpu, 1), "rays", nr)
        p = pd.DataFrame(rows)
        # grid for the profile: the served grid; fine-crop stations read the full fine grid, wide where it does not reach
        fine_served = p.grid_kind.str.startswith("fine")
        p["prod"] = np.where(fine_served, p.fine, p.wide)
        p["prod_src"] = np.where(fine_served, "fine", "wide")
        m = fine_served & ~np.isfinite(p.fine)
        p.loc[m, "prod"] = p.loc[m, "wide"]
        p.loc[m, "prod_src"] = "wide (fine does not reach)"
        p.to_csv(out / f"profile_{sta}{tag}.csv", index=False, float_format="%.6f")
    C.json_dump(dict(sta=sta, part=a.part, zbot=zbot, cpu_s=round(C.cpu_self() - t0, 1),
                     wall_s=round(time.time() - w0, 1), maxrss_gib=round(C.maxrss_gib(), 2), rows=len(rows),
                     dist_c=d_c, served={ph: sg[ph] for ph in "PS"}, run=RUN),
                out / f"cpu_{a.part}{tag}.json")
    C.log(sta, a.part, "done cpu", round(C.cpu_self() - t0, 1))


if __name__ == "__main__":
    main()
