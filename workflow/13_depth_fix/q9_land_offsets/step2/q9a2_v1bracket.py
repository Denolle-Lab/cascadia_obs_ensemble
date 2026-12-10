"""Q9A step 2 stage a, V1 diagnosis 2 (DRAFT/TEST RUN, region config not signed off; post hoc, after V1 failed): which
bracket gives VF2b-C's shooting time at the failing V1 rows. Same laterally homogeneous lvz section and settings as
q9a2_valid.py; the adaptive fan and bracket refinement of vfc_shoot.first_arrivals_adaptive are repeated here
(identical logic, instrumented) to report, per final bracket: the two rays' crossing depths on the receiver line, their
times, and the extrapolation distance |z_r - z| of the wavefront step T + u cos(i) (z_r - z). VF2b-C's code is not
changed; the run asserts that the instrumented time equals vfc_shoot's time for every row.
Usage: python q9a2_v1bracket.py --config CONFIG
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q9a2_common as C  # noqa: E402

RUN = "DRAFT/TEST RUN, region config not signed off"


def brackets(S, sec, hs, zs, H, zr, ds, n0, amin, amax, dz_tol=0.5, min_gap=1e-8, max_rounds=45, n_sub=8, passes=2,
             h_tol=5.0, lines=None):
    lines = np.unique(np.asarray(lines, float))
    ang = np.radians(np.linspace(amin, amax, n0))
    Z, TT, AA = S.trace(sec, hs, zs, ang, lines, ds)
    HE = S.trace.hend.copy()
    for _ in range(max_rounds):
        fin = np.isfinite(Z)
        flag = np.zeros(ang.size - 1, bool)
        for li in range(lines.size):
            z = Z[li]
            f = fin[li]
            flag |= (f[:-1] != f[1:]) | (f[:-1] & f[1:] & (np.abs(np.diff(np.where(f, z, 0.0))) > dz_tol))
        hl = np.minimum(HE, lines.max())
        flag |= (np.minimum(hl[:-1], hl[1:]) < lines.max() - 1e-6) & (np.abs(np.diff(hl)) > h_tol)
        flag &= np.diff(ang) > min_gap
        if not flag.any():
            break
        new = 0.5 * (ang[:-1][flag] + ang[1:][flag])
        Zn, Tn, An = S.trace(sec, hs, zs, new, lines, ds)
        HE = np.concatenate([HE, S.trace.hend])
        ang = np.concatenate([ang, new]); o = np.argsort(ang); ang = ang[o]; HE = HE[o]
        Z = np.concatenate([Z, Zn], 1)[:, o]; TT = np.concatenate([TT, Tn], 1)[:, o]
        AA = np.concatenate([AA, An], 1)[:, o]
    return lines, ang, Z, TT, AA


def per_receiver(S, sec, hs, zs, H, zr, ds, fan, n_sub=8, passes=2):
    lines, ang, Z, TT, AA = fan
    li = int(np.searchsorted(lines, H))
    z = Z[li]
    ok = np.isfinite(z[:-1]) & np.isfinite(z[1:]) & ((z[:-1] - zr) * (z[1:] - zr) <= 0)
    cand = [(ang[j], ang[j + 1], z[j], z[j + 1], TT[li, j], TT[li, j + 1], AA[li, j], AA[li, j + 1])
            for j in np.nonzero(ok)[0]]
    for p in range(passes):
        if not cand:
            break
        sub = np.concatenate([np.linspace(c[0], c[1], n_sub) for c in cand])
        Zs, Ts, As = S.trace(sec, hs, zs, sub, [H], ds)
        zz, tt, aa = (q[0].reshape(len(cand), n_sub) for q in (Zs, Ts, As))
        sub = sub.reshape(len(cand), n_sub)
        nc = []
        for b in range(len(cand)):
            zb = zz[b]
            okb = np.isfinite(zb[:-1]) & np.isfinite(zb[1:]) & ((zb[:-1] - zr) * (zb[1:] - zr) <= 0)
            for j in np.nonzero(okb)[0]:
                nc.append((sub[b, j], sub[b, j + 1], zz[b, j], zz[b, j + 1], tt[b, j], tt[b, j + 1], aa[b, j],
                           aa[b, j + 1]))
        if nc:
            cand = nc
    out = []
    for (a1, a2, za, zb_, ta, tb, aa_, ab) in cand:
        ua = sec.eval(np.array([H]), np.array([za]))[0][0]
        ub = sec.eval(np.array([H]), np.array([zb_]))[0][0]
        t1 = ta + ua * np.cos(aa_) * (zr - za)
        t2 = tb + ub * np.cos(ab) * (zr - zb_)
        out.append(dict(ang1_deg=np.degrees(a1), ang2_deg=np.degrees(a2), dang_deg=np.degrees(a2 - a1), z1=za, z2=zb_,
                        T1=ta, T2=tb, inc1_deg=np.degrees(aa_), inc2_deg=np.degrees(ab), ext1=t1, ext2=t2,
                        t=0.5 * (t1 + t2), dz_max=max(abs(zr - za), abs(zr - zb_))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    F, S, _ = C.import_vfc()
    sh = cfg["shoot"]
    w = Path(cfg["scr"]) / "work" / "valid"
    mdl = pd.read_csv(w / "model_lvz_real.csv")
    rows = pd.read_csv(Path(cfg["out"]) / "tables" / "validation" / "valid_rows.csv")
    rows = rows[(rows.variant == "lvz") & (rows.frame == "real") & (rows.distance_km >= 450)]
    zs_list = sorted(rows.source_depth_km.unique())
    xs = np.asarray(cfg["valid"]["distances_km"], float)
    zfn = np.arange(-5.0, 80.0 + 1e-9, 0.1)
    hn = np.arange(-5.0, xs.max() + 10.0 + 1e-9, 0.25)
    zr_sensor = float(rows.receiver_depth_km.iloc[0])
    res = []
    for ph in "PS":
        v = np.interp(F.unflat(zfn), mdl.depth_km.to_numpy(), mdl["vp" if ph == "P" else "vs"].to_numpy())
        sec = S.Section(hn[0], zfn[0], 0.25, 0.1, np.broadcast_to(v * np.exp(zfn / F.RE), (hn.size, zfn.size)))
        fan = brackets(S, sec, 0.0, float(F.flat(zr_sensor)), None, None, sh["ds"], sh["n0"], sh["amin"], sh["amax"],
                       lines=xs)
        for _, r in rows[rows.phase == ph].iterrows():
            zrec = float(F.flat(r.source_depth_km))
            br = per_receiver(S, sec, 0.0, float(F.flat(zr_sensor)), float(r.distance_km), zrec, sh["ds"], fan)
            best = min([b["t"] for b in br], default=np.nan)
            for k, b in enumerate(br):
                res.append(dict(phase=ph, source_depth_km=r.source_depth_km, distance_km=r.distance_km, bracket=k,
                                n_brackets=len(br), mine_logged=r.mine, mine_here=best, exact_ref=r.time_s,
                                **{kk: round(vv, 5) for kk, vv in b.items()}, run=RUN))
            if not br:
                res.append(dict(phase=ph, source_depth_km=r.source_depth_km, distance_km=r.distance_km, bracket=-1,
                                n_brackets=0, mine_logged=r.mine, mine_here=np.nan, exact_ref=r.time_s, run=RUN))
    D = pd.DataFrame(res)
    D.to_csv(Path(cfg["out"]) / "tables" / "validation" / "v1_diagnosis_brackets.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 250)
    print(D[["phase", "source_depth_km", "distance_km", "bracket", "n_brackets", "mine_logged", "mine_here",
             "exact_ref", "z1", "z2", "dang_deg", "T1", "T2", "t", "dz_max"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
