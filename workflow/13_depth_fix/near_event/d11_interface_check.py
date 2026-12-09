"""D1 step 11: does the locate1d interface case bias the swap tables? (B1 report, unverified; VB1-A checking)

Reported behaviour: seismo_agents.locate1d._heads keeps only interfaces strictly below max(zs, zr)
(model.z_top > zdeep), and _direct limits the ray parameter to the layers inside [zr, zs]. A source exactly on an
interface therefore gets neither the head wave along that interface nor the grazing ray in the faster layer below.

For every swap table built by d05 (same model_from_frame arguments, same source grid ZG, Earth-flattening on):
  1. count the table rows whose flattened source depth equals a flattened layer top (k >= 1) exactly, and rows whose
     receiver depth does (bsl tables);
  2. recompute those rows with the source moved up by EPS = 1e-7 km (first-arrival time is continuous in source depth,
     so this is the on-interface time to ~1e-8 s) and report table minus nudged time;
  3. independent check: TauP (ObsPy) for the v0.5.2 Gorda/Mendocino median column (0.5 km steps) and StoneOT at
     on-interface and off-interface source depths: raw locate1d, nudged locate1d, TauP;
  4. write the corrected tables to WORK/swap_tables_fixed/ for a d05 rescore (SWAP_TABLES=swap_tables_fixed).
The plugin code is not changed here.
Writes RES/checks/locate1d_interface/{rows_on_interface.csv, table_bias.csv, taup_check.csv}."""
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/mdenolle/wt_agents_v1/plugins/seismo-agents/lib")
from seismo_agents.locate1d import _direct, _heads, flatten_depth, model_from_frame, tt_table  # noqa: E402

from common import RES, WORK  # noqa: E402
from d05_swap import XG, ZG, ZR  # noqa: E402

OUT = RES / "checks" / "locate1d_interface"
EPS = 1e-7
SPEC = {"SJ_bsl": ("linear", "bsl"), "SJ_hung": ("linear", "hung"), "NCSN_MEN": ("linear", "hung")}
NAMES = ["SJ_bsl", "SJ_hung", "MortonSPS", "Ren2023", "Kuna2020", "MortonJdF", "StoneSWT", "StoneOT", "PNSN_J1", "NCSN_MEN",
         "v052col_Nootka-Explorer", "v052col_Blanco", "v052col_WA-OR margin", "v052col_Gorda-Mendocino"]


def spec(name):
    return SPEC.get(name, ("step", "hung"))


def one(args):
    name, ph = args
    interp, datum = spec(name)
    df = pd.read_csv(WORK / f"model_{name}.csv")
    top = df.depth_km.min()
    if datum == "bsl":
        df = df.copy(); df["depth_km"] -= top
    mod = model_from_frame(df, ph, interp=interp, dz=0.1, z_bottom=90.0)
    fm = mod.flattened()
    zt = fm.z_top[1:]
    zrs = [0.0] if datum == "hung" else [zr - top for zr in ZR]
    tab = np.load(WORK / "swap_tables" / f"{name}_{ph}.npy")
    fixed = tab.copy()
    rows, bias = [], []
    zsf = flatten_depth(ZG)
    on = np.isin(zsf, zt)
    for kr, zr in enumerate(zrs):
        zrf = float(flatten_depth(zr))
        r_on = bool(np.isin(zrf, zt))
        rows.append(dict(model=name, phase=ph, zr_km=zr, n_rows=len(ZG), n_src_on_interface=int(on.sum()),
                         share_src_on_interface=on.mean(), receiver_on_interface=r_on,
                         n_src_within_1em9=int((np.abs(zsf[:, None] - zt[None, :]) < 1e-9).any(1).sum())))
        idx = np.nonzero(on)[0] if not r_on else np.arange(len(ZG))
        for i in idx:
            zs_n = zsf[i] - EPS if on[i] else zsf[i]
            zr_n = zrf - EPS if r_on and zrf > 0 else zrf
            t = np.minimum(_direct(fm, float(zs_n), zr_n, XG), _heads(fm, float(zs_n), zr_n, XG)[0])
            d = tab[kr, i] - t
            fixed[kr, i] = t
            for lo, hi in [(0, 30), (30, 70), (70, 150), (150, 500)]:
                m = (XG >= lo) & (XG < hi)
                bias.append(dict(model=name, phase=ph, zr_km=zr, zs_km=ZG[i], dist_bin=f"{lo}-{hi}",
                                 max_diff=np.nanmax(d[m]), med_diff=np.nanmedian(d[m]), min_diff=np.nanmin(d[m])))
    (WORK / "swap_tables_fixed").mkdir(exist_ok=True)
    np.save(WORK / "swap_tables_fixed" / f"{name}_{ph}.npy", fixed)
    return rows, bias


def taup_check():
    from obspy.taup import TauPyModel
    from obspy.taup.taup_create import build_taup_model
    from obspy.taup.velocity_model import VelocityModel
    ak = VelocityModel.read_velocity_file(str(Path(__import__("obspy").__file__).parent / "taup" / "data" / "ak135.tvel"))
    X = np.array([5.0, 10.0, 20.0, 30.0, 50.0, 70.0, 100.0, 150.0])
    out = []
    for name, zlist in [("v052col_Gorda-Mendocino", [4.0, 4.25, 10.0, 10.25, 15.0, 15.25, 20.0, 20.25]), ("StoneOT", [0.5, 0.75, 1.4, 4.7, 5.0])]:
        df = pd.read_csv(WORK / f"model_{name}.csv")
        for ph in ("P", "S"):
            mod = model_from_frame(df, ph, interp="step", dz=0.1, z_bottom=90.0)
            fm = mod.flattened()
            z, v = mod.z_top, mod.v
            L = []
            bot = 100.0
            for k in range(len(z)):
                zb = z[k + 1] if k + 1 < len(z) else bot
                vp, vs = (v[k], v[k] / 1.8) if ph == "P" else (v[k] * 1.8, v[k])
                L.append(f"{z[k]:.4f} {vp:.4f} {vs:.4f} 3.0"); L.append(f"{zb:.4f} {vp:.4f} {vs:.4f} 3.0")
            prev = None
            for l in ak.layers:
                if float(l["top_depth"]) < 120.0:
                    continue
                t_ = (float(l["top_depth"]), float(l["top_p_velocity"]), float(l["top_s_velocity"]), float(l["top_density"]))
                b_ = (float(l["bot_depth"]), float(l["bot_p_velocity"]), float(l["bot_s_velocity"]), float(l["bot_density"]))
                if t_ != prev:
                    L.append("%.3f %.4f %.4f %.4f" % t_)
                L.append("%.3f %.4f %.4f %.4f" % b_); prev = b_
            final, dm, doc, dic = [], False, False, False
            for s_ in L:
                zz, vs_ = float(s_.split()[0]), float(s_.split()[2])
                if not dm and zz >= 100.0:
                    final.append("mantle"); dm = True
                if not doc and zz >= 2891.0 and vs_ == 0.0:
                    final.append("outer-core"); doc = True
                if not dic and doc and zz >= 5150.0 and vs_ > 0.0:
                    final.append("inner-core"); dic = True
                final.append(s_)
            with tempfile.TemporaryDirectory() as td:
                nd = Path(td) / "m.nd"; nd.write_text("\n".join(final) + "\n")
                build_taup_model(str(nd), output_folder=td, verbose=False)
                tm = TauPyModel(model=str(Path(td) / "m.npz"))
                pl = ["p", "P", "Pn", "Pg"] if ph == "P" else ["s", "S", "Sn", "Sg"]
                for zs in zlist:
                    zf = float(flatten_depth(zs))
                    on = bool(np.isin(zf, fm.z_top[1:]))
                    raw = tt_table(mod, [zs], 0.0, X, flatten=True)[0]
                    nud = np.minimum(_direct(fm, zf - EPS, 0.0, X), _heads(fm, zf - EPS, 0.0, X)[0])
                    for xi, x in enumerate(X):
                        arr = tm.get_travel_times(source_depth_in_km=float(zs), distance_in_degree=float(x) / 111.19493, phase_list=pl)
                        tt = min([a.time for a in arr]) if arr else np.nan
                        out.append(dict(model=name, phase=ph, zs_km=zs, on_interface=on, distance_km=x, locate1d_raw=raw[xi],
                                        locate1d_nudged=nud[xi], taup=tt, raw_minus_taup=raw[xi] - tt, nudged_minus_taup=nud[xi] - tt))
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(n, ph) for n in NAMES for ph in ("P", "S")]
    with Pool(4) as p:
        res = p.map(one, jobs)
    rows = pd.DataFrame([r for a, _ in res for r in a]); bias = pd.DataFrame([b for _, a in res for b in a])
    rows.to_csv(OUT / "rows_on_interface.csv", index=False)
    bias.round(5).to_csv(OUT / "table_bias.csv", index=False)
    s = bias.groupby(["model", "phase", "dist_bin"]).agg(n_rows=("zs_km", "nunique"), max_diff=("max_diff", "max"),
                                                       p95_rowmax=("max_diff", lambda v: np.percentile(v, 95)), med=("med_diff", "median")).reset_index()
    s.round(4).to_csv(OUT / "table_bias_summary.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
    print(rows.groupby(["model", "phase"]).agg(share=("share_src_on_interface", "first"), n_on=("n_src_on_interface", "first"),
                                               recv_on=("receiver_on_interface", "sum")).to_string())
    print(s.round(3).to_string())
    T = taup_check()
    T.round(4).to_csv(OUT / "taup_check.csv", index=False)
    print(T.groupby(["model", "phase", "on_interface"])[["raw_minus_taup", "nudged_minus_taup"]].agg(["median", "min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
