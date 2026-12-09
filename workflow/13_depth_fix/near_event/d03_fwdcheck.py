"""D1 step 3 (rule G6): check the 1D solver used by the model swap before using it.

Solver under test: seismo_agents.locate1d.tt_table (exact flat layered first arrivals, direct and head waves; gradients
as 0.1 km constant layers; Earth-flattening on) read through the same bilinear (depth, distance) table lookup that
d05 uses (source-depth step 0.25 km, distance step 1 km).
Independent reference: TauP (ObsPy), spherical, gradient layers exact, first arrival over p, P, Pn / s, S, Sn.
Model: SeaJade start model of Hutchinson et al. 2023 (Spence et al. 1985 line; linear between nodes; Vp/Vs 1.73), top
moved to depth 0, ak135 below 60 km. Rays: sources 2, 5, 8, 12, 18, 25 km below the top; distances 2-300 km; receiver
at the top.
Writes RES/checks/forward/{candidate,reference}.csv; then run `seismo forward compare` (see README)."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/mdenolle/wt_agents_v1/plugins/seismo-agents/lib")
from seismo_agents.locate1d import model_from_frame, tt_table  # noqa: E402

from common import LIT, RES  # noqa: E402

OUT = RES / "checks" / "forward"
ZS = np.array([2.0, 5.0, 8.0, 12.0, 18.0, 25.0])
X = np.r_[2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 70.0, 90.0, 110.0, 150.0, 200.0, 250.0, 300.0]
ZG = np.arange(0.0, 60.01, 0.25); XG = np.arange(0.0, 400.01, 1.0)


def sj_model():
    m = pd.read_csv(LIT / "nootka_explorer_models.csv")
    m = m[m.paper_key == "hutchinson2023_seajade_start"].copy()
    m["depth_km"] = m.layer_top_km - m.layer_top_km.min()
    return m[["depth_km", "vp_kms", "vs_kms"]].rename(columns=dict(vp_kms="vp", vs_kms="vs")).astype(float)


def lookup(tab, zs, x):
    i = np.clip(np.searchsorted(ZG, zs) - 1, 0, len(ZG) - 2); j = np.clip(np.searchsorted(XG, x) - 1, 0, len(XG) - 2)
    a = (zs - ZG[i]) / (ZG[i + 1] - ZG[i]); b = (x - XG[j]) / (XG[j + 1] - XG[j])
    return (tab[i, j] * (1 - a) * (1 - b) + tab[i + 1, j] * a * (1 - b) + tab[i, j + 1] * (1 - a) * b + tab[i + 1, j + 1] * a * b)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = sj_model()
    m60 = m[m.depth_km <= 60]
    rows_c = []
    for ph in ("P", "S"):
        mod = model_from_frame(m60, ph, interp="linear", dz=0.1, z_bottom=70.0)
        tab = tt_table(mod, ZG, 0.0, XG, flatten=True)
        for zs in ZS:
            for x in X:
                rows_c.append(dict(phase=ph, source_depth_km=zs, receiver_depth_km=0.0, distance_km=x, time_s=float(lookup(tab, zs, x))))
    pd.DataFrame(rows_c).to_csv(OUT / "candidate.csv", index=False)
    # TauP reference: .nd file = model (top at 0) above ak135 from 60 km
    from obspy.taup import TauPyModel
    from obspy.taup.taup_create import build_taup_model
    from obspy.taup.velocity_model import VelocityModel
    ak = VelocityModel.read_velocity_file(str(Path(__import__("obspy").__file__).parent / "taup" / "data" / "ak135.tvel"))
    lay = ak.layers
    with tempfile.TemporaryDirectory() as td:
        nd = Path(td) / "sjak.nd"
        L = []
        for z, vp, vs in m60.itertuples(index=False):
            L.append(f"{z:.3f} {vp:.4f} {vs:.4f} 2.7")
        # continue at 60 km with the last value, then ak135 below its first depth > 60 km
        L.append(f"60.000 {m60.vp.iloc[-1]:.4f} {m60.vs.iloc[-1]:.4f} 3.3")
        prev = None
        for l in lay:
            if l["bot_depth"] <= 120.0:
                continue
            top = (round(float(l["top_depth"]), 3), round(float(l["top_p_velocity"]), 4), round(float(l["top_s_velocity"]), 4), round(float(l["top_density"]), 4))
            bot = (round(float(l["bot_depth"]), 3), round(float(l["bot_p_velocity"]), 4), round(float(l["bot_s_velocity"]), 4), round(float(l["bot_density"]), 4))
            if top[0] < 120.0:
                continue
            if top != prev:
                L.append("%.3f %.4f %.4f %.4f" % top)
            L.append("%.3f %.4f %.4f %.4f" % bot); prev = bot
        final = []
        done_m = done_oc = done_ic = False
        for s_ in L:
            z = float(s_.split()[0]); vs_ = float(s_.split()[2])
            if not done_m and z >= 60.0:
                final.append("mantle"); done_m = True
            if not done_oc and z >= 2891.0 and vs_ == 0.0:
                final.append("outer-core"); done_oc = True
            if not done_ic and done_oc and z >= 5150.0 and vs_ > 0.0:
                final.append("inner-core"); done_ic = True
            final.append(s_)
        nd.write_text("\n".join(final) + "\n")
        build_taup_model(str(nd), output_folder=td, verbose=False)
        tm = TauPyModel(model=str(Path(td) / "sjak.npz"))
        rows_r = []
        for ph, plist in (("P", ["p", "P", "Pn", "Pg"]), ("S", ["s", "S", "Sn", "Sg"])):
            for zs in ZS:
                for x in X:
                    arr = tm.get_travel_times(source_depth_in_km=float(zs), distance_in_degree=float(x) / 111.19493, phase_list=plist)
                    t = min([a.time for a in arr]) if arr else np.nan
                    rows_r.append(dict(phase=ph, source_depth_km=zs, receiver_depth_km=0.0, distance_km=x, time_s=t))
    pd.DataFrame(rows_r).to_csv(OUT / "reference.csv", index=False)
    print("wrote", OUT / "candidate.csv", OUT / "reference.csv")


if __name__ == "__main__":
    main()
