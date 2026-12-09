"""D1 step 4b: which arrivals drive the per-event depth shift? The d04 depth fit (z_ref + dz on the reference epicentre,
free origin time, L1, z >= v0.5.2 solid top) repeated on subsets of each event's arrivals:
  near   arrivals within 70 km only (needs >= 4)            -> the near-OBS lateness
  far    arrivals at 70 km or more only (needs >= 4)        -> the long-path pattern (far S early)
  noS70  every P, and S only within 70 km                   -> the all-station fit without the far S
  P70    P only within 70 km plus every land P               -> P-only near constraint
Writes WORK/fits_split.parquet and RES/tables/depth_shift_split.csv."""
import numpy as np
import pandas as pd

from common import RES, SIG, WORK
from d04_fits import fit_family


def main():
    rows = pd.read_parquet(WORK / "rows.parquet")
    TT = np.load(WORK / "tt_dz.npy").astype("f8"); DZ = np.load(WORK / "dz.npy")
    F = pd.read_parquet(WORK / "fits.parquet").set_index("key")
    R = pd.read_parquet(WORK / "resid.parquet", columns=["key", "sta", "pha"])
    keep = set(zip(R.key, R.sta, R.pha))
    rows = rows[[k in keep for k in zip(rows.key, rows.sta, rows.pha)]]
    out = []
    for key, g in rows.groupby("key"):
        if key not in F.index:
            continue
        e = F.loc[key]
        okz = (e.z_bsl + DZ) >= e.solid_top
        Tz = TT[g.index.values][:, okz]
        if okz.sum() < 3 or not np.isfinite(Tz).all():
            continue
        t = g.t_obs.values; w = 1.0 / g.pha.map(SIG).values; ph = g.pha.values; ep = g.epi_km.values; land = (g.cls == "land").values
        dzv = DZ[okz]; rec = dict(key=key)
        for name, m in [("near", ep < 70), ("far", ep >= 70), ("noS70", (ph == "P") | (ep < 70)), ("P70", (ph == "P") & ((ep < 70) | land))]:
            if m.sum() >= 4 and (ep[m] < 70).any() if name != "far" else m.sum() >= 4:
                j, _, _ = fit_family(t[m], Tz[m], w[m])
                rec[f"dz_{name}"] = dzv[j]; rec[f"{name}_at_bound"] = bool(j in (0, len(dzv) - 1)); rec[f"n_{name}"] = int(m.sum())
        out.append(rec)
    S = pd.DataFrame(out).set_index("key").join(F[["reg", "group", "dz_all"]], how="left")
    S.reset_index().to_parquet(WORK / "fits_split.parquet")
    regs = ["Nootka-Explorer", "WA/OR margin", "Blanco", "Gorda/Mendocino"]
    T = []
    for keys, g in list(S[S.reg.isin(regs)].groupby(["reg", "group"])) + [((r, "all"), S[S.reg == r]) for r in regs]:
        row = dict(reg=keys[0], group=keys[1])
        for c in ["dz_all", "dz_near", "dz_far", "dz_noS70", "dz_P70"]:
            row[f"{c}_n"] = int(g[c].notna().sum()); row[f"{c}_med"] = g[c].median()
            row[f"{c}_p25"] = g[c].quantile(.25); row[f"{c}_p75"] = g[c].quantile(.75)
        T.append(row)
    pd.DataFrame(T).round(2).to_csv(RES / "tables" / "depth_shift_split.csv", index=False)
    print(pd.DataFrame(T)[["reg", "group", "dz_all_n", "dz_all_med", "dz_near_n", "dz_near_med", "dz_far_n", "dz_far_med", "dz_noS70_med", "dz_P70_n", "dz_P70_med"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
