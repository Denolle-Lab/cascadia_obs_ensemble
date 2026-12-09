"""D1 revision (VD1-A, EL-119): spatial block-bootstrap intervals for the headline cells.

Events are correlated in space (shared paths, shared stations), so the event bootstrap of d07 is too narrow. Here the
resampling unit is a 25 km x 25 km cell of the reference epicentre (projected rx, ry), as in VD1-A. Statistic per cell
(region x station class x phase x distance bin): median over events of the per-event median residual, before (r_conv)
and after the per-event depth shift (r_dz_all). 500 draws per seed, seeds 1, 2, 3; the interval is the 2.5-97.5
percentile of the pooled draws, and the seed spread of the bootstrap median is reported.
Writes RES/tables/pattern_block_bootstrap.csv."""
import numpy as np
import pandas as pd

from common import RES, WORK

T = RES / "tables"
REGS = ["Nootka-Explorer", "WA/OR margin", "Blanco", "Gorda/Mendocino"]
BINS = [0, 30, 70, 150, 1e4]; BL = ["0-30", "30-70", "70-150", ">=150"]
CELL = 25.0; NB = 500; SEEDS = (1, 2, 3)


def main():
    R = pd.read_parquet(WORK / "resid.parquet", columns=["key", "sta", "pha", "cls", "epi_km", "r_conv", "r_dz_all", "reg"])
    F = pd.read_parquet(WORK / "fits.parquet", columns=["key", "rx", "ry"])
    R = R[R.reg.isin(REGS) & R.cls.isin(["deep", "shelfslope", "land"])].merge(F, on="key")
    R["db"] = pd.cut(R.epi_km, BINS, labels=BL, right=False)
    R["blk"] = (np.floor(R.rx / CELL).astype(int).astype(str) + "_" + np.floor(R.ry / CELL).astype(int).astype(str))
    out = []
    for (reg, cl, ph, db), g in R.groupby(["reg", "cls", "pha", "db"], observed=True):
        ev = g.groupby("key").agg(blk=("blk", "first"), a=("r_conv", "median"), b=("r_dz_all", "median"))
        if len(ev) < 5:
            continue
        blocks = ev.groupby("blk")
        bl = list(blocks.groups.keys()); idx = [blocks.get_group(k) for k in bl]
        row = dict(reg=reg, cls=cl, pha=ph, db=db, n_ev=len(ev), n_blocks=len(bl), n_sta=g.sta.nunique(),
                   med=ev.a.median(), med_after_dz=ev.b.median())
        for col, lab in [("a", ""), ("b", "_after_dz")]:
            draws, seedmed = [], []
            for s in SEEDS:
                rng = np.random.default_rng(s)
                d = []
                for _ in range(NB):
                    pick = rng.integers(0, len(bl), len(bl))
                    d.append(np.median(np.concatenate([idx[i][col].values for i in pick])))
                draws += d; seedmed.append(np.median(d))
            row[f"lo{lab}"] = np.percentile(draws, 2.5); row[f"hi{lab}"] = np.percentile(draws, 97.5)
            row[f"seed_spread{lab}"] = max(seedmed) - min(seedmed)
        out.append(row)
    O = pd.DataFrame(out)
    O.round(3).to_csv(T / "pattern_block_bootstrap.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    print(O[O.cls != "land"].round(2).to_string())


if __name__ == "__main__":
    main()
