"""D1 step 6 (candidate 5, picker): an independent OBS picker on the same arrivals.

For every OBS arrival of the reference events (WORK/rows.parquet), find the nearest PickBlue pick (QuakeScope 2026 OBS
catalogue, PhaseNet 'obs' weights; /wd1/mdenolle_data/picks_share/pickblue) of the same station and phase within
+-3.0 s of the production pick. dt = t_PickBlue - t_production. A picker that is late on large near-station arrivals
predicts dt < 0 that grows near the events and with magnitude; PickBlue residuals at the reference positions then
show less lateness than production residuals.
Writes WORK/pickblue_match.parquet (one row per OBS arrival: matched flag, dt, PickBlue max_prob)."""
import numpy as np
import pandas as pd

from common import WORK

PB = "/wd1/mdenolle_data/picks_share/pickblue/pickblue_picks_part{}.csv.gz"
WIN = 3.0


def main():
    rows = pd.read_parquet(WORK / "rows.parquet", columns=["key", "ID", "sta", "pha", "t_obs", "cls"])
    rows = rows[rows.cls != "land"].drop_duplicates(["ID", "sta", "pha"]).reset_index(drop=True)
    want = set(rows.sta)
    parts = []
    for k in range(1, 9):
        x = pd.read_csv(PB.format(k), usecols=["network", "station", "label", "pick_time", "max_prob"])
        x["sta"] = x.station.astype(str) + "." + x.network.astype(str)
        x = x[x.sta.isin(want)]
        x["t"] = pd.to_datetime(x.pick_time, format="ISO8601", utc=True).astype("int64") / 1e9
        parts.append(x[["sta", "label", "t", "max_prob"]])
        print("part", k, len(x), flush=True)
    P = pd.concat(parts, ignore_index=True).sort_values(["sta", "label", "t"])
    PG = {k: (g.t.values, g.max_prob.values) for k, g in P.groupby(["sta", "label"])}
    del P
    out = []
    for (sta, ph), g in rows.groupby(["sta", "pha"]):
        tt, pr = PG.get((sta, ph), (np.array([]), np.array([])))
        dt = np.full(len(g), np.nan); mp = np.full(len(g), np.nan)
        if len(tt):
            j = np.searchsorted(tt, g.t_obs.values)
            for c in (j - 1, j):
                ok = (c >= 0) & (c < len(tt))
                cc = np.clip(c, 0, len(tt) - 1)
                cand = np.where(ok, tt[cc] - g.t_obs.values, np.nan)
                better = np.isfinite(cand) & (~np.isfinite(dt) | (np.abs(cand) < np.abs(dt)))
                dt = np.where(better, cand, dt); mp = np.where(better, pr[cc], mp)
        o = g[["ID", "sta", "pha"]].copy(); o["dt_pb"] = np.where(np.abs(dt) <= WIN, dt, np.nan)
        o["pb_prob"] = np.where(np.abs(dt) <= WIN, mp, np.nan); o["pb_station_has_picks"] = len(tt) > 0
        out.append(o)
    O = pd.concat(out, ignore_index=True)
    print("OBS arrivals:", len(O), " station has PickBlue picks:", int(O.pb_station_has_picks.sum()),
          " matched within 3 s:", int(O.dt_pb.notna().sum()))
    O.to_parquet(WORK / "pickblue_match.parquet")


if __name__ == "__main__":
    main()
