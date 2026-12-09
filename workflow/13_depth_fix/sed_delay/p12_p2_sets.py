"""P2 (track P, plan EL-110): station sets for the three P2 stages, from the P2 station table (p00_stations.csv).

- stage 1 (calibration): every OBS within --zhu-km (10 km) of a Zhu 2020 active-source site in the P-lit per-site
  table (P/lit/derived/persite_sdelay_cascadia.csv); each is paired with its nearest Zhu site.
- stage 2: every OBS whose setting is oceanic (sed_convert.Setting: seaward of the deformation front), stage-1 OBS
  included.
- stage 3: every OBS whose setting is forearc (shelf/slope and deep OBS landward of the front).
No station is dropped: every row of p00_stations.csv is in stage 2 or stage 3 (asserted). Rychert 2018 stations
(same table) are marked, not selected separately.

Outputs (in --out): stage1.csv, stage2.csv, stage3.csv, union.csv (p00 columns + setting, setting_note,
zhu_site, zhu_dist_km, rychert), p2_sets_summary.json.

Usage: python p12_p2_sets.py --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sed_convert import FRONT, Setting  # noqa: E402

LIT = "/wd1/mdenolle_data/paper_plan/distill/runs/cascadia/20261208-depth-fix/P/lit/derived/persite_sdelay_cascadia.csv"


def main():
    from obspy.geodetics import gps2dist_azimuth
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lit", default=LIT)
    ap.add_argument("--front", default=FRONT)
    ap.add_argument("--zhu-km", type=float, default=10.0)
    a = ap.parse_args()
    S = pd.read_csv(os.path.join(a.out, "p00_stations.csv"))
    L = pd.read_csv(a.lit)
    zh = L[L.source == "zhu2020"].reset_index(drop=True)
    ry = L[L.source == "rychert2018"]
    ry_keys = set(ry.site_or_station.astype(str) + "." + ry.net.astype(str))
    st = Setting(a.front)
    rows = []
    for s in S.itertuples():
        setting, lon_df, note = st(s.lat, s.lon, s.cls)
        dd = np.array([gps2dist_azimuth(s.lat, s.lon, z.lat, z.lon)[0] / 1e3 for z in zh.itertuples()])
        j = int(np.argmin(dd))
        rows.append(dict(setting=setting, setting_note=note, lon_deformation_front=lon_df,
                         zhu_site=zh.site_or_station.iloc[j] if dd[j] <= a.zhu_km else "",
                         zhu_dist_km=dd[j] if dd[j] <= a.zhu_km else np.nan,
                         rychert=s.sta in ry_keys))
    U = pd.concat([S, pd.DataFrame(rows)], axis=1)
    s1 = U[U.zhu_site != ""]
    s2 = U[U.setting == "oceanic"]
    s3 = U[U.setting == "forearc"]
    assert len(s2) + len(s3) == len(U), "a station is in neither stage 2 nor stage 3"
    for name, d in (("stage1", s1), ("stage2", s2), ("stage3", s3), ("union", U)):
        d.to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
    summ = dict(n_stations=len(U), stage1=len(s1), stage1_stations=s1.sta.tolist(),
                stage1_not_oceanic=s1[s1.setting != "oceanic"].sta.tolist(),
                stage2=len(s2), stage3=len(s3),
                stage2_by_class=s2.cls.value_counts().to_dict(), stage3_by_class=s3.cls.value_counts().to_dict(),
                setting_uncertain=U[U.setting_note != ""].sta.tolist(),
                rychert_in_stage2=int(s2.rychert.sum()), rychert_in_stage3=int(s3.rychert.sum()),
                rychert_in_table=len(ry), rychert_not_in_station_table=sorted(ry_keys - set(U.sta)))
    json.dump(summ, open(os.path.join(a.out, "p2_sets_summary.json"), "w"), indent=1)
    print(json.dumps(summ))
    print(s1[["sta", "setting", "zhu_site", "zhu_dist_km", "rychert"]].to_string(index=False))


if __name__ == "__main__":
    main()
