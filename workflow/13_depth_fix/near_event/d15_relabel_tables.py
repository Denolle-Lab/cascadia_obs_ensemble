"""D1 revision 2 (VLD2-B, EL-138): relabel the D1 regions by latitude in the result tables. Labels only: no value changes.

For every CSV in RES/tables and RES/checks/locate1d_interface, the region columns "reg" and "reg2" get the labels of
common.REGION_LABEL; the d01 name is kept in a new column "<column>_d1v1" next to it, so tables cited by the earlier
ledger entries (EL-115, EL-126, EL-127) can still be read. Model ids "v052col_<region>" keep their id (it names a file
in WORK) and get a "model_region_label" column. Idempotent: a table that already has "<column>_d1v1" is skipped.
Also writes RES/tables/region_label_map.csv from region_latitudes.csv (d14). Run after d01-d14."""
import pandas as pd

from common import REGION_LABEL, RES

COLS = ("reg", "reg2")
MODEL_REG = {"v052col_Gorda-Mendocino": "Gorda/Mendocino", "v052col_WA-OR margin": "WA/OR margin",
             "v052col_Nootka-Explorer": "Nootka-Explorer", "v052col_Blanco": "Blanco"}
DEF = {"Gorda/Mendocino": "units Gorda + Mendocino",
       "WA/OR margin": "units Offshore forearc + JdF ridge/plate south of 48.5 N, not Hutchinson 2023",
       "Nootka-Explorer": "Hutchinson 2023 events, unit Explorer, and Offshore forearc / JdF ridge/plate at >= 48.5 N",
       "Blanco": "unit Blanco"}


def relabel(path):
    d = pd.read_csv(path)
    done = []
    for c in COLS:
        if c in d.columns and d[c].astype(str).isin(REGION_LABEL.keys()).any() and f"{c}_d1v1" not in d.columns:
            d.insert(d.columns.get_loc(c) + 1, f"{c}_d1v1", d[c])
            d[c] = d[c].map(lambda v: REGION_LABEL.get(v, v))
            done.append(c)
    if "model" in d.columns and d.model.isin(MODEL_REG.keys()).any() and "model_region_label" not in d.columns:
        d.insert(d.columns.get_loc("model") + 1, "model_region_label",
                 d.model.map(lambda m: REGION_LABEL[MODEL_REG[m]] if m in MODEL_REG else ""))
        done.append("model")
    if done:
        d.to_csv(path, index=False)
    return done


def main():
    L = pd.read_csv(RES / "tables" / "region_latitudes.csv")
    old = L.get("reg_d1v1", L.reg)
    rows = []
    for o in ("Gorda/Mendocino", "WA/OR margin", "Nootka-Explorer", "Blanco"):
        e = L[(old == o) & (L.set == "events")].iloc[0]
        nd = L[(old == o) & (L.set == "pattern") & (L.cls == "deep") & (L.pha == "S") & (L.bin == "0-30")]
        r = dict(old_label=o, new_label=REGION_LABEL[o], definition=DEF[o], units=e.units, n_events=int(e.n_ev),
                 ev_lat_p05=e.ev_lat_p05, ev_lat_p50=e.ev_lat_p50, ev_lat_p95=e.ev_lat_p95, ev_lat_max=e.ev_lat_max,
                 n_events_north_of_42N=int(e.n_ev_lat_gt_42))
        if len(nd):
            n = nd.iloc[0]
            r.update(near_deepS_n_events=int(n.n_ev), near_deepS_ev_lat_p05=n.ev_lat_p05, near_deepS_ev_lat_p95=n.ev_lat_p95,
                     near_deepS_sta_lat_p05=n.sta_lat_p05, near_deepS_sta_lat_p95=n.sta_lat_p95,
                     near_deepS_n_arr_sta_north_of_42N=int(n.n_arr_sta_lat_gt_42), near_deepS_n_arr=int(n.n_arr))
        rows.append(r)
    rows += [dict(old_label="Gorda", new_label=REGION_LABEL["Gorda"], definition="unit Gorda (part of MG)"),
             dict(old_label="Mendocino", new_label=REGION_LABEL["Mendocino"], definition="unit Mendocino (part of MG)"),
             dict(old_label="WA/OR", new_label=REGION_LABEL["WA/OR margin"], definition="short form of WA/OR margin in notes"),
             dict(old_label="forearc (shelf_regions s07)", new_label=REGION_LABEL["WA/OR margin"],
                  definition="shelf_regions' Offshore forearc unit, as cited in D1 candidate 8")]
    M = pd.DataFrame(rows)
    M.round(3).to_csv(RES / "tables" / "region_label_map.csv", index=False)
    for p in sorted(list((RES / "tables").glob("*.csv")) + list((RES / "checks" / "locate1d_interface").glob("*.csv"))):
        if p.name == "region_label_map.csv":
            continue
        done = relabel(p)
        if done:
            print(p.relative_to(RES), done)
    print(M[["old_label", "new_label", "n_events", "ev_lat_p05", "ev_lat_p95", "n_events_north_of_42N"]].to_string())


if __name__ == "__main__":
    main()
