"""F2a stage 2: network 1D baseline arm N1D for the 163 tile events (RULES.md section 3). DRAFT/TEST RUN. PRIVATE outputs.

  python sl2_n1d.py prep      # inputs: picks, stations (surface datum), epicentres (C0 it0), models (PNSN by the D-B157 rule, v0.5.2 tile column)
  python sl2_n1d.py run       # seismo locate1d swap-test (network model vs v0.5.2 tile column)
  python sl2_n1d.py table     # tables/n1d_baseline.csv (depth bsl = depth below the surface + seafloor depth at the N1D epicentre)

No D-B157 arm holds tile t10_45 (checked: /wd4/mdenolle_v62/sens/sets/events.csv and arms_c/assign.csv, 0 rows), so the
baseline is built here with `seismo locate1d swap-test`. Model rule = D-B157 arm C (b4_v62_sens_c.py at commit 450a5743,
hyp_weights): PNSN network, Hypoinverse node weights of Stone et al. 2018 ds04 then ds05 (first file wins for a repeated
node), the largest weight at the epicentre; PNSN default = the nearest circle's model; Vs = Vp / 1.78; CRH homogeneous
layers; datum = the model surface with every station on it (Hypoinverse CRH, D-B157). The two pure functions are
repeated below (gc_km, hyp_weights) and checked against D-B157's own assign.csv on its J1 and P4 events.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sl2_common import CHK, OUT, PROD_ROOT, SCR, TAB, TILE, json_dump, log, md5

SEISMO = "/home/mdenolle/wt_agents_v1/plugins/seismo-agents/bin/seismo"
NET = Path("/wd1/mdenolle_data/catalog_v6/v6.2_staging/model_inputs/network_1d")
DS03 = NET / "pnsn_stone2018" / "jgrb52524-sup-0004-2017jb014966-ds03.csv"
DS04 = NET / "pnsn_stone2018" / "jgrb52524-sup-0005-2017JB014966-ds04.txt"
DS05 = Path("/home/mdenolle/cascadia_obs_ensemble/data/jgrb52524-sup-0006-2017JB014966-ds05.txt")
PNSN_MODELS = {2: ("P4", "PNSN_Washington"), 3: ("J1", "PNSN_JdF"), 4: ("K3", "PNSN_SOregon"), 5: ("O0", "PNSN_NOregon")}
VPVS = 1.78
D = SCR / "n1d"
TILE_CENTRE = (-245.5, 433.5)     # km, model frame (tile box centre)


def gc_km(lat, lon, la, lo):
    p1, p2 = np.radians(lat), np.radians(la)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lo - lon) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def parse_nodes(path, models=None):
    out = []
    for s in Path(path).read_text().splitlines():
        t = s.split()
        if len(t) >= 8 and t[0].lower() == "nod":
            m = int(t[7])
            if models is None or m in models:
                out.append((float(t[1]) + float(t[2]) / 60, -(float(t[3]) + float(t[4]) / 60), float(t[5]), float(t[6]), m))
    return out


def hyp_weights(lat, lon, nodes, default):
    """Hypoinverse multiple-model weights (hyp1.40 p. 13-14), as b4_v62_sens_c.hyp_weights (D-B157)."""
    d = [gc_km(lat, lon, n[0], n[1]) for n in nodes]
    for n, dk in zip(nodes, d):
        if dk <= n[2]:
            return {n[4]: 1.0}, "inner"
    w, hits = {}, 0
    for n, dk in zip(nodes, d):
        if dk < n[2] + n[3]:
            w[n[4]] = w.get(n[4], 0.0) + 0.5 * (1 + math.cos(math.pi * (dk - n[2]) / n[3]))
            hits += 1
            if hits == 3:
                break
    tot = sum(w.values())
    if default is None:
        default = nodes[int(np.argmin([dk - n[2] - n[3] for n, dk in zip(nodes, d)]))][4]
    if tot > 1:
        return {k: v / tot for k, v in w.items()}, "ring"
    if tot > 0:
        w[default] = w.get(default, 0.0) + 1 - tot
        return w, "ring+default"
    return {default: 1.0}, "default"


def pnsn_nodes():
    pn = []
    for f in (DS04, DS05):
        for n in parse_nodes(f, set(PNSN_MODELS)):
            if not any(abs(n[0] - q[0]) < 1e-6 and abs(n[1] - q[1]) < 1e-6 and n[4] == q[4] for q in pn):
                pn.append(n)
    return pn


def pnsn_table(label):
    t = pd.read_csv(DS03, encoding="utf-8-sig")
    t.columns = ["model", "top", "vp"]
    t["model"] = t["model"].ffill()
    t = t[t.model.str.strip() == label]
    return pd.DataFrame(dict(depth_km=t.top.astype(float).values, vp=t.vp.astype(float).values,
                             vs=t.vp.astype(float).values / VPVS))


def cmd_prep():
    from n1a_common import parse_event_hyp, read_blocks
    D.mkdir(parents=True, exist_ok=True)
    # check the repeated rule against D-B157's own assignment (PNSN events)
    nodes = pnsn_nodes()
    a = pd.read_csv("/wd4/mdenolle_v62/sens/arms_c/assign.csv")
    ap = a[a.network == "PNSN"]
    mine = [max((w := hyp_weights(r.lat, r.lon, nodes, None)[0]), key=w.get) for r in ap.itertuples()]
    agree = int((np.array(mine) == ap.model_no.values).sum())
    # epicentres: C0 it0 (every event has a HYPOCENTER line, rejected ones at the box face)
    ev = {}
    for f in sorted((SCR / "arms" / "C0" / "it0" / TILE).glob("loc.*_v4_*.grid0.loc.hyp")):
        e, _ = parse_event_hyp(f)
        ev[e["ID"]] = e
    rows, assign = [], []
    for b in read_blocks(PROD_ROOT / "plan" / "obs" / f"{TILE}.obs"):
        ls = b.split("\n")
        eid = int(ls[0].split()[1].split("_")[1])
        for l in ls[1:]:
            t = l.split()
            tt = pd.Timestamp(f"{t[6][:4]}-{t[6][4:6]}-{t[6][6:]}T{t[7][:2]}:{t[7][2:]}:00", tz="UTC") + \
                pd.to_timedelta(float(t[8]), unit="s")
            rows.append(dict(event_id=eid, station=t[0], phase=t[4], time=tt.isoformat(), err=float(t[10])))
        e = ev[eid]
        w, how = hyp_weights(e["lat"], e["lon"], nodes, None)
        m = max(w, key=w.get)
        assign.append(dict(event_id=eid, lat=e["lat"], lon=e["lon"], status_c0=e["status"], model_no=m,
                           model=PNSN_MODELS[m][0], weight=round(w[m], 4), how=how,
                           weights=json.dumps({str(k): round(v, 4) for k, v in w.items()})))
    pk = pd.DataFrame(rows)
    pk.to_csv(D / "picks.csv", index=False)
    asg = pd.DataFrame(assign)
    asg.to_csv(D / "assign.csv", index=False)
    asg[["event_id", "lat", "lon"]].to_csv(D / "epicentres.csv", index=False)
    st = pd.read_csv("/wd4/mdenolle_depthfix/N/stations.csv")             # grid-header stations (N1a, f03 rule)
    st = st[st.sta.isin(pk.station.unique())]
    pd.DataFrame(dict(station=st.sta, lat=st.lat, lon=st.lon, depth_km=0.0)).to_csv(D / "stations_surface.csv", index=False)
    models = sorted(asg.model.unique())
    for code in models:
        lab = next(l for c, l in PNSN_MODELS.values() if c == code)
        pnsn_table(lab).to_csv(D / f"model_{code}.csv", index=False)
    # swap partner: the v0.5.2 column at the tile centre, from its merged seafloor down (same surface datum)
    import sl_common as SC
    import v052_model as VM
    x, y = np.array([TILE_CENTRE[0]]), np.array([TILE_CENTRE[1]])
    sf = float(-VM.surface_km(x, y)[0])
    tops = np.r_[np.arange(0.0, 3.0, 0.1), np.arange(3.0, 60.0, 0.5)]
    mids = np.r_[tops[1:] + tops[:-1], 2 * tops[-1] + 0.5] / 2
    vp, vs = SC.model_v(np.full(mids.shape, x[0]), np.full(mids.shape, y[0]), sf + mids, sf=sf)
    pd.DataFrame(dict(depth_km=tops, vp=vp, vs=vs)).to_csv(D / "model_v052_tile.csv", index=False)
    missing = sorted(set(pk.station) - set(st.sta))
    info = dict(events=int(pk.event_id.nunique()), picks=len(pk), stations=int(st.sta.nunique()), stations_missing=missing,
                models=models, assign=asg.model.value_counts().to_dict(), how=asg.how.value_counts().to_dict(),
                min_weight=float(asg.weight.min()), rule_check_db157_pnsn_events=len(ap), rule_check_agree=agree,
                v052_tile_centre_xy=TILE_CENTRE, v052_tile_seafloor_km=sf, ds03_md5=md5(DS03), ds04_md5=md5(DS04),
                ds05_md5=md5(DS05), datum="model surface, every station on it (stations_surface.csv depth 0)")
    json_dump(info, D / "prep.json")
    log(f"N1D prep: {info}")


def cmd_run():
    info = json.loads((D / "prep.json").read_text())
    if len(info["models"]) != 1:
        raise SystemExit(f"more than one network model in the tile: {info['models']} (run per model)")
    code = info["models"][0]
    cmd = [SEISMO, "locate1d", "swap-test", "--picks", str(D / "picks.csv"), "--stations", str(D / "stations_surface.csv"),
           "--epicentres", str(D / "epicentres.csv"), "--zmin", "0", "--zmax", "60", "--dz", "0.25", "--box-km", "20",
           "--box-step", "1", "--flatten", "--interp", "step", "--model", f"{code}={D / f'model_{code}.csv'}",
           "--model", f"v052tile={D / 'model_v052_tile.csv'}", "--out", str(D / "swap_test.csv")]
    (D / "command.txt").write_text(" ".join(cmd) + "\n")
    log(" ".join(cmd))
    r = subprocess.run(["nice", "-n", "15"] + cmd, capture_output=True, text=True)
    (D / "swap_test.json").write_text(r.stdout)
    (D / "swap_test.err").write_text(r.stderr)
    log(f"swap-test exit {r.returncode}: {r.stdout[:600]}")


def cmd_table():
    import b4_catalog as BC
    info = json.loads((D / "prep.json").read_text())
    code = info["models"][0]
    t = pd.read_csv(D / "swap_test.csv")
    KM = np.pi * 6371.0 / 180.0
    ep = pd.read_csv(D / "epicentres.csv").set_index("event_id")
    rows = []
    for (eid, m), g in t.groupby(["event_id", "model"]):
        r = g.iloc[0]
        lat0, lon0 = ep.at[eid, "lat"], ep.at[eid, "lon"]
        lat = lat0 + r.dy_km / KM
        lon = lon0 + r.dx_km / (KM * np.cos(np.radians(lat0)))
        sfk = float(BC.surface_km(np.array([lat]), np.array([lon]))[0])      # merged surface height (km, negative offshore)
        rows.append(dict(ID=int(eid), model=m, n_picks=int(r.n_picks), lat=lat, lon=lon, depth_bsf=r.best_depth_km,
                         surface_km=sfk, depth=r.best_depth_km - sfk, rms_s=r.rms_s, width_km=r.width_km,
                         at_edge=bool(r.at_edge), box_edge=bool(abs(r.dx_km) >= 20 or abs(r.dy_km) >= 20),
                         model_controlled=bool(r.model_controlled), max_depth_change_km=r.max_depth_change_km))
    out = pd.DataFrame(rows)
    out["arm"] = np.where(out.model == code, "N1D", "V052TILE_1D")
    out.to_csv(TAB / "n1d_baseline.csv", index=False)
    n = out[out.arm == "N1D"]
    summ = dict(model=code, events=len(n), depth_bsl_median=float(n.depth.median()), at_depth_edge=int(n.at_edge.sum()),
                at_box_edge=int(n.box_edge.sum()), model_controlled=int(n.model_controlled.sum()),
                swap_test=json.loads((D / "swap_test.json").read_text() or "{}").get("status"))
    json_dump(summ, CHK / "n1d_summary.json")
    log(f"N1D table: {summ}")


if __name__ == "__main__":
    dict(prep=cmd_prep, run=cmd_run, table=cmd_table)[sys.argv[1]]()
