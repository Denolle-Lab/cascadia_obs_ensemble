"""D-B157 arm C (PI 2026-12-05 16:26): relocate the sensitivity sets with the ANSS network 1D location models, the way
the networks use them for routine locations (Hypoinverse), on the same picks and recipe as the other arms.

Sources (params v62_sens_c.sources; README.md there lists URLs and md5):
  NCSN: the NC processing files of the NCEDC Hypoinverse package (hypoinv-standalone-20230210.zip): multmod5a.hyp
    (crt / psm / nod commands, POS 1.778, default model 1 = ncg) and the CRT gradient models (*.crt: velocities at the
    layer tops, linear between them, constant below the last top).
  PNSN: Stone et al. (2018, JGR 123, doi 10.1002/2017JB014966) supporting tables: ds03 (layer tops and Vp of the PNSN
    models P4 Washington, J1 Juan de Fuca, K3 southern Oregon, O0 northern Oregon; homogeneous layers, CRH), ds04 / ds05
    (their nod commands); Vp/Vs 1.78, "the same ratio used by the PNSN".
Rules (params v62_sens_c):
  * network per event: NCSN for the sets of ncsn.sets (PI: Gorda, Mendocino, MTJ) and for any event inside NC's ComCat
    authoritative polygon (ncsn.authoritative); PNSN for the others;
  * model per event: the Hypoinverse node weights at the v6.1 epicentre (hyp1.40 p. 13-14: inner circle -> that model
    alone, first node in list order; else up to 3 outer-circle hits with a cosine taper, normalised above 1, the
    default model making up the rest below 1). Hypoinverse mixes the travel times of the weighted models; one grid set
    per model here, so each event takes the model with the largest weight (assign.csv keeps all weights);
  * PNSN default model: not in the sources (Stone et al. used one of their own offshore models as default); the model
    of the nearest node circle stands in (pnsn.default = nearest);
  * velocity: v(depth below the datum), datum = the merged surface (Hypoinverse depths are relative to the model
    surface and stations sit on it; hyp1.40 p. 13); half-space below the deepest top; Vs = Vp / 1.78 (PNSN) or
    Vp / POSM of the model's psm command (NCSN: S time = POSM P time + POSB; POSB, 0.38-0.56 s, is a constant S delay
    left to the S station terms), POS where a model has no psm.
Commands:
  python b4_v62_sens_c.py stage      # md5 of the staged sources -> sources/manifest
  python b4_v62_sens_c.py assign     # $SENS/arms_c/assign.csv, models.json
  python b4_v62_sens_c.py subset     # $SENS/arms/C<model>/{obs, stations.txt, wide.txt}
  python b4_v62_sens_c.py products   # $SENS/models/cascadia_obs_tomo/v0.4.3C<model>.nc (attrs network_1d)
Then per model: setsid nohup nice -n 10 bash workflow/10_tomography/b4_v62_sens_c.sh C<model> >> logs/C<model>.log
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "08_relocation"))
from manifest import load_params, write_manifest  # noqa: E402
import b4_v62_sens as S  # noqa: E402

PP = load_params()
C = PP["v62_sens_c"]
SRC = Path(C["sources"])
ROOT = S.ROOT
OUT = ROOT / "arms_c"
X = PP["tomodd"]["models"]
V = PP["v62_model"]


def log(*a):
    print(time.strftime("%F %T"), "[arm C]", *a, flush=True)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------------------ models
def layered(tops, vp):
    """CRH homogeneous layers as a table for b4_time_grids.v_network_1d (piecewise linear): a step at every top."""
    z, v = [], []
    for i, (t, p) in enumerate(zip(tops, vp)):
        if i:
            z.append(t)
            v.append(vp[i - 1])
        z.append(t)
        v.append(p)
    return z, v


def parse_crt(path):
    """CRT gradient model: line 1 name ... n_layers ..., line 2 tops, line 3 velocities (5-character fields)."""
    ln = Path(path).read_text().splitlines()
    n = int(ln[0].split()[-2])
    f = lambda s: [float(s[5 * i:5 * i + 5]) for i in range(n)]   # noqa: E731
    return ln[0][:20].strip(), f(ln[1]), f(ln[2])


def parse_nodes(path, models=None):
    """nod commands (lat deg, lat min, lon deg, lon min W, inner radius km, transition width km, model), list order."""
    out = []
    for s in Path(path).read_text().splitlines():
        t = s.split()
        if len(t) >= 8 and t[0].lower() == "nod":
            m = int(t[7])
            if models is None or m in models:
                out.append((float(t[1]) + float(t[2]) / 60, -(float(t[3]) + float(t[4]) / 60), float(t[5]), float(t[6]), m))
    return out


def ncsn_models():
    """{model number: dict(code, crt, psm)} and POS of multmod5a.hyp."""
    f = SRC / C["ncsn"]["nodes"]
    mods, pos = {}, None
    for s in f.read_text().splitlines():
        t = s.split()
        if not t or t[0].startswith("*"):
            continue
        k = t[0].lower()
        if k == "pos":
            pos = float(t[1])
        elif k == "crt":
            mods.setdefault(int(t[1]), {})["crt"] = Path(t[2].strip("'")).name
        elif k == "psm":
            mods.setdefault(int(t[1]), {})["psm"] = [float(t[2]), float(t[3])]
    for m, d in mods.items():
        d["code"] = Path(d["crt"]).stem.upper() if "crt" in d else f"M{m}"
    return mods, pos


def network_table(net, m):
    """the network_1d attrs of model m of network net (b4_time_grids.network_1d)."""
    if net == "NCSN":
        mods, pos = ncsn_models()
        d = mods[m]
        crt = SRC / "ncsn" / d["crt"]
        name, tops, vp = parse_crt(crt)
        r = d["psm"][0] if "psm" in d else pos
        return dict(name=f"NCSN {d['code']} ({name}, model {m})", network="NCSN", model=d["code"], type="CRT gradient",
                    depth_km=tops, vp=vp, vs=[v / r for v in vp], vpvs=r,
                    vs_rule=(f"psm {m}: S = {d['psm'][0]} P + {d['psm'][1]} s (offset left to the S station terms)"
                             if "psm" in d else f"POS {pos}"),
                    datum=C["datum"], source=f"{crt.name} md5 {md5(crt)} (NCEDC hypoinv-standalone-20230210.zip)")
    p = C["pnsn"]
    code, label = p["models"][m]
    t = pd.read_csv(SRC / p["table"], encoding="utf-8-sig")
    t.columns = ["model", "top", "vp"]
    t["model"] = t["model"].ffill()
    t = t[t.model.str.strip() == label]
    z, v = layered(list(t.top.astype(float)), list(t.vp.astype(float)))
    return dict(name=f"PNSN {code} ({label})", network="PNSN", model=code, type="CRH layers", depth_km=z, vp=v,
                vs=[x / p["vpvs"] for x in v], vpvs=p["vpvs"], vs_rule=f"Vp/Vs {p['vpvs']} (Stone et al. 2018)",
                datum=C["datum"], source=f"{p['table']} md5 {md5(SRC / p['table'])} (Stone et al. 2018 ds03)")


# ------------------------------------------------------------------------------------------------------------ assign
def gc_km(lat, lon, la, lo):
    p1, p2 = np.radians(lat), np.radians(la)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lo - lon) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def hyp_weights(lat, lon, nodes, default):
    """Hypoinverse multiple-model weights at an epicentre (hyp1.40 p. 13-14). default None = nearest circle's model."""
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
    if default is None:   # PNSN: no sourced default model -> the nearest circle's model
        default = nodes[int(np.argmin([dk - n[2] - n[3] for n, dk in zip(nodes, d)]))][4]
    if tot > 1:
        return {k: v / tot for k, v in w.items()}, "ring"
    if tot > 0:
        w[default] = w.get(default, 0.0) + 1 - tot
        return w, "ring+default"
    return {default: 1.0}, "default"


def inside(lon, lat, poly):
    x, y = np.asarray(poly)[:, 0], np.asarray(poly)[:, 1]
    c = False
    for i in range(len(x)):
        j = i - 1
        if (y[i] > lat) != (y[j] > lat) and lon < (x[j] - x[i]) * (lat - y[i]) / (y[j] - y[i]) + x[i]:
            c = not c
    return c


def cmd_stage(a):
    files = sorted(p for p in SRC.rglob("*") if p.is_file() and p.name != "manifest.json")
    rec = {str(p.relative_to(SRC)): md5(p) for p in files}
    (SRC / "manifest.json").write_text(json.dumps(dict(files=rec, utc=time.strftime("%FT%T%z")), indent=1))
    log(f"{len(rec)} source files, md5 in {SRC / 'manifest.json'}")


def cmd_assign(a):
    ev = pd.read_csv(ROOT / "sets" / "events.csv")
    ev = ev[ev.in_obs].copy()
    nc = C["ncsn"]
    poly = json.loads((SRC / nc["authoritative"]).read_text())["authoritative"]["features"][0]["geometry"]["coordinates"][0]
    nmods, _ = ncsn_models()
    nn = parse_nodes(SRC / nc["nodes"])
    pn = []
    for f in C["pnsn"]["nodes"]:               # first file wins for a node repeated with other radii (J1, ds04 vs ds05)
        for n in parse_nodes(SRC / f, set(C["pnsn"]["models"])):
            if not any(abs(n[0] - q[0]) < 1e-6 and abs(n[1] - q[1]) < 1e-6 and n[4] == q[4] for q in pn):
                pn.append(n)
    rows = []
    for e in ev.itertuples():
        auth = inside(e.lon, e.lat, poly)
        net = "NCSN" if (e.set in nc["sets"] or auth) else "PNSN"
        w, how = hyp_weights(e.lat, e.lon, nn, int(nc["default"])) if net == "NCSN" else hyp_weights(e.lat, e.lon, pn, None)
        m = max(w, key=w.get)
        code = nmods[m]["code"] if net == "NCSN" else C["pnsn"]["models"][m][0]
        rows.append(dict(ID=e.ID, set=e.set, tile=e.tile, lat=e.lat, lon=e.lon, nc_authoritative=auth, network=net,
                         model_no=m, model=code, arm=f"C{code}", weight=round(w[m], 4), how=how,
                         weights=json.dumps({str(k): round(v, 4) for k, v in w.items()})))
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "assign.csv", index=False)
    tab = d.groupby(["network", "model", "set"]).size().unstack(fill_value=0)
    log("events per model and set:\n" + tab.to_string())
    log(f"mixed (largest weight < 1): {int((d.weight < 1).sum())}, of which < 0.75: {int((d.weight < 0.75).sum())}")
    models = {}
    for (net, m, code), g in d.groupby(["network", "model_no", "model"]):
        models[f"C{code}"] = dict(network_1d=network_table(net, int(m)), events=int(len(g)), tiles=int(g.tile.nunique()))
    (OUT / "models.json").write_text(json.dumps(models, indent=1))
    write_manifest("b4_v62_sens_c_assign", OUT, params=C, inputs=[ROOT / "sets" / "events.csv", SRC / "manifest.json"],
                   outputs=[OUT / "assign.csv", OUT / "models.json"])


def cmd_subset(a):
    d = pd.read_csv(OUT / "assign.csv")
    tl0 = pd.read_csv(ROOT / "obs" / "tiles.csv").set_index("tile")
    for arm, g in d.groupby("arm"):
        ad = ROOT / "arms" / arm
        obs = ad / "obs"
        obs.mkdir(parents=True, exist_ok=True)
        want, rows, stations, wide = set(g.ID), [], set(), set()
        for t in sorted(g.tile.unique()):
            bl = [b for b in S.read_blocks(ROOT / "obs" / f"{t}.obs") if S.RN.block_arrivals(b)[0] in want]
            (obs / f"{t}.obs").write_text("\n\n".join(bl) + "\n\n")
            r = tl0.loc[t].to_dict()
            r.update(tile=t, n_events=len(bl))
            rows.append(r)
            sta = {s for b in bl for _, s in S.RN.block_arrivals(b)[1]}
            box = S.tile_box(r["ix"], r["iy"])
            ext = (box[0], box[0] + box[2] - 1, box[1], box[1] + box[3] - 1, S.Z0, S.Z0 + S.NZ - 1)
            for s in sta:
                for ph in ("P", "S"):
                    i = S.RN.serving_root(ext, (ph, s), S.V61_ROOTS)
                    if i is None:
                        raise SystemExit(f"{t}: no v6.1 grid holds the box for {ph}.{s}")
                    if i == 1:
                        wide.add(f"{s}:{ph}")
            stations |= sta
        tl = pd.DataFrame(rows)[["tile", "ix", "iy", "n_events", "box_x0", "box_y0", "box_x1", "box_y1"]]
        tl.to_csv(obs / "tiles.csv", index=False)
        n = int(tl.n_events.sum())
        if n != len(want):
            raise SystemExit(f"{arm}: {n} blocks for {len(want)} events")
        meta = dict(source=str(ROOT / "obs"), source_obs_meta_md5=md5(ROOT / "obs" / "obs_meta.json"),
                    subset=f"b4_v62_sens_c.py subset {arm}", events=n, tiles=int(len(tl)), utc=time.strftime("%FT%T%z"))
        (obs / "obs_meta.json").write_text(json.dumps(meta, indent=1))
        (ad / "stations.txt").write_text(",".join(sorted(stations)) + "\n")
        (ad / "wide.txt").write_text(",".join(sorted(wide)) + "\n")
        log(f"{arm}: {n} events, {len(tl)} tiles, {len(stations)} stations, {len(wide)} wide station-phases")


def cmd_products(a):
    import xarray as xr
    models = json.loads((OUT / "models.json").read_text())
    src = Path(X["store"]) / X["name"] / f"v{V['base_version']}.nc"
    store = ROOT / "models" / X["name"]
    for arm, rec in models.items():
        ver = f"0.4.3{arm}"
        ds = xr.open_dataset(src).load()
        for k in ("oceanic_rule", "plate_file", "plate_sha256"):
            ds.attrs.pop(k, None)
        ds.attrs.update(network_1d=json.dumps(rec["network_1d"]), variant=arm, version=ver,
                        title=(f"cascadia_obs_tomo v{ver}: grid of v{V['base_version']} carrying the {rec['network_1d']['name']} "
                               f"location model (D-B157 arm C, sensitivity test only)"),
                        base_product=f"{src} md5 {md5(src)}")
        nc = store / f"v{ver}.nc"
        ds.to_netcdf(nc)
        write_manifest(f"b4_v62_sens_c_product_{ver}", store, params=dict(C, arm=arm, network_1d=rec["network_1d"]),
                       inputs=[src, OUT / "models.json"], outputs=[nc])
        log(f"{nc}: {rec['network_1d']['name']}, {rec['events']} events")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["stage", "assign", "subset", "products"])
    a = ap.parse_args()
    {"stage": cmd_stage, "assign": cmd_assign, "subset": cmd_subset, "products": cmd_products}[a.cmd](a)
